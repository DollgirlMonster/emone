# Frontier prefix checkpoints, RAM TTL and prefill progress

Three server additions, ported from a pre-rename (NVMAI-era, base `722af22`)
local branch onto the current tree. None of them changes numerics or a default
that was already there; **none has been built or run on a Mac yet** — see
[Verification](#verification).

## 1. Token-prefix frontier checkpoints

**The miss it fixes.** The multi-prefix prompt cache matches on whole-message
equality. An edit anywhere in an earlier message — a system prompt that carries
a clock, a memory log, a changing tool list — makes every later turn a full
re-prefill, even when the render still shares tens of thousands of leading
tokens with the last one.

**How.** `FrontierTracker` keeps the leading token run recent renders agree on
(the *frontier*). While a prefill runs, `runRawCompletion` splits it at
chunk-aligned positions on that frontier and snapshots the KV+GDN state at each
split (`captureBoundaries` / `onCapture`). After the turn the server stores each
snapshot in `ServerPromptStateStore` as a *frontier entry*: a pure token prefix,
no message shape. On a later request the message-shaped lookup runs first; if a
frontier entry is an exact token prefix of the new render and deeper than what
that lookup found, it is restored and prefill resumes there.

**Why the split is free.** `PrefillChunkPlanner` cuts spans from `startPosition`
in whole chunks, and a split is only taken a whole number of chunks past the
current position. The split calls therefore run exactly the spans one call
would, in order (`RawCompletionCaptureTests` pins this). The extra cost is one
output head per split plus the snapshot copy.

**Where checkpoints go.** A halving ladder, not every chunk: the deepest chunk
boundary on the frontier, then half as many chunks in, a quarter, and so on
down to one chunk. When a later render diverges at M, the frontier shrinks to M
and the deepest boundary under M is the first rung of that request's ladder, so
the right checkpoint exists from the next turn on.

**SSD write volume.** A snapshot is the whole prefix state, not a delta. On a
35B-A3B (Qwen 3.6 / Ornith geometry) with int8 KV that is about 61 MiB of GDN
state plus about 10.6 KB per token:

| prompt | one snapshot | every chunk (4096) | halving ladder |
|---|---|---|---|
| 32K | 359 MiB | 1.7 GB (7) | 0.68 GB (3) |
| 64K | 699 MiB | 6.3 GB (15) | 1.4 GB (4) |
| 128K | 1.35 GiB | 24 GB (31) | 2.9 GB (5) |

The ladder writes this burst only when the frontier is new: the first request,
a reseed, or a divergence. An append-only conversation is served by the
message-shaped cache and adds no frontier writes. Positions already held for the
same prefix are never rewritten.

**Bounds and guards.**

- Active only in `multi-prefix` mode **with** `--prompt-cache-disk`. At the
  default 256 MiB RAM budget, one long prompt's checkpoints would evict the
  message-shaped entries on arrival.
- At most 16 frontier entries, least recently used dropped first. They share
  the store's RAM/SSD byte budgets and eviction with the message-shaped entries.
- One snapshot above 2 GiB (or the store's own ceiling) is skipped.
- Off on the MTP path, and off for `slots > 1`: the cache is already off there.
- Captures only when the runner prefills the render verbatim, never the spliced
  array a message-shaped continuation hands it.
- A render sharing less than one chunk with the frontier (another client, a
  title request) reseeds the frontier rather than pinning it below a chunk. The
  original version shrank monotonically, so one such request switched capture
  off until restart.
- `EMONE_FRONTIER_CACHE=off` disables capture and restore.

**Log lines.** `prompt_cache hit tier=frontier-ram|frontier-ssd cached_tokens=N`,
`prompt_cache frontier_stored tokens=N state_bytes=B`, and
`frontier_restore_failed` / `frontier disk_write_failed` on stderr.

Every way the cache can do nothing now says so, so a run that prefills the
whole context each turn shows why in its log:

- `prompt_cache frontier=off reason=no_disk_tier|EMONE_FRONTIER_CACHE`, once
  per session: no checkpoints are placed or restored.
- `prompt_cache reasoning_level=X rendered=R loaded=Y cached_separately=true`,
  once per level per load (multi-prefix): requests at level `X` are cached
  under the level the template rendered (`R`), beside the loaded one. `R` is
  `default` when the template rejects `X` and applies its own effort, as
  Qwen 4's does for medium (it renders high).
- `prompt_cache bypass reason=reasoning_level requested=X loaded=Y
  prefill_tokens=N` (single-prefix only): the request asked for another
  reasoning level than the session loaded, so nothing is matched or published
  for it.
- `prompt_cache miss prompt_tokens=N frontier_rows=K deepest_shared=D`: a full
  prefill with the cache on. `D` is how far the best checkpoint matched; a row
  is used only when it matches whole.
- `prompt_cache frontier_skipped reason=over_cap|capture_failed|evicted_on_arrival|position_mismatch`:
  a checkpoint not kept. `over_cap` is normal for the deepest rung of a long
  prompt (the cap is 2 GiB); the shallower rungs may still fit.
- `prompt_cache snapshot_skipped reason=over_cap ... kept=live_only`: the
  turn's state is over the store's cap (4 GiB, or the RAM limit with no SSD
  tier), so it cannot be saved, but the entry stays for the live tier and the
  next turn of the same conversation still resumes (`tier=live`). It used to be
  dropped, which made every turn past the cap a full prefill.

### The system-prompt anchor

Aligned rungs alone never cover a prompt shorter than one chunk, and on
Qwen3.8 4-bit the chunk is 16,384 tokens: an agent's whole system prompt
(about 9K tokens for October) fits inside the first one, so every new
conversation re-prefilled it from zero. So a first turn also checkpoints the
end of the render's leading system block -- found by rendering that block
plus a stand-in user query and taking what it shares with the full render --
even though it is not chunk-aligned. It costs that prefill one extra partial
chunk pass, and is skipped when it is already held or lies within 1,024
tokens of an aligned rung. Rungs past it count chunks from it.

Measured on an M1 Max, 16K chunks, October's 9.2K-token prompt: the first
conversation 87-91 s -> 94.7 s; the next new conversation 87-101 s -> 5.7 s
(`tier=frontier-ssd cached_tokens=9174`).

### A reasoning switch is cached under its own level

A request at another reasoning effort than the server loaded (a client's side
call with thinking off, or a harness set to medium against Qwen 4, which
`--reasoning on` loads at xhigh) used to clear the whole message-shaped cache,
and later bypassed it: it neither matched nor published. A client that always
asks for another level than the loaded one therefore got no cache at all, and
prefilled the whole conversation every turn with no log line.

In multi-prefix mode such a request now matches and publishes under a cache
domain that carries its level, so its conversation resumes like any other,
and an entry is only ever continued at the level it was rendered at. The
loaded level's entries are untouched. A reload (idle unload, restart) brings
back the entries of every level of the same model. Frontier checkpoints match
by exact token prefix, so they are shared across levels where the renders
agree. Single-prefix, which has only the live KV, still bypasses and clears.

### An effort the template rejects renders at the template's default

One family can ship templates with different effort sets. Qwen3.8-Flash-Next's
accepts low, medium and xhigh; Qwen 4's accepts xhigh, high, low and off and
raises on anything else. The tokenizer used to pass the requested effort
straight through, so on Qwen 4 every medium request failed with a 500
(`Jinja.TemplateException ... Unexpected reasoning effort medium`). The
tokenizer now probes the template at load: an effort it accepts is passed
through, one it rejects is left out so the template applies its own default
(high on Qwen 4), and the cache domain is keyed on what rendered, not on what
was asked.

## 2. `--prompt-cache-memory-ttl-seconds <n>`

Releases a RAM snapshot after `n` idle seconds when it also has an SSD copy
(0…86400, default 0 = never). A background timer on the store's disk queue
drives it, so an idle server gives the RAM back without waiting for a request.
A later hit restores from SSD and promotes the entry back to RAM. RAM-only
entries never expire, since dropping them would lose them. The ready banner
shows `prompt_cache_memory_ttl=<n>s` when it can act.

## 3. `GET /v1/prefill-progress`

Returns `{"phase":"idle|prefill|decode","done":N,"total":N,"generation":G}` so
a client can draw a bar through a long prompt that produces no tokens yet.
Process-wide. With more than one sequence in flight it follows the most recently
started one: updates from an older generation are ignored. Any method other
than GET is a 405.

## Verification

Not yet done — the port was made on Linux, where this package cannot build.
On an Apple Silicon Mac:

```bash
swift build -c release
swift test --no-parallel --filter 'FrontierTracker|PrefillProgress|RawCompletionCapture|ServerPromptStateStore|ServerArgument|HTTPServer'
swift test --no-parallel
tools/lint.sh
tools/golden-baseline.sh --check <installed target>
```

The golden check covers the unchanged single-call path. The split path only
runs in the server. To exercise it, start the server with `--prompt-cache-disk`
and send the same long request twice with one character changed near the end
of the system prompt: the second turn should log `tier=frontier-…`.
