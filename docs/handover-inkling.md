# Handover: Inkling 2 Mini support and the kernels it needs

**Paste this into the next session:**

> Work on branch `claude/project-thread-77xzw4` of `DollgirlMonster/emone`.
> Read `AGENTS.md`, then this file, then `docs/adding-a-model.md`. The goal is to
> find out what it takes to run **Inkling 2 Mini** (Thinking Machines, a looped
> MoE) in emone, and to write the kernels it needs, because emone's own kernels,
> not memory bandwidth, are what limit decode on the M1 Max. Work in this order:
> (1) take a baseline, but only once reese approves the ~20 GB download;
> (2) build NVFP4/MXFP8 GEMV and MoE kernels, with unit tests against a CPU
> reference; (3) port the layer; (4) add the loop; (5) run golden and speed.
> Keep every step test-first, and report measurements, not estimates. Nothing in
> this brief has been run on the model yet.

Written 2026-12-04 from the model's `config.json` (read on Hugging Face), its
card, and llama.cpp's implementation at 72a780e (`src/models/inkling2.cpp`,
`src/models/inkling2-loop.cpp`, about 600 lines). Those two files are the
reference to port against: read them before designing anything. The project's
fuller write-up is https://claude.ai/artifact/MB2VvQiNkCeMjnKnP2YYvG

## Before you start

- **Scope.** emone is "Qwen-family" by `AGENTS.md`, and commit 19aafd8
  removed the last non-Qwen family on purpose. reese asked for this
  investigation on 2026-12-04. Supporting a non-Qwen family is reese's call, so
  update `AGENTS.md` only once reese says so.
- **The Mac checkout** (`/Volumes/Chai/TinyTitan`) is in use by the Qwen 4 port
  (branch `claude/project-thread-st6rah`, conversion running on Chai). Do not
  switch it, and do not time anything while that work is loading the machine.
- **No model downloads** without reese saying yes: `AGENTS.md` makes installing
  a model an operator-requested job.

## The model

| | |
|---|---|
| hidden / layers | 2304 / 24 physical, 48 layer passes per token |
| loop | layers 6–17 (0-based) run 3 times. Each pass restarts from layer 5's output and mixes in the previous pass through a rank-64 gain/forget controller on its Q, K, V and FFN inputs. `loop_config` is in `text_config` |
| cache | separate KV **and** conv state per pass: 24 + 2×12 = 48 slots, 8 of them global attention |
| attention | 24 Q / 8 KV heads × 128. Sliding window 1024 on 20 layers, global on 5, 11, 17 and 23. **No RoPE**: a learned relative bias (`d_rel` 16, extent 1024), a per-query sink logit, a QK L2 clip at 22.63, log-scaled positions on the global layers, and a sigmoid output gate |
| short convs | kernel 4, on K, V, the attention output and the FFN output. The global layers add input-dependent taps |
| residuals | block attention residuals: a softmax over the earlier 6-layer block outputs with learned queries, done before attention and again before the FFN |
| MoE | 128 experts, top-8, sigmoid routing with bias, `route_scale` 8, no shared expert. Width 1152. Activation `situ`: beta·tanh(g/beta)·sigmoid(g) × lb·tanh(u/lb) |
| head | vocab 201024 padded (200058 real), final softcap 30, tiktoken tokenizer |
| weights | one 19.5 GB safetensors. Only the routed experts (`w13_weight`, `w2_weight`) are packed: NVFP4 (`nvfp4_nearest`, E2M1 with an E4M3 scale per 16 values and a per-expert `amax / outer_scale_denominator`) with MXFP8 (`mxfp8_nearest`) for the last 4 layers, per-tensor in `hf_quant_config.json`. Everything else is floating point. `mtp.safetensors` is 636 MB (3 layers, block 8). The vision tower is not needed for text |

## Why kernels come first

Qwen 3.6 decode reads about 1.66 GB/token at about 120 GB/s, a third of the
~350 GB/s this Mac can actually read (`m1-speed/decode-split` in the project
files, measured 2026-11-24, and PR #6). Idle time plus small glue kernels take
over a third of each token. Inkling reads about 2.8 GB/token, which is about
120 tok/s at the floor. That estimate counts tensor shapes and has not been
measured. Its 48 passes, each with many small operations, multiply the glue
problem.

The M1 has no FP4 or FP8 hardware, so NVFP4 dequantizes through a 16-entry
lookup, with the same bytes as int4. Converting to emone's int4 affine format
loses accuracy, because E2M1 values are not evenly spaced. The routed-expert
kernels (gate-up with `situ`, and down) therefore need NVFP4 and MXFP8
versions. Attention, the router and the head are floating point in the
checkpoint, so they can use the existing BF16 GEMV (or emone's own
quantization, which is a separate decision). Write the expert kernels from the
start with the lessons from MLX `qmv_fast`: several rows per simdgroup, and x
held in registers.

Reading list:
- BaseRT, arXiv 2607.00501: a native Metal runtime with per-format GEMVs.
- MPK, arXiv 2512.22219: persistent megakernels. It is CUDA-only, and Metal has
  no grid sync.
- Split-K flash-decoding, for long-context attention. emone's attention kernel
  runs about 7× off its floor at 32k.
- KV quantization on Apple: arXiv 2605.05699 and 2610.33076. The second is a
  warning: its compressed KV was slower than bf16.

## Order of work

1. **Baseline.** Once reese says yes, take a llama.cpp (`ggml-org/Inkling-2-Mini-GGUF`)
   or Ollama (MLX NVFP4) decode and prefill run on the M1 Max at short, 8k and
   32k context. That gives the number to beat.
2. **NVFP4/MXFP8 kernels.** GEMV, MoE gate-up with `situ`, and MoE down. Unit
   tests go under `tests/` with no model loaded. Bench them against the int4
   kernels with the EmoneBench p1 harness.
3. **Converter and loader**, following `docs/adding-a-model.md`: read the
   modelopt safetensors and write a gturbo layout.
4. **The layer:** attention with relative bias and sinks, the convs and their
   state, and block residuals. Check each op against llama.cpp outputs on the
   same input.
5. **The loop** and its 48-slot cache.
6. **Golden capture and speed** under the `AGENTS.md` model-run rules. Only then
   call it supported.

Open questions: the precision of the head and embeddings (read
`hf_quant_config.json`), how the relative bias behaves past 1024 on the global
layers (llama.cpp pads one zero column), and whether the MTP head is worth
porting later.

## Progress

### 2026-12-04: the reference for step 2 (cloud session, not yet run on a Mac)

Read from llama.cpp master the same day, because Hugging Face was unreachable
from the session: `conversion/inkling2.py` (how the checkpoint's experts are
stored) and `build_moe_ffn` in `src/llama-graph.cpp` (routing and `situ`).
What that settled, which the brief above did not have:

- **Only the routed experts are packed.** The converter rejects any other
  one-byte tensor. Each expert tensor is stacked `[E, rows, cols]`, its scheme
  named per tensor in `hf_quant_config.json`.
- **NVFP4** is `nvfp4_nearest` with scale format `amax_denominator`: weight
  `uint8 [E, rows, cols/2]` with the **low nibble the even column**, `_scale`
  E4M3FN `[E, rows, cols/16]` (finite, nonnegative), `_amax` f32 `[E]`,
  `_outer_scale_denominator` f32 `[1]`. Value is
  `E2M1 * E4M3(scale) * amax[e] / denominator`.
- **MXFP8** is `mxfp8_nearest`: weight E4M3FN `[E, rows, cols]`, `_scale`
  UE8M0 `[E, rows, cols/32]`; value is `E4M3 * 2^(scale - 127)`.
- **`w13` interleaves gate and up by row**: row `2i` is gate row `i`, row
  `2i+1` is up row `i`. The converter's job is to decide whether emone's layout
  keeps that interleave (one GEMV, gate and up in adjacent rows, which suits a
  fused `situ`) or splits it.
- **Routing**: sigmoid of f32 router logits; experts chosen on
  `sigmoid + e_score_correction_bias`; weights are the *unbiased* sigmoid of
  the chosen ones, divided by `(sum + 1e-20)`, times `route_scale`.
- **`situ`**: `beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb)`, and when
  `situ_linear_beta <= 0` the `up` side is used as is.

Written, test-first:

- `benchmark/inkling2_ref.py`: the numpy reference (decode tables, NVFP4 and
  MXFP8 dequant, GEMV, `situ`, routing, the routed MoE with every
  intermediate). It is the ground truth.
- `benchmark/test_inkling2_ref.py`: 21 tests (25 with `KernelDecodeTest`, below), run green here
  (`cd benchmark && python3 -m unittest test_inkling2_ref`). They check the
  reference against what it did not compute: the published code points,
  llama.cpp's own NVFP4 block decode (a different byte layout and scale
  convention), and a dense formulation of the MoE. Mutating the nibble order or
  weighing with the biased score makes them fail.
- `benchmark/inkling2_fixtures.py` writes
  `tests/Emone/Kernels/Inkling2/Inkling2Fixtures/*.json` (about 380 KB):
  code-point tables, NVFP4 and MXFP8 GEMV cases (including every code, the
  scale corners and a nibble-order case), `situ` cases, and an 8-expert top-4
  MoE in each format. `--check` and the test suite fail when they are stale.
  `situ_beta` 4 and `situ_linear_beta` 8 there are stand-ins until the real
  config is read.
- `sources/EmoneValidation/Support/Reference/Quant/Inkling2Ref.swift` and
  `tests/Emone/Kernels/Inkling2/Inkling2RefTests.swift`: the Swift CPU
  reference and its tests against those fixtures, the same shape as
  `DequantInt4GemvRef`. `Package.swift` copies the fixture folder into
  `EmoneTests`. **Not compiled**: the cloud container has no Swift. The lint
  gates that run on Linux (force-cast, func-length, sendable, arch-path) pass.

To run on the Mac (no model needed):

```bash
swift build -c release
swift test --no-parallel --filter Inkling2RefTests
cd benchmark && python3 -m unittest test_inkling2_ref
```

Next: the Metal kernels (NVFP4 and MXFP8 GEMV, then the fused gate-up with
`situ` and the down projection), each tested against `Inkling2Ref` and benched
against the int4 kernels.

### 2026-12-04: the expert kernels (cloud session, not yet compiled or run)

Written, test-first against `Inkling2Ref`:

- `sources/Emone/Metal/Inkling2/inkling2.metal`: a GEMV in each format, the
  per-expert gate-up fused with `situ` (one simdgroup reads gate row `2i` and up
  row `2i+1`, so the checkpoint's interleave is kept as is), and the down
  projection fused with the routing-weighted combine. Decoding uses no lookup
  table: E2M1 and E4M3 become half bit patterns and UE8M0 a float exponent,
  with the powers of two folded into the per-block scale.
  `KernelDecodeTest` in `test_inkling2_ref.py` checks those identities over
  every code. First cut for correctness, one simdgroup per output row; **not
  tuned or measured**.
- It compiles as **its own library** (`MetalContext.moduleLibrary`, module
  `inkling2`, listed in `shaderSubdirectories` but not `shaderModules`), so a
  compile error there throws from `Inkling2ExpertKernels.init` and cannot stop
  the shared runtime library, or any other model, from loading.
- `sources/Emone/Kernels/Inkling2/Inkling2ExpertKernels.swift`: the wrapper.
  It preconditions the block multiples and the row alignment the vector loads
  need: 8 bytes for NVFP4 and 16 for MXFP8. The converter has to keep the
  stacked expert tensors at those alignments.
- `tests/Emone/Kernels/Inkling2/Inkling2ExpertKernelTests.swift`: the
  GEMV against the fixtures and against seeded random rows of 1152 and 2304
  columns at aligned non-zero offsets, plus both routed-expert kernels against
  the MoE fixtures and against a 10-expert top-8 case (hidden 576, `n_ff` 288,
  ids out of order). The bars are `Tolerance.fp16Reduction` for single
  reductions and `fp16ChainedReduction` for the combined output.

**Not compiled and not run**: there is no Swift or Metal in the container.
What did run is a numpy emulation of the kernels' arithmetic (f32
accumulation, half `x`, `h` and outputs) on the same inputs. It came in at
relative errors of 1.5e-4 to 4.7e-4 against bars of 5e-3 and 1e-2, so a
failure on the Mac points at the Metal or Swift code, not at the tolerances.
The hidden 576 / `n_ff` 288 shape is a test size, not the model's.

To run on the Mac (no model needed):

```bash
swift build -c release
swift test --no-parallel --filter Inkling2
cd benchmark && python3 -m unittest test_inkling2_ref
```

`--filter Inkling2` runs `Inkling2RefTests` and `Inkling2ExpertKernelTests`.
If the library fails to compile, the error comes back from
`Inkling2ExpertKernels.init` as `libraryCompileFailed` with the Metal
compiler's message.

### 2026-12-04: the router (cloud session, not yet compiled or run)

Two more kernels in the same library: `inkling2_router_logits` (bfloat16
router `[E, hidden]` times half `x`, float logits) and
`inkling2_router_select` (one simdgroup: sigmoid, top-k on sigmoid + bias with
ties to the lower id and NaN last, the unbiased weights normalized and times
`route_scale`). It writes `ids` (`uint32[topK]`) and `weights` (`float[topK]`)
best first, and the expert kernels read exactly those two buffers; that pair
is the whole contract between the router and the experts. Limits, enforced by
the wrapper: at most 1024 experts and a top-k of at most 32.

The router weight is assumed **bfloat16**, the bias float32. That is a guess
until the checkpoint's dtypes are read, and the converter is where to change
it.

Tests: `router.json` (128 experts, top 8, hidden 128 as a test size, bias
that changes routes, every adjacent pair of the top nine at least 1e-5 apart),
plus the two MoE fixtures, a tie-break and NaN case at 100 experts (padding
lanes), and the whole routed MoE on the GPU from `x` alone (router into
gate-up into down). A numpy emulation of the select kernel, lane by lane,
matches every fixture's ids, with logits and weights near 1e-7 relative.

To run, as before: `swift test --no-parallel --filter Inkling2`.

Next: the converter and loader, which decide the on-disk layout and the
alignments above.

### 2026-12-04: the layer operations (cloud session, not yet compiled or run)

The parts of an Inkling 2 layer that emone has no kernel for and that need no
config to write, transcribed from llama.cpp's graph (`src/models/inkling2.cpp`
and `inkling2-loop.cpp`) into `benchmark/inkling2_layer_ref.py`, which says
where each comes from:

- **Short convolution** with its state (`convolve`): `[C, K]` weights, tap 0
  the oldest input; on the full-attention layers' K and V, input-dependent
  taps per head, lag 0 the newest; the residual, then `1/sqrt((taps ? 2 : 1)
  * K + 1)`. Its numpy test checks it against llama.cpp's own indexing.
- **L2 clip** (`clip`) on Q (with its per-channel scale), K and the relative
  query R, then the log-scaled position `tau` on the full-attention layers.
- **Depth mix** (`mix`, "block attention residuals"): RMS-normalize the states,
  score against a learned query `/sqrt(n_embd)`, softmax over the states, mix
  the normalized states.
- **Loop combine**, the elementwise end of `control`; its two rank-64
  projections are plain BF16 GEMVs.

Swift: `Inkling2LayerRef` (EmoneValidation) and `Inkling2LayerKernels` over
`Metal/Inkling2/inkling2_layer.metal`, a **separate library** from the expert
kernels, so a compile error in either stops only that one. Nothing here reads
the router's or the experts' buffers. Tests: `layer_ops.json` (fixtures,
`inkling2_layer_fixtures.py`), `Inkling2LayerRefTests`, and
`Inkling2LayerKernelTests` (fixtures, then seeded cases at 3072 channels,
2304 wide, 16 states, partial threadgroups, in place). A numpy transcription
of each kernel matches the fixtures to about 3e-4 relative (bar 5e-3), and
the conv state exactly.

Stand-ins, to replace from the real config: the relative clip 4.0 and every
test size. Assumed dtypes, for the converter to settle: conv weights
bfloat16, conv state float32, conv taps and activations half, mix queries
float32, the Q and R clip scales bfloat16.

Not started, and needing the config or the checkpoint: attention itself
(relative bias, sinks, sliding windows, the output gate), the converter and
loader, and the loop schedule (layers 6 to 17 three times).

### 2026-12-04: the real config, attention, the schedule and the tensor plan (cloud session, not yet compiled or run)

reese ran the earlier batch on the Mac: `swift build -c release` is clean and
all 27 `Inkling2` Swift tests pass (a stale `EmoneTests.xctest` bundle caused
the first fixture misses; delete it under `.build` if that recurs). reese then
pasted the checkpoint's `config.json` and `hf_quant_config.json`. Both are
kept verbatim in `tests/Emone/Kernels/Inkling2/Inkling2Fixtures/`.

**Stand-ins replaced.** `situ_beta` is the config's `mlp_gate_softcap` (4.0)
and `situ_linear_beta` its `mlp_up_softcap` (25.0), as llama.cpp maps them.
The QK clip is 22.627416997969522 and the relative clip 8.0. The fixtures were
regenerated and the tests' constants changed to match.

**Dtypes, now from `hf_quant_config.json`, not guessed.** float32: the depth-mix
queries, the router's `gate.bias` and the loop's cross-pass queries.
bfloat16: everything else in the text model, the router weight, the conv
weights, the clip scales and the relative table included. The head is
bfloat16 with a float32 output. Only the routed experts are packed: NVFP4 on
layers 0 to 19, MXFP8 on 20 to 23. The quant config says the MXFP8 block is
`[32, 32]`; llama.cpp's converter accepts only a stored `(1, 32)` block and
logs a warning on the conflict, so emone's converter must check the stored
scale shape rather than trust the config. The config also names a required
activation quantization (NVFP4 per token, `fouroversix_mae`; MXFP8 per 32).
llama.cpp does not do it, and neither does emone yet: an open question for
the golden comparison.

**Config and schedule.** `benchmark/inkling2_model.py` (`Config`, `schedule`)
and `Inkling2Config` / `Inkling2Schedule` in
`sources/Emone/Runtime/Family/Inkling2/` read `config.json`, refuse what is
not implemented (biases, shared experts, a variable loop, per-layer head
shapes, and so on, as llama.cpp refuses them) and write out every layer visit
of one token: 48 visits, the cache slot of each (slot = layer for the first
pass; later passes take 24 + (pass - 1) × 12 + (layer - 6)), what each depth
mix sees, and where the loop's messages come from. `schedule.json` is the
fixture both are held to. Conv-state channels per slot: K at 0, V at 1024,
attention output at 2048, FFN output at 4352, 6656 in all.

**Attention, one query token.** `attention_step` and `gate` in
`benchmark/inkling2_layer_ref.py`, checked in its tests against llama.cpp's
own formulation (the table padded with a zero row, the sink as an extra zero
logit). Swift: `Inkling2LayerRef.attentionStep` and `gate`, and
`Inkling2AttentionKernels` over `Metal/Inkling2/inkling2_attention.metal`,
its own library again. One threadgroup per query head, eight simdgroups each
with a running softmax over every 8th key, combined with the sink at the end;
head_dim fixed at 128, `d_rel` at most 32. The KV it reads is a plain half
`[rows, kv_heads, 128]` array whose row 0 sits at `first_pos`; the runtime's
cache does not exist yet, so that is the layout to fit, not one in use. The
relative table is float (upcast at load, 64 KB a layer). llama.cpp sizes the
table as the sliding window on the local layers and `rel_extent` on the
global ones; both are 1024 here. Tests: `attention.json` (head_dim 128,
`d_rel` 16, 6 query and 2 KV heads, extent 8 so keys fall past it: windowed,
global, keys past the query, first token), and seeded cases at 24/8 heads,
extent and window 1024 and 1100 keys, plus a three-key case where most
simdgroups are idle. A numpy transcription of the kernel, simdgroup by
simdgroup in float32, matches the reference at about 2e-4 relative (bar 5e-3)
on every case; five deliberate bugs (window off by one, bias table off by
one, wrong KV head, no sink, keys past the query unmasked) each fail it.

**Tensor plan for the converter.** `benchmark/inkling2_tensors.py` lists all
694 text-model tensors with their layer, role, stored format, the transform
the converter applies and the expected torch shape. The names and formats
come from `hf_quant_config.json`, which lists every tensor, and the plan is
held to it both ways. The shapes are derived from `config.json` and
llama.cpp's loader and converter, because the safetensors header could not be
read from here (Hugging Face refuses this container). `python3
inkling2_tensors.py --check <file.safetensors>` reads only a file's header
and lists every difference; run it on the real file before writing the
converter, and fix the plan where it is wrong. Transforms, from llama.cpp's
converter: `static_w` is flipped and transposed to `[C, K]` (tap 0 the
oldest); conv weights are squeezed to `[C, K]`; `rel_logits_proj.proj` is
transposed to a row per distance; `attn_queries.{i}` feeds layer `i + 1`;
`gate.bias` is the score correction; the cross-pass queries regroup so core
layer `6 + i` takes `[q[2i], kv[2i], kv[2i+1], q[2i+1]]` for its Q, K, V and
FFN messages; `w13` keeps its gate/up row interleave. The token embedding
goes through `embed_norm` (an RMS norm with weight) before layer 0, for text
tokens only. The vision tower and the MTP head are left out.

To run on the Mac:

    swift build -c release
    swift test --no-parallel --filter Inkling2
    cd benchmark && python3 -m unittest test_inkling2_ref test_inkling2_layer_ref test_inkling2_model test_inkling2_tensors

Next: the converter itself (once the header check passes), then a layer
forward in Swift that chains these kernels by the schedule, held to a numpy
forward of one layer on random weights.

reese ran 79705d11 on the Mac: release build clean, 34 Swift tests in 6
suites and 64 Python tests pass. (The `missing model.llm.norm.weight` line it
printed came from a test that plants that mismatch on purpose; the test now
captures its output.)

### 2026-12-04: the first converter stage (cloud session)

`tools/prepare_inkling2.py --input <checkpoint dir> --output <dir>` reads a
checkpoint already on disk (it fetches nothing) and writes the snapshot the
kernels read: `globals.safetensors`, one `layer-NN.safetensors` per layer,
and `inkling2.json`, which lists every output tensor with its file, dtype,
shape, source tensors and transform, plus the source files' sizes and header
hashes. `--plan` does every check and writes nothing. Before writing
anything it holds every header to the tensor plan and checks the packed
experts' bytes (NVFP4 scales finite and nonnegative, `amax` and the
denominator sane; MXFP8 weights not NaN, scales not 255, and a stored scale
shape of one per 32 along a row, whatever the quant config says). Output
names are emone's (`layers.5.attn.k_conv`, `layers.7.loop.msg_query`,
`layers.2.experts.w13_outer`, ...); every transform is a relayout, and the
only arithmetic is the NVFP4 outer scale, `amax / denominator` in float32,
`float[E]` per tensor, which is what the expert kernels take. Floating-point
tensors keep their dtype; the relative table is still bfloat16 there, so the
loader upcasts it for the attention kernel. Each file's data starts 64-byte
aligned. It needs only numpy.

Tests: `benchmark/test_prepare_inkling2.py` builds a synthetic checkpoint from
the real config with every size shrunk and the real quant config (so every
name, format and layer kind is the model's), converts it, and holds each
output to the source with the transform recomputed in the test: copies, both
conv layouts, the relative table, the depth-mix queries' shift, the loop's
message queries, the outer scales; a sharded input and llama.cpp's alternative
shapes give the same snapshot; and each refusal (a missing tensor, a wrong
dtype, bad NVFP4 or MXFP8 bytes, a square MXFP8 scale block, an unsupported
config, a non-empty output) leaves nothing written. Seven deliberate bugs in
the converter each fail it. `safetensors` reads the output when installed.
**Not run on the real checkpoint**: run `--plan` on it first, and measure the
conversion's time and peak memory then.

Not done: the second stage, which packs this snapshot into a `.gturbo`
install (resident tensors plus packed experts, with NVFP4 and MXFP8 as new
expert formats in `EmoneFormat` and `EmoneRepack`), and the loader. The
Python suites are not in CI yet; add them to the converter gate in `ci.yml`
before this merges.

    cd benchmark && python3 -m unittest test_inkling2_ref test_inkling2_layer_ref test_inkling2_model test_inkling2_tensors test_prepare_inkling2

reese ran `--plan` on the real checkpoint on the Mac (65e16ec7):
`checkpoint matches the plan: 792 output tensors in 25 files, 18.89 GB`. That
settles the header question: every tensor the plan names is there with the
planned dtype and one of the accepted shapes, nothing else is in the text
model, and the MXFP8 scales are stored one per 32 along a row (the square
[32, 32] block the quant config names would have failed the shape check).
`--plan` also read every packed expert's bytes, so the real NVFP4 scales are
finite and nonnegative and the MXFP8 weights carry no NaN. It does not say
which of llama.cpp's alternative shapes the file uses for the convs and the
clip scales; the converter writes the same snapshot from either.

### 2026-12-04: no `.gturbo` for now, and a numpy forward (cloud session)

**Decision: the snapshot is the install, and there is no `.gturbo` stage
yet.** Reasons, any of which reese can overrule:

- Inkling reads about 2.8 GB of weights per token, so it has to be resident;
  streaming experts from SSD, which is what the packed-expert layout is for,
  would make decode SSD-bound. 18.89 GB fits a 64 GB M1 Max.
- `GTurboPackedExpertsLayoutV1` has one `expertStride` for every layer. An
  NVFP4 expert is about 4.5 MB and an MXFP8 one about 8.2 MB, so one stride
  pads the 20 NVFP4 layers by about 9.5 GB.
- `GTurboManifestV1` and its validator are Qwen-shaped (RoPE thetas, a
  `fullAttentionLayerMask`, sub-tensor dtypes `U32`/`BF16` only). Fitting
  Inkling in means changing format code every Qwen install reads, on a branch
  meant not to touch them.

What the snapshot lacks, against a `.gturbo`, is the verified-install
receipt. `inkling2.json` now records each output file's size and sha256 (the
converter hashes as it writes), so a loader can check them; binding to the
install path, as the receipt does, is not done. Revisit `.gturbo` if a 32 GB
Mac or SSD streaming becomes a goal.

**`benchmark/inkling2_forward.py`**: decode over a snapshot, one token at a
time, with every cache slot's KV and conv state. It executes
`inkling2_model.schedule` as written (each visit reads the states the
schedule names) and builds each visit from the tested references; the module
docstring lists the wiring inside a visit, transcribed from llama.cpp's
`build_layer`. Big products in float32 from bfloat16 widened once, small ops
in float64, experts dequantized when chosen and kept in a bounded cache. The
loop controllers map `attn` to Q, `k`, `v`, `mlp` to the FFN, which was
checked against llama.cpp's `gguf-py/gguf/tensor_mapping.py` this time, not
assumed.

    python3 benchmark/inkling2_forward.py --snapshot DIR --tokens 791,6037,328 --generate 8
    python3 benchmark/inkling2_forward.py --snapshot DIR --prompt "..."   # needs `tokenizers`

Tests (`test_inkling2_forward.py`): one visit of each kind there is (local or
global, block start or not, first pass or looped; a global layer never starts
a block, so six kinds) at position 1, and four at position 10 (past the
8-key window and the 8-row relative extent), each recomputed from the
checkpoint's own tensors under their checkpoint names with the converter's
transforms done by hand; the logits likewise; every slot visited once per
token; and a snapshot whose files disagree with `inkling2.json` refused. The
synthetic config sets `log_scaling_n_floor` to 1 so `tau` matters from
position 1 (the real floor is 8192). Thirteen deliberate bugs in the forward
each fail the suite. That holds this forward to an independent reading of
the same llama.cpp source by the same author; **only a run on the real
weights against llama.cpp shows the reading is right**. That run is the next
check: same token ids into both, compare the greedy tokens and the top
logits. Measured here at full size: one NVFP4 `w13` dequantizes in 0.07 s and
the unembedding product takes 0.06 s, so the first tokens cost tens of
seconds; the bfloat16 weights widen to about 6.4 GB of float32 and 128 cached
experts take about 4 GB (both sizes counted from shapes, not measured).

Also in this commit: every Inkling Python file is now `ruff format`ted and
`ruff check` clean, which the repository's python gate requires and none of
them were. Formatting changed no fixture (regenerated, no diff).

Next: the Swift loader (open a snapshot, check sizes and hashes, map the
files into Metal buffers by tensor), then the Swift layer forward held to
`inkling2_forward` on the synthetic snapshot.

    cd benchmark && python3 -m unittest test_inkling2_ref test_inkling2_layer_ref test_inkling2_model test_inkling2_tensors test_prepare_inkling2 test_inkling2_forward

### 2026-12-04: the Swift loader and a Swift CPU forward (cloud session, not yet compiled or run)

`Inkling2Snapshot` (`sources/Emone/Runtime/Family/Inkling2/`) opens a
snapshot: `inkling2.json`'s format and version, the config, every file's size
(and SHA-256 with `.hashes`, a full read, so not the default), each file's
tensors held to the manifest in both directions, byte counts against shapes,
and every tensor 16-byte aligned for Metal. `Inkling2SnapshotBuffers` maps each
file's payload once into a shared `MTLBuffer` (`ResidentBuffer`, so pinned
like the Qwen resident range), making a tensor a (buffer, offset) pair with no
copy. `SafeTensorsFile` gained `payloadOffset`.

The Swift tests load a real snapshot: `Inkling2Fixtures/snapshot/` is the
converter's 1.8 MB output for the synthetic checkpoint (committed, with a
`.gitignore` exception for its `.safetensors`), and `forward.json` is
`inkling2_forward` run on it, every named state and the logits for five
tokens. `benchmark/inkling2_snapshot_fixtures.py` writes both; `--check`
compares the snapshot byte for byte and `forward.json` within 1e-5, and
`test_inkling2_forward` runs that check. The synthetic weights are rescaled
first to trained-model sizes (`tame`): with the converter tests' raw random
weights the stream passed 1e9 within a few layers, where float32 and float64
part ways and no second implementation could match the numbers.

`Inkling2CPUForward` (in the test target, `tests/Emone/Kernels/Inkling2/`) is
`inkling2_forward` ported line for line onto the Swift references, rounding to
float32 where numpy does. `Inkling2CPUForwardTests` holds every `mid` and
output state of every visit of every token, and the logits, to
`forward.json`: 2e-3 and 5e-4 relative. Measured in numpy, float32 against
float64 accumulation alone moves this snapshot's states by 3.3e-4 at worst and
its logits by 5.5e-5. It is the oracle for the GPU forward: every slot's KV and
conv state is open, so a GPU visit can be checked on the CPU forward's inputs
at any position.

Next, the GPU forward, which needs: the BF16 GEMV (`bf16_gemv_simd` exists in
`Metal/Quant`) wrapped for these shapes; an RMS norm with weight and a per-head
one without; offsets on the Inkling 2 kernel wrappers, which bind every buffer
at 0 while snapshot tensors sit at offsets in one buffer per file; float copies
of the BF16 tensors the kernels take as float (queries, rel tables); and a
synthetic config with `head_dim` 128, which the attention kernel fixes.

    swift test --no-parallel --filter 'Inkling2Snapshot|Inkling2CPUForward'
    cd benchmark && python3 -m unittest test_inkling2_ref test_inkling2_layer_ref test_inkling2_model test_inkling2_tensors test_prepare_inkling2 test_inkling2_forward
