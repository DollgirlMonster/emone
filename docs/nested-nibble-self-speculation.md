# Nested-nibble self-speculation: a lossless APRO-MoE

Status (2026-12-15): **design note, nothing built or measured.** Numbers marked
*measured* come from the repository (file named); everything else is arithmetic
on the install formats or an assumption, and says so.

## The idea

APRO-MoE ([arXiv 2612.16084](https://arxiv.org/abs/2612.16084)) keeps a
low-precision base of every expert in memory and reads higher-precision
refinement bits from the SSD only for the experts its policy promotes. It is
fast because most experts *run* at the base precision, so its output is not the
model's: "within 0.3 points" on MMLU and HellaSwag is a quality claim, not
equivalence.

Keep the storage split and change what the low-precision copy is used for. The
base is used only to **draft** tokens. Every token is **verified** at full
precision on emone's existing exact verify path (`EMONE_VERIFY_ROWS=1`, decode's
arithmetic, already checked token for token against plain decode by
`EmoneCLI dflash-run`). Greedy output is then byte-identical to the target
model's own decode. Speed depends on how often the draft is right, never
correctness.

For an 8-bit install, split each 8-bit code `q = 16h + l` into a high nibble
`h` and a low nibble `l`:

- **High plane (draft):** the `h` codes. With scale `16s` and bias `b + 7.5s`
  this is an ordinary 4-bit affine tensor that runs on the existing 4-bit
  kernels.
- **Low plane:** the `l` codes, read only when an expert is verified.
- **Target:** `16h + l` is exactly the code shipped today, so the target stays
  **the installed model bit for bit**. There is no re-quantization.

## Prior art, and what is new here

| Work | Draft from the target's own bits? | Target exactly the original model? | Experts streamed? |
|---|---|---|---|
| [Specter](https://arxiv.org/abs/2511.14102) (ASPLOS 2027) | separate quantized copy (abstract unclear) | not stated | yes, host memory over PCIe; the draft's routing gives multi-step expert lookahead |
| [BitNest](https://arxiv.org/abs/2610.02800) | yes, high nibble of a shared 8-bit tensor | **no**: the target is rebuilt by residual refinement so the high bits are a good W4 ("closely preserved") | no; dense 7-8B |
| [ELMoE-3D](https://arxiv.org/abs/2604.14626) (HPCA 2027) | yes, bit-sliced | not stated | no; 3D-stacked accelerator |
| [SpecMoEOff](https://arxiv.org/abs/2508.21706) | a draft model | not stated | yes, GPU and CPU |

Read from abstracts only. Low-precision self-drafting for an offloaded MoE is
established. Neither the core idea nor the storage split is new. What this note
adds, as far as the abstracts show, is the combination:

1. the draft is truncated from **the shipped codes**, so the target is the
   unmodified install;
2. the low plane is **streamed from an SSD into unified memory**, with no PCIe
   hop;
3. the target is a **GDN hybrid**, whose verify needs exact state rollback,
   which emone already has.

That is an engineering note, not a paper.

## The format, from the installs

`qwen4_35B_A3B_8Bit` is described by its own `manifest.json`: 40 layers, 256
experts, top-8, `quantGroupSize` 64, and `expertStride` 3,342,336 bytes. That
stride is 3,145,728 one-byte codes (gate, up and down, each 512 x 2,048) plus
196,608 bytes of scale and bias (4 bytes per group of 64). The 4-bit install's
stride is 1,769,472.

| | per expert | all 10,240 experts | per token (320 picks) |
|---|---|---|---|
| 8-bit, as installed | 3.34 MB | 34.2 GB (31.9 GiB) | 1.07 GB |
| High plane + scale/bias | 1.77 MB | 18.1 GB (16.9 GiB) | 0.57 GB |
| Low plane | 1.57 MB | 16.1 GB (15.0 GiB) | 0.50 GB |

The high plane plus scale/bias is exactly the 4-bit stride, so it can be served
with the 4-bit kernels. That needs a second copy of the scale/bias with `16s`
and `b + 7.5s` (2.0 GB), or a kernel that derives them from `s` and `b`
(multiplying by 16 is exact in fp16).

**Draft quality, by arithmetic.** With min-max scaling, `s = range/255`:
- **Truncated draft:** step `16s = range/15.9`, worst-case error `7.5s =
  range/34`.
- **Native 4-bit RTN on the same group:** step `range/15`, worst case
  `range/30`.

So the truncated draft is about as good as a fresh 4-bit quantization. Its
acceptance should sit near the top-1 agreement between a 4-bit and an 8-bit
model, which is unmeasured (see E2).

Truncating a **4-bit** code instead gives a 2-bit draft (`h` of `q4 = 4h + l`).
2-bit RTN models are usually poor, so acceptance there is the main unknown (E3).

## Where it can pay: the cost model

Self-speculation pays only when the draft step is much cheaper than the target
step. Let a target decode step cost 1:

- **r**: the draft step's cost relative to a target step.
- **γ**: drafts per pass.
- **α**: the chance each draft is accepted.
- **Verify:** a pass of γ+1 rows costs about **1 + 0.35γ**. This is *measured*
  on Qwen 3.6 4-bit with the four-row GDN default (bead TinyTitan-9ul.11, rows
  4 / 8 / 16 = 31.1 / 52.2 / 94.6 ms against a ~15 ms decode step).
- **Speedup:** `S = E / (γr + 1 + 0.35γ)`, where `E = (1 - α^(γ+1)) / (1 - α)`.

| α | γ | r = 0.66 | r = 0.30 | r = 0.15 |
|---|---|---|---|---|
| 0.90 | 4 | 0.81x | 1.14x | 1.37x |
| 0.95 | 6 | 0.85x | 1.23x | 1.51x |

**Assumption:** the 0.35 per row is taken from Qwen 3.6 4-bit, and an 8-bit
target's per-row cost is unmeasured.

- **r ≈ 0.6–0.7** (assumed) when the whole 8-bit expert set is resident, since
  decode is bandwidth-bound and the draft reads about half the expert bytes but
  all the same dense, attention and GDN bytes. **It loses.**
- **r is small** only when the target step is dominated by **drive reads the
  draft does not make**, that is, low-plane misses. Then the verify's per-row
  cost is also mostly I/O: each extra row costs the new distinct experts it
  pulls in, so overlap of experts across rows matters. emone has no counter of
  distinct experts per verify pass yet; that is the instrument E1 needs.

Two conclusions follow:

1. **Qwen4 35B-A3B 8-bit probably fits fully resident, so try that first.** Its
   31.9 GiB of experts plus 2.8 GB of dense weights fits a 64 GB Mac. Today it
   has no `ModelProfile` row, so it falls back to the family's 12 GiB budget
   (`ModelProfile.swift`, comment on the Qwen4 4-bit row), about 96 of 256
   slots a layer, and re-reads experts from the drive. A profile row that holds
   the whole set, as the 4-bit row does with 17 GiB, is lossless by
   construction and nothing to build. Nested drafting would then have to beat
   that baseline, which at r ≈ 0.65 it does not.
2. **The case for nested drafting is a model whose high plane fits in RAM but
   whose full width does not.** On this Mac that means 8-bit expert sets of
   roughly 35–60 GB, or the streamed Qwen3.8-Flash-Next 125B 4-bit (63 GB of
   experts) with a 2-bit truncated draft (31.5 GB resident) — *if* that draft's
   acceptance is usable.

## Experiments, in order, each with a gate

Run only with no other model process (AGENTS.md test rules), in interleaved
rounds.

- **E0. Residency baseline (no code).** Qwen4 8-bit decode tok/s at the default
  budget, then with `--expert-cache-slots` raised to hold all 256 experts a
  layer, on the usual four prompts, short context and ~22K.
  **Gate:** if full residency is stable on 64 GB and closes most of the gap to
  4-bit, file the profile row and stop here for the 35B.
- **E1. Where an 8-bit step goes.** Under the default budget: the share of
  decode time spent waiting on expert reads, and a new counter of distinct
  experts per verify pass by rows. Its purpose is to replace the assumed r and
  the assumed per-row verify cost with measurements.
- **E2. Acceptance proxy, 4-bit vs 8-bit (no new kernels).** Teacher-force the
  8-bit model's greedy output through the 4-bit install and count top-1
  agreement per position (the surprisal harness in `benchmark/divergence/`
  teacher-forces already; it needs an argmax dump). Caveat: the installs come
  from different source snapshots (`sourceSnapshotHash` differs) and the 4-bit
  honours 84 bit-width overrides, so this only bounds a truncated draft. It is
  not a measurement of one.
  **Gate:** α ≥ 0.9 at γ = 4.
- **E3. 2-bit truncated draft for the 125B.** Emulate truncation in a test
  build, on the CPU reference or a debug kernel flag, and measure teacher-forced
  top-1 agreement against Qwen3.8 4-bit on a few hundred positions.
  **Gate:** α ≥ 0.7 with the measured r from E1 giving S ≥ 1.2 in the table
  above. Otherwise the 125B case is closed.
- **E4. Build only after a gate passes**, then:
  1. a plane-split install (`EmoneRepack` writes `h` and `l` planes plus the
     draft scale/bias; the receipt covers both);
  2. a target kernel reading `16h + l`. It must be **bit-identical** to today's
     8-bit kernel: same dequantized values, same reduction order. Gates:
     `tools/golden-baseline.sh` and `dflash-run`'s token match;
  3. the draft loop on the high plane, with its routing driving low-plane
     prefetch (Specter's lookahead) through the existing prefetch ring;
  4. the low plane through the expert cache, with misses read from the drive.

## Risks and open questions

- **Verify per row.** At 0.35 of a decode step per row, verify cost caps every
  speculative scheme here, DFlash included. Cutting it (the exact checkpoint
  replay in the HybridSpec notes, sharing experts across rows) raises S for
  everything, and is worth doing before or alongside E4.
- **Draft cost on the GDN hybrid.** A self-draft runs all 40 layers, including
  GDN and attention at full cost. Only the expert reads shrink, which is why r
  stays high when the experts are resident.
- **Memory pressure.** A resident high plane (17–19 GB for the 35B) competes
  with the prompt cache's RAM tier and with a second model being switched in.
  The server holds one primary model at a time.
- **No Qwen4 DFlash drafter is installed** (`models/drafters/` has only Qwen
  3.6's). If one exists upstream, it is a far cheaper draft (7.7 ms for a whole
  block on Qwen 3.6, *measured*) and would beat a self-draft wherever both
  apply.
