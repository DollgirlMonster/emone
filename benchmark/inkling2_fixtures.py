#!/usr/bin/env python3
"""Write the Inkling 2 kernel fixtures from `inkling2_ref`.

    cd benchmark && python3 inkling2_fixtures.py          # rewrite them
    cd benchmark && python3 inkling2_fixtures.py --check  # fail if stale

The output is deterministic (fixed seeds, sorted keys), and
`test_inkling2_ref` fails when the committed files differ from a fresh run, so
a change to the reference that moves a number shows up as a diff to review,
not as a silent drift between the Python and Swift sides.

Conventions in every file:
- bytes are lowercase hex strings, row-major, exactly as the checkpoint lays
  them out (so `w13` keeps its gate/up row interleave);
- every float is exactly representable in float32 and written as the
  shortest decimal that round-trips, so a Swift `Float` reads it exactly;
- activations `x` are float16-exact, because emone's kernels take half inputs;
- expected outputs are the float64 reference rounded once to float32;
- NaN is written as null.

`situ_beta` and `situ_linear_beta` are the checkpoint's `mlp_gate_softcap`
(4.0) and `mlp_up_softcap` (25.0), which is how llama.cpp's converter maps them
(`add_activation_situ_beta` / `add_activation_situ_linear_beta`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import inkling2_ref as ref

OUT_DIR = (
    Path(__file__).resolve().parent.parent
    / "tests"
    / "Emone"
    / "Kernels"
    / "Inkling2"
    / "Inkling2Fixtures"
)

SITU_BETA = 4.0
SITU_LINEAR_BETA = 25.0
ROUTE_SCALE = 8.0


def _f32(values) -> list:
    out = []
    for v in np.asarray(values, dtype=np.float64).ravel():
        out.append(None if np.isnan(v) else float(np.float32(v)))
    return out


def _hex(values: np.ndarray) -> str:
    return np.ascontiguousarray(values, dtype=np.uint8).tobytes().hex()


def _half_exact(rng: np.random.Generator, n: int, scale: float = 1.0) -> np.ndarray:
    return (rng.uniform(-scale, scale, n).astype(np.float16)).astype(np.float64)


def _bf16_exact(values: np.ndarray) -> np.ndarray:
    bits = np.asarray(values, dtype=np.float32).view(np.uint32)
    return (bits & 0xFFFF0000).view(np.float32).astype(np.float64)


def tables() -> dict:
    return {
        "e2m1": _f32(ref.E2M1_VALUES),
        "e4m3fn": _f32(ref.E4M3FN_VALUES),
        "ue8m0": _f32(ref.UE8M0_VALUES),
    }


def _nvfp4_case(name: str, packed, scales, amax, denominator, x) -> dict:
    w = ref.dequant_nvfp4(packed, scales, ref.nvfp4_outer_scale(amax, denominator))
    rows, cols = w.shape
    return {
        "name": name,
        "rows": rows,
        "cols": cols,
        "packed": _hex(packed),
        "scales": _hex(scales),
        "amax": float(np.float32(amax)),
        "denominator": float(np.float32(denominator)),
        "x": _f32(x),
        "w": _f32(w),
        "y": _f32(ref.gemv(w, x)),
    }


def nvfp4_gemv() -> dict:
    rng = np.random.default_rng(0x1A4B_0001)
    rows, cols = 8, 128
    cases = []

    weight = rng.normal(0, 0.05, (rows, cols))
    packed, scales, amax = ref.quantize_nvfp4(weight)
    amax = float(np.float32(amax))  # the checkpoint stores amax as f32
    cases.append(
        _nvfp4_case(
            "quantized-normal",
            packed,
            scales,
            amax,
            ref.NVFP4_DEFAULT_DENOMINATOR,
            _half_exact(rng, cols),
        )
    )

    # Every code in every row, and the scale corners: zero, the smallest
    # subnormal, the largest subnormal, one, and the largest finite.
    codes = np.tile(np.arange(16, dtype=np.uint8), (rows, cols // 16))
    for r in range(rows):
        codes[r] = np.roll(codes[r], 3 * r)
    packed = ref.pack_e2m1(codes)
    corner = np.array([0x00, 0x01, 0x07, 0x08, 0x38, 0x7E], dtype=np.uint8)
    scales = rng.choice(np.arange(0x08, 0x50, dtype=np.uint8), (rows, cols // 16))
    for r in range(rows):
        scales[r, : corner.size] = np.roll(corner, r)
    # Exact powers of two for the outer scale, so the corners stay exact.
    cases.append(
        _nvfp4_case("all-codes-scale-corners", packed, scales, 2.0, 256.0, _half_exact(rng, cols))
    )

    # Odd byte offsets catch a nibble-order swap that a symmetric fixture hides.
    codes = np.zeros((rows, cols), dtype=np.uint8)
    codes[:, 0::2] = 0x2  # 1.0 in even columns
    codes[:, 1::2] = 0xF  # -6.0 in odd columns
    cases.append(
        _nvfp4_case(
            "nibble-order",
            ref.pack_e2m1(codes),
            np.full((rows, cols // 16), 0x38, dtype=np.uint8),
            1.0,
            1.0,
            np.ones(cols),
        )
    )
    return {"format": "nvfp4", "block": ref.NVFP4_BLOCK, "cases": cases}


def _mxfp8_case(name: str, codes, scales, x) -> dict:
    w = ref.dequant_mxfp8(codes, scales)
    rows, cols = w.shape
    return {
        "name": name,
        "rows": rows,
        "cols": cols,
        "codes": _hex(codes),
        "scales": _hex(scales),
        "x": _f32(x),
        "w": _f32(w),
        "y": _f32(ref.gemv(w, x)),
    }


def mxfp8_gemv() -> dict:
    rng = np.random.default_rng(0x1A4B_0002)
    rows, cols = 8, 128
    cases = []

    weight = rng.normal(0, 0.05, (rows, cols))
    codes, scales = ref.quantize_mxfp8(weight)
    cases.append(_mxfp8_case("quantized-normal", codes, scales, _half_exact(rng, cols)))

    # Every finite code (both signs, subnormals, +-448), scales around 2^0.
    finite = np.array([c for c in range(256) if (c & 0x7F) != 0x7F], dtype=np.uint8)
    codes = np.resize(finite, rows * cols).reshape(rows, cols)
    scales = rng.integers(117, 132, (rows, cols // 32)).astype(np.uint8)
    cases.append(_mxfp8_case("all-finite-codes", codes, scales, _half_exact(rng, cols, scale=0.01)))
    return {"format": "mxfp8", "block": ref.MXFP8_BLOCK, "cases": cases}


def situ_cases() -> dict:
    rng = np.random.default_rng(0x1A4B_0003)
    gate = np.concatenate([rng.normal(0, 3, 56), [-40, -12, -1e-3, 0, 1e-3, 12, 40, 80]])
    up = np.concatenate([rng.normal(0, 6, 56), [-90, -20, 0, 1e-3, 20, 90, -5, 5]])
    gate = np.float32(gate).astype(np.float64)
    up = np.float32(up).astype(np.float64)
    cases = []
    for beta, lb in ((SITU_BETA, SITU_LINEAR_BETA), (1.5, 3.0), (SITU_BETA, 0.0)):
        cases.append(
            {
                "beta": beta,
                "linear_beta": lb,
                "gate": _f32(gate),
                "up": _f32(up),
                "out": _f32(ref.situ(gate, up, beta, lb)),
            }
        )
    return {"cases": cases}


def _moe(fmt: str, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    hidden, n_ff, n_experts, top_k, n_tokens = 64, 32, 8, 4, 3
    router_w = _bf16_exact(rng.normal(0, 0.3, (n_experts, hidden)))
    router_bias = np.float32(rng.normal(0, 0.15, n_experts)).astype(np.float64)

    experts, w13_hex, w13_scales, w2_hex, w2_scales, amax13, amax2 = [], [], [], [], [], [], []
    for _ in range(n_experts):
        w13 = rng.normal(0, 0.08, (2 * n_ff, hidden))
        w2 = rng.normal(0, 0.08, (hidden, n_ff))
        if fmt == "nvfp4":
            p13, s13, a13 = ref.quantize_nvfp4(w13)
            p2, s2, a2 = ref.quantize_nvfp4(w2)
            a13, a2 = float(np.float32(a13)), float(np.float32(a2))
            d = ref.NVFP4_DEFAULT_DENOMINATOR
            dq13 = ref.dequant_nvfp4(p13, s13, ref.nvfp4_outer_scale(a13, d))
            dq2 = ref.dequant_nvfp4(p2, s2, ref.nvfp4_outer_scale(a2, d))
            amax13.append(a13)
            amax2.append(a2)
        else:
            p13, s13 = ref.quantize_mxfp8(w13)
            p2, s2 = ref.quantize_mxfp8(w2)
            dq13, dq2 = ref.dequant_mxfp8(p13, s13), ref.dequant_mxfp8(p2, s2)
        w13_hex.append(_hex(p13))
        w13_scales.append(_hex(s13))
        w2_hex.append(_hex(p2))
        w2_scales.append(_hex(s2))
        gate_w, up_w = ref.split_w13(dq13)
        experts.append((gate_w, up_w, dq2))

    tokens = []
    unbiased_differs = False
    for _ in range(n_tokens):
        x = _half_exact(rng, hidden)
        r = ref.moe(
            x, router_w, router_bias, experts, top_k, ROUTE_SCALE, SITU_BETA, SITU_LINEAR_BETA
        )
        # A near-tie at the top-k boundary would let float noise in another
        # implementation pick a different expert; keep the margin wide.
        probs = 1.0 / (1.0 + np.exp(-r["logits"]))
        ranked = np.sort(probs + router_bias)[::-1]
        if ranked[top_k - 1] - ranked[top_k] < 1e-4:
            raise SystemExit(f"moe_{fmt}: top-{top_k} margin too thin; pick another seed")
        plain, _ = ref.route(r["logits"], None, top_k, ROUTE_SCALE)
        unbiased_differs |= set(plain.tolist()) != set(r["ids"].tolist())
        tokens.append(
            {
                "x": _f32(x),
                "logits": _f32(r["logits"]),
                "ids": [int(i) for i in r["ids"]],
                "weights": _f32(r["weights"]),
                "h": _f32(r["h"]),
                "expert_out": _f32(r["expert_out"]),
                "y": _f32(r["y"]),
            }
        )
    # The bias must change at least one route, or the fixture cannot tell a
    # kernel that ignores it from one that applies it.
    if not unbiased_differs:
        raise SystemExit(f"moe_{fmt}: the selection bias changed no route; pick another seed")

    out = {
        "format": fmt,
        "hidden": hidden,
        "n_ff": n_ff,
        "n_experts": n_experts,
        "top_k": top_k,
        "route_scale": ROUTE_SCALE,
        "situ_beta": SITU_BETA,
        "situ_linear_beta": SITU_LINEAR_BETA,
        "router_w": _f32(router_w),
        "router_bias": _f32(router_bias),
        "w13": w13_hex,
        "w13_scales": w13_scales,
        "w2": w2_hex,
        "w2_scales": w2_scales,
        "tokens": tokens,
    }
    if fmt == "nvfp4":
        out["w13_amax"] = amax13
        out["w2_amax"] = amax2
        out["denominator"] = ref.NVFP4_DEFAULT_DENOMINATOR
    return out


def router() -> dict:
    """The router alone at the model's expert count: 128 experts, top 8.

    `hidden` is a test size, not the model's. The router weight is bfloat16
    (exact here), the bias float32, x float16, as the kernel takes them.
    """
    rng = np.random.default_rng(0x1A4B_0006)
    hidden, n_experts, top_k, n_tokens = 128, 128, 8, 4
    router_w = _bf16_exact(rng.normal(0, 0.09, (n_experts, hidden)))
    router_bias = np.float32(rng.normal(0, 0.05, n_experts)).astype(np.float64)
    tokens = []
    unbiased_differs = False
    for _ in range(n_tokens):
        x = _half_exact(rng, hidden)
        logits = ref.gemv(router_w, x)
        ids, weights = ref.route(logits, router_bias, top_k, ROUTE_SCALE)
        probs = 1.0 / (1.0 + np.exp(-logits))
        ranked = np.sort(probs + router_bias)[::-1]
        # Float32 noise is ~1e-7 here; keep every adjacent pair in the top
        # k + 1 apart by far more, so the order itself is checkable.
        if np.min(ranked[:top_k] - ranked[1 : top_k + 1]) < 1e-5:
            raise SystemExit("router: ranking margin too thin; pick another seed")
        plain, _ = ref.route(logits, None, top_k, ROUTE_SCALE)
        unbiased_differs |= set(plain.tolist()) != set(ids.tolist())
        tokens.append(
            {
                "x": _f32(x),
                "logits": _f32(logits),
                "ids": [int(i) for i in ids],
                "weights": _f32(weights),
            }
        )
    if not unbiased_differs:
        raise SystemExit("router: the selection bias changed no route; pick another seed")
    return {
        "hidden": hidden,
        "n_experts": n_experts,
        "top_k": top_k,
        "route_scale": ROUTE_SCALE,
        "router_w": _f32(router_w),
        "router_bias": _f32(router_bias),
        "tokens": tokens,
    }


def build() -> dict[str, dict]:
    return {
        "tables.json": tables(),
        "nvfp4_gemv.json": nvfp4_gemv(),
        "mxfp8_gemv.json": mxfp8_gemv(),
        "situ.json": situ_cases(),
        "moe_nvfp4.json": _moe("nvfp4", 0x1A4B_0004),
        "moe_mxfp8.json": _moe("mxfp8", 0x1A4B_0005),
        "router.json": router(),
    }


def render(doc: dict) -> str:
    return json.dumps(doc, sort_keys=True, indent=1, allow_nan=False) + "\n"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check", action="store_true", help="fail if the committed fixtures are stale"
    )
    args = parser.parse_args(argv)
    stale = []
    for name, doc in build().items():
        path = OUT_DIR / name
        text = render(doc)
        if args.check:
            if not path.is_file() or path.read_text() != text:
                stale.append(name)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    if stale:
        print("stale fixtures: " + ", ".join(stale), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
