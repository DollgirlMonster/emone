#!/usr/bin/env python3
"""numpy reference for Inkling 2's routed-expert formats and MoE.

This is the ground truth the Swift reference and the Metal kernels are tested
against. It runs anywhere numpy does and loads no model.

What it covers, and where each definition comes from:

- E2M1, E4M3FN and UE8M0 decoding: the OCP Microscaling spec, and the tables in
  llama.cpp's Inkling 2 converter (`conversion/inkling2.py`, `_E2M1`,
  `_e4m3_table`).
- The checkpoint's two expert formats, as llama.cpp's converter reads them from
  `hf_quant_config.json`:
    - `nvfp4_nearest`, scale format `amax_denominator`:
        weight `uint8 [E, rows, cols/2]`, two E2M1 codes per byte, the LOW nibble
        is the even column. `_scale` is E4M3FN `[E, rows, cols/16]`, one per 16
        columns, finite and nonnegative. `_amax` is f32 `[E]` and
        `_outer_scale_denominator` f32 `[1]`.
        value = E2M1(code) * E4M3(scale) * amax[e] / denominator
    - `mxfp8_nearest`:
        weight E4M3FN `[E, rows, cols]`, `_scale` UE8M0 `[E, rows, cols/32]`.
        value = E4M3(code) * 2^(scale - 127)
  Only the routed experts (`w13_weight`, `w2_weight`) are packed; the converter
  rejects any other one-byte tensor, so attention, the router and the head stay
  floating point.
- `w13` interleaves gate and up by row: row 2i is gate row i, row 2i+1 is up
  row i (the converter's `packed[half::2]`, half 0 first, and llama.cpp takes
  the first half of the fused gate_up as the gate).
- Routing and `situ`: llama.cpp `build_moe_ffn` with `LLM_FFN_SITU`,
  `norm_w=true`, `LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID`, a selection bias
  (`e_score_correction_bias`), `expert_weights_norm_eps = 1e-20` and the scale
  `expert_weights_scale` (`route_scale`).

Read from llama.cpp master on 2026-12-04, not from the checkpoint itself:
Hugging Face was unreachable from the session that wrote this. Check the real
`hf_quant_config.json` and `config.json` against these definitions before the
converter relies on them.

Everything here computes in float64, so the only rounding is the format's own.
"""

from __future__ import annotations

import numpy as np

NVFP4_BLOCK = 16
MXFP8_BLOCK = 32
# NVFP4's usual global-scale denominator, E4M3 max times E2M1 max. Only the
# fixture quantizer uses it; a checkpoint carries its own denominator.
NVFP4_DEFAULT_DENOMINATOR = 448.0 * 6.0
ROUTE_NORM_EPS = 1e-20

E2M1_VALUES = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float64,
)


def _e4m3fn_table() -> np.ndarray:
    codes = np.arange(256)
    exponent = (codes & 0x7F) >> 3
    mantissa = (codes & 7).astype(np.float64)
    values = np.where(
        exponent == 0,
        np.ldexp(mantissa, -9),
        np.ldexp(1.0 + mantissa / 8.0, exponent - 7),
    )
    values = np.where(codes & 0x80, -values, values)
    values[(codes & 0x7F) == 0x7F] = np.nan
    return values


def _ue8m0_table() -> np.ndarray:
    values = np.ldexp(1.0, np.arange(256) - 127)
    values[255] = np.nan
    return values


E4M3FN_VALUES = _e4m3fn_table()
UE8M0_VALUES = _ue8m0_table()


# --------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------


def unpack_e2m1(packed: np.ndarray) -> np.ndarray:
    """`uint8 [..., cols/2]` -> codes `uint8 [..., cols]`, low nibble first."""
    packed = np.asarray(packed, dtype=np.uint8)
    codes = np.empty(packed.shape[:-1] + (packed.shape[-1] * 2,), dtype=np.uint8)
    codes[..., 0::2] = packed & 0x0F
    codes[..., 1::2] = packed >> 4
    return codes


def pack_e2m1(codes: np.ndarray) -> np.ndarray:
    codes = np.asarray(codes, dtype=np.uint8)
    if codes.shape[-1] % 2:
        raise ValueError("E2M1 codes pack in pairs")
    if (codes > 15).any():
        raise ValueError("E2M1 codes are 4 bits")
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).astype(np.uint8)


def nvfp4_outer_scale(amax: float, denominator: float) -> float:
    if not np.isfinite(amax) or amax < 0:
        raise ValueError(f"NVFP4 amax must be finite and nonnegative, got {amax}")
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError(f"NVFP4 denominator must be finite and positive, got {denominator}")
    return float(amax) / float(denominator)


def dequant_nvfp4(packed: np.ndarray, scales: np.ndarray, outer_scale: float) -> np.ndarray:
    """One expert's NVFP4 matrix: `[rows, cols/2]`, `[rows, cols/16]` -> f64 `[rows, cols]`."""
    packed = np.asarray(packed, dtype=np.uint8)
    scales = np.asarray(scales, dtype=np.uint8)
    rows, half_cols = packed.shape
    cols = half_cols * 2
    if cols % NVFP4_BLOCK:
        raise ValueError(f"NVFP4 needs cols % {NVFP4_BLOCK} == 0, got {cols}")
    if scales.shape != (rows, cols // NVFP4_BLOCK):
        raise ValueError(f"NVFP4 scales {scales.shape} do not fit weight [{rows}, {cols}]")
    if (scales & 0x80).any() or (scales == 0x7F).any():
        raise ValueError("NVFP4 block scales must be finite and nonnegative")
    values = E2M1_VALUES[unpack_e2m1(packed)]
    block = E4M3FN_VALUES[scales]
    values = values.reshape(rows, -1, NVFP4_BLOCK) * block[:, :, None]
    return values.reshape(rows, cols) * outer_scale


def dequant_mxfp8(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """One expert's MXFP8 matrix: E4M3FN `[rows, cols]`, UE8M0 `[rows, cols/32]` -> f64."""
    codes = np.asarray(codes, dtype=np.uint8)
    scales = np.asarray(scales, dtype=np.uint8)
    rows, cols = codes.shape
    if cols % MXFP8_BLOCK:
        raise ValueError(f"MXFP8 needs cols % {MXFP8_BLOCK} == 0, got {cols}")
    if scales.shape != (rows, cols // MXFP8_BLOCK):
        raise ValueError(f"MXFP8 scales {scales.shape} do not fit weight [{rows}, {cols}]")
    if (scales == 255).any():
        raise ValueError("UE8M0 byte 255 is NaN")
    values = E4M3FN_VALUES[codes]
    if np.isnan(values).any():
        raise ValueError("E4M3FN NaN in MXFP8 weight")
    block = UE8M0_VALUES[scales]
    return (values.reshape(rows, -1, MXFP8_BLOCK) * block[:, :, None]).reshape(rows, cols)


def split_w13(w13: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row-interleaved `[2*n_ff, ...]` -> (gate, up), each `[n_ff, ...]`."""
    if w13.shape[0] % 2:
        raise ValueError("w13 needs an even row count")
    return w13[0::2], w13[1::2]


# --------------------------------------------------------------------------
# Quantizing (fixtures only)
# --------------------------------------------------------------------------


def _nearest_code(values: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Index of the nearest finite entry; ties go to the lower code."""
    finite = np.where(np.isnan(table), np.inf, table)
    distance = np.abs(values[..., None] - finite)
    return np.argmin(distance, axis=-1).astype(np.uint8)


def quantize_nvfp4(weight: np.ndarray, denominator: float = NVFP4_DEFAULT_DENOMINATOR):
    """Round-to-nearest NVFP4 of one `[rows, cols]` matrix.

    Returns (packed, scales, amax). The quantizer is only here to make fixtures
    that look like a checkpoint; the tests check the decoder, not this.
    """
    weight = np.asarray(weight, dtype=np.float64)
    rows, cols = weight.shape
    amax = float(np.max(np.abs(weight)))
    outer = nvfp4_outer_scale(amax, denominator) if amax > 0 else 1.0
    blocks = weight.reshape(rows, -1, NVFP4_BLOCK)
    block_amax = np.max(np.abs(blocks), axis=-1)
    nonneg = E4M3FN_VALUES.copy()
    nonneg[128:] = np.nan
    scales = _nearest_code(block_amax / 6.0 / outer, nonneg)
    block_scale = E4M3FN_VALUES[scales] * outer
    safe = np.where(block_scale > 0, block_scale, 1.0)
    codes = _nearest_code(blocks / safe[:, :, None], E2M1_VALUES)
    codes = np.where(block_scale[:, :, None] > 0, codes, 0).astype(np.uint8)
    return pack_e2m1(codes.reshape(rows, cols)), scales, amax


def quantize_mxfp8(weight: np.ndarray):
    """Round-to-nearest MXFP8 of one `[rows, cols]` matrix -> (codes, scales)."""
    weight = np.asarray(weight, dtype=np.float64)
    rows, cols = weight.shape
    blocks = weight.reshape(rows, -1, MXFP8_BLOCK)
    block_amax = np.max(np.abs(blocks), axis=-1)
    # Smallest power of two that keeps the block within E4M3's 448.
    exponent = np.where(
        block_amax > 0, np.ceil(np.log2(np.maximum(block_amax, 1e-300) / 448.0)), -127
    )
    scales = np.clip(exponent + 127, 0, 254).astype(np.uint8)
    scaled = blocks / UE8M0_VALUES[scales][:, :, None]
    codes = _nearest_code(scaled, E4M3FN_VALUES)
    return codes.reshape(rows, cols), scales


# --------------------------------------------------------------------------
# GEMV, situ, MoE
# --------------------------------------------------------------------------


def gemv(weight: np.ndarray, x: np.ndarray) -> np.ndarray:
    """y[m] = sum_n W[m, n] x[n], in float64."""
    return np.asarray(weight, dtype=np.float64) @ np.asarray(x, dtype=np.float64)


def situ(gate: np.ndarray, up: np.ndarray, beta: float, linear_beta: float) -> np.ndarray:
    """beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb); `up` is left alone when lb <= 0."""
    gate = np.asarray(gate, dtype=np.float64)
    up = np.asarray(up, dtype=np.float64)
    with np.errstate(
        over="ignore"
    ):  # exp(-gate) overflows to inf for a very negative gate: sigmoid 0
        act = beta * np.tanh(gate / beta) * (1.0 / (1.0 + np.exp(-gate)))
    if linear_beta > 0:
        up = linear_beta * np.tanh(up / linear_beta)
    return act * up


def route(logits: np.ndarray, bias: np.ndarray | None, top_k: int, route_scale: float):
    """Sigmoid routing. Returns (expert ids, weights), best first.

    Experts are chosen on sigmoid(logits) + bias; the weights use the unbiased
    sigmoid, normalized over the chosen experts, then scaled. Ties in the
    selection go to the lower expert id.
    """
    logits = np.asarray(logits, dtype=np.float64)
    probs = 1.0 / (1.0 + np.exp(-logits))
    selection = probs if bias is None else probs + np.asarray(bias, dtype=np.float64)
    order = np.lexsort((np.arange(selection.size), -selection))
    ids = order[:top_k]
    weights = probs[ids]
    weights = weights / (weights.sum() + ROUTE_NORM_EPS)
    return ids.astype(np.int64), weights * route_scale


def expert_ffn(
    gate_w: np.ndarray,
    up_w: np.ndarray,
    down_w: np.ndarray,
    x: np.ndarray,
    beta: float,
    linear_beta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """One expert: returns (the situ activation `[n_ff]`, the down output `[hidden]`)."""
    h = situ(gemv(gate_w, x), gemv(up_w, x), beta, linear_beta)
    return h, gemv(down_w, h)


def moe(
    x: np.ndarray,
    router_w: np.ndarray,
    router_bias: np.ndarray | None,
    experts: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    top_k: int,
    route_scale: float,
    beta: float,
    linear_beta: float,
) -> dict:
    """The routed MoE for one token. `experts[e]` is (gate, up, down), dequantized.

    Returns every intermediate, so a failing kernel test can say which stage
    went wrong: logits, ids, weights, per-chosen-expert activation and output,
    and y.
    """
    logits = gemv(router_w, x)
    ids, weights = route(logits, router_bias, top_k, route_scale)
    hs, outs = [], []
    y = np.zeros(experts[0][2].shape[0], dtype=np.float64)
    for e, w in zip(ids, weights, strict=True):
        gate_w, up_w, down_w = experts[e]
        h, out = expert_ffn(gate_w, up_w, down_w, x, beta, linear_beta)
        hs.append(h)
        outs.append(out)
        y += w * out
    return {
        "logits": logits,
        "ids": ids,
        "weights": weights,
        "h": np.stack(hs),
        "expert_out": np.stack(outs),
        "y": y,
    }
