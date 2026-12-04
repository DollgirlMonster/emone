#!/usr/bin/env python3
"""numpy reference for the Inkling 2 layer operations emone does not have yet.

Ground truth for `Inkling2LayerRef` (Swift) and the layer kernels in
`Metal/Inkling2/inkling2.metal`. Decode only: one token at a time. Loads no
model.

Every definition is transcribed from llama.cpp's graph for the model
(`src/models/inkling2.cpp` and `src/models/inkling2-loop.cpp`, master on
2026-12-04), not from the checkpoint or its config, which were not readable
from the session that wrote this:

- `l2_clip`, llama.cpp `clip`: after an optional per-channel scale, each row
  is scaled down to an L2 norm of at most `threshold`:
  `t * x / max(|x|, t)`. Q is clipped with `attn_q_clip` as the scale, K with
  none, the relative-position query R with `attn_rel_clip`.
- `log_scale`, the `tau` of `build_inputs`: `1 + alpha * log(max(1,
  (pos + 1) / floor))`. It multiplies Q and R on the full-attention layers.
- `depth_mix`, llama.cpp `mix` ("block attention residuals"): the earlier block
  outputs and the current stream are RMS-normalized (eps 1e-6, no weight),
  scored against learned queries with scale `1/sqrt(n_embd)`, softmaxed over
  the states, and the output is that mix of the *normalized* states. The
  queries are used as stored.
- `short_conv_step`, llama.cpp `convolve`: a causal convolution over the last
  `K` inputs per channel (`ggml_ssm_conv`, weight `[C, K]`, tap 0 the oldest),
  plus, on the full-attention layers' K and V, input-dependent taps per head
  (`taps [H, K]`, lag 0 the *newest* input), then the residual and a scale:
  `(cur + conv) / sqrt((taps ? 2 : 1) * K + 1)`. The state is the last
  `K - 1` inputs per channel.
- `loop_control`, llama.cpp `control`: on the looped passes, each of the Q, K,
  V and FFN inputs takes the previous pass's message through a rank-r
  controller: `gate = down @ [rms(cur); rms(msg)]` (eps 1e-6, no weight),
  `out = cur - tanh(forget @ gate) * cur + tanh(gain @ gate) * msg`.

Everything computes in float64.
"""

from __future__ import annotations

import numpy as np

MIX_EPS = 1e-6
CONTROL_EPS = 1e-6


def rms_norm(x: np.ndarray, eps: float, weight: np.ndarray | None = None) -> np.ndarray:
    """`x / sqrt(mean(x^2) + eps)` over the last axis, times `weight` if given."""
    x = np.asarray(x, dtype=np.float64)
    out = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return out if weight is None else out * np.asarray(weight, dtype=np.float64)


def l2_clip(x: np.ndarray, scale: np.ndarray | None, threshold: float) -> np.ndarray:
    """Each row of `x [rows, d]`, times `scale` if given, to an L2 norm of at
    most `threshold`."""
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError(f"clip threshold must be finite and positive, got {threshold}")
    x = np.asarray(x, dtype=np.float64)
    if scale is not None:
        x = x * np.asarray(scale, dtype=np.float64)
    norm = np.sqrt(np.sum(x * x, axis=-1, keepdims=True))
    return threshold * x / np.maximum(norm, threshold)


def log_scale(pos: int, floor: int, alpha: float) -> float:
    if floor <= 0 or not np.isfinite(alpha) or alpha < 0:
        raise ValueError(f"log scale needs floor > 0 and alpha >= 0, got {floor}, {alpha}")
    return 1.0 + alpha * np.log(max(1.0, (pos + 1) / floor))


def depth_mix(states: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """`states [S, n]` (the earlier block outputs and the current stream, raw),
    `queries [Q, n]`; returns `[Q, n]`."""
    states = np.asarray(states, dtype=np.float64)
    queries = np.asarray(queries, dtype=np.float64)
    normed = rms_norm(states, MIX_EPS)
    scores = queries @ normed.T / np.sqrt(states.shape[-1])
    scores -= scores.max(axis=-1, keepdims=True)
    p = np.exp(scores)
    p /= p.sum(axis=-1, keepdims=True)
    return p @ normed


def short_conv_step(cur: np.ndarray, history: np.ndarray, weight: np.ndarray,
                    taps: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """One token of the short convolution.

    `cur [C]`; `history [C, K-1]`, oldest first; `weight [C, K]`, tap 0 the
    oldest input; `taps [H, K]` or None, lag 0 the newest input, channel `c`
    in head `c // (C // H)`. Returns `(out [C], new history [C, K-1])`.
    """
    cur = np.asarray(cur, dtype=np.float64)
    history = np.asarray(history, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    channels, k = weight.shape
    if cur.shape != (channels,) or history.shape != (channels, k - 1):
        raise ValueError(f"short conv shapes: cur {cur.shape}, history {history.shape}, weight {weight.shape}")
    window = np.concatenate([history, cur[:, None]], axis=1)  # [C, K], oldest first
    conv = np.sum(window * weight, axis=1)
    if taps is not None:
        taps = np.asarray(taps, dtype=np.float64)
        heads = taps.shape[0]
        if taps.shape != (heads, k) or channels % heads:
            raise ValueError(f"short conv taps {taps.shape} for {channels} channels")
        per_channel = np.repeat(taps, channels // heads, axis=0)  # [C, K], lag order
        conv = conv + np.sum(window[:, ::-1] * per_channel, axis=1)
    out = (cur + conv) / np.sqrt((2 if taps is not None else 1) * k + 1)
    return out, window[:, 1:]


def loop_control(cur: np.ndarray, message: np.ndarray, down: np.ndarray,
                 gain: np.ndarray, forget: np.ndarray) -> np.ndarray:
    """`cur, message [n]`; `down [r, 2n]`; `gain, forget [n, r]`."""
    cur = np.asarray(cur, dtype=np.float64)
    message = np.asarray(message, dtype=np.float64)
    gate = np.asarray(down, dtype=np.float64) @ np.concatenate(
        [rms_norm(cur, CONTROL_EPS), rms_norm(message, CONTROL_EPS)])
    g = np.tanh(np.asarray(gain, dtype=np.float64) @ gate)
    f = np.tanh(np.asarray(forget, dtype=np.float64) @ gate)
    return cur - f * cur + g * message


def loop_combine(cur: np.ndarray, message: np.ndarray, gain_pre: np.ndarray,
                 forget_pre: np.ndarray) -> np.ndarray:
    """The elementwise end of `loop_control`, given the two projections."""
    cur = np.asarray(cur, dtype=np.float64)
    return cur - np.tanh(forget_pre) * cur + np.tanh(gain_pre) * np.asarray(message, dtype=np.float64)
