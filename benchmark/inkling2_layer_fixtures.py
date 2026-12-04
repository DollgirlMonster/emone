#!/usr/bin/env python3
"""Write the Inkling 2 layer-op fixtures from `inkling2_layer_ref`.

    cd benchmark && python3 inkling2_layer_fixtures.py          # rewrite them
    cd benchmark && python3 inkling2_layer_fixtures.py --check  # fail if stale

Same conventions as `inkling2_fixtures.py`: deterministic, every float
float32-exact, inputs the kernels take as half are half-exact, weights they
take as bfloat16 are bfloat16-exact, expected outputs are the float64
reference rounded once to float32.

The clip thresholds are the config's `qk_l2_clip_threshold` (16 * sqrt(2))
and `rel_l2_clip_threshold`; the widths are the model's head_dim (128) and
d_rel (16), with fewer heads than the model's 24 to keep the fixture small.
"""

from __future__ import annotations

import sys

import numpy as np

import inkling2_layer_ref as ref
from inkling2_fixtures import OUT_DIR, _bf16_exact, _f32, render

QK_CLIP = 22.627416997969522
REL_CLIP = 8.0


def _half(rng: np.random.Generator, shape, scale: float) -> np.ndarray:
    return rng.normal(0, scale, shape).astype(np.float16).astype(np.float64)


def conv_cases(rng: np.random.Generator) -> list[dict]:
    cases = []
    for name, heads in (("static", 0), ("dynamic", 8)):
        channels, k, steps = 64, 4, 3
        weight = _bf16_exact(rng.normal(0, 0.4, (channels, k)))
        history = np.float32(rng.normal(0, 1, (channels, k - 1))).astype(np.float64)
        xs = _half(rng, (steps, channels), 1.0)
        taps = _half(rng, (steps, heads, k), 0.4) if heads else None
        outs = []
        hist = history
        for t in range(steps):
            out, hist = ref.short_conv_step(xs[t], hist, weight, None if taps is None else taps[t])
            outs.append(_f32(out))
        cases.append(
            {
                "name": name,
                "channels": channels,
                "k": k,
                "heads": heads,
                "weight": _f32(weight),
                "history": _f32(history),
                "x": [_f32(x) for x in xs],
                "taps": [] if taps is None else [_f32(t) for t in taps],
                "out": outs,
                "history_after": _f32(hist),
            }
        )
    return cases


def clip_cases(rng: np.random.Generator) -> list[dict]:
    cases = []
    for name, heads, d, scaled, threshold, mult in (
        ("q", 4, 128, True, QK_CLIP, 1.3125),
        ("k", 2, 128, False, QK_CLIP, 1.0),
        ("r", 4, 16, True, REL_CLIP, 1.3125),
    ):
        # Rows of very different lengths, so some are clipped and some not.
        x = np.concatenate([_half(rng, (1, d), s) for s in np.geomspace(0.2, 8, heads)])
        scale = _bf16_exact(rng.uniform(0.5, 1.5, (heads, d))) if scaled else None
        out = ref.l2_clip(x, scale, threshold) * mult
        norms = np.linalg.norm(x if scale is None else x * scale, axis=1)
        if not ((norms > threshold).any() and (norms < threshold).any()):
            raise SystemExit(f"clip {name}: needs rows on both sides of the threshold")
        cases.append(
            {
                "name": name,
                "heads": heads,
                "dim": d,
                "threshold": threshold,
                "mult": mult,
                "x": _f32(x),
                "scale": None if scale is None else _f32(scale),
                "out": _f32(out),
            }
        )
    return cases


def mix_cases(rng: np.random.Generator) -> list[dict]:
    cases = []
    for name, n_states, n_queries in (("first-block", 1, 1), ("swa", 5, 1), ("global", 5, 3)):
        n = 256
        states = np.concatenate([_half(rng, (1, n), s) for s in np.geomspace(0.5, 6, n_states)])
        queries = np.float32(rng.normal(0, 2, (n_queries, n))).astype(np.float64)
        cases.append(
            {
                "name": name,
                "states": n_states,
                "queries": n_queries,
                "dim": n,
                "state": _f32(states),
                "query": _f32(queries),
                "out": _f32(ref.depth_mix(states, queries)),
            }
        )
    return cases


def combine_case(rng: np.random.Generator) -> dict:
    n = 256
    cur, msg = _half(rng, n, 1.0), _half(rng, n, 1.0)
    g, f = _half(rng, n, 1.5), _half(rng, n, 1.5)
    return {
        "dim": n,
        "cur": _f32(cur),
        "message": _f32(msg),
        "gain_pre": _f32(g),
        "forget_pre": _f32(f),
        "out": _f32(ref.loop_combine(cur, msg, g, f)),
    }


def attention_cases(rng: np.random.Generator) -> list[dict]:
    """The model's head_dim and d_rel, fewer heads, and a short extent (8) so
    some keys fall past it; window 12 on the local case."""
    heads, kv_heads, d, d_rel, extent = 6, 2, 128, 16, 8
    cases = []
    for name, window, first_pos, t_keys, pos in (
        ("local", 12, 5, 20, 24),  # the window cuts the oldest keys
        ("global", None, 0, 20, 19),  # every key, most past the extent
        ("future-keys", None, 30, 20, 41),  # rows past the query are masked
        ("first-token", 12, 0, 1, 0),
    ):
        q = _half(rng, (heads, d), 1.5)
        keys = _half(rng, (t_keys, kv_heads, d), 1.5)
        values = _half(rng, (t_keys, kv_heads, d), 1.0)
        r = _half(rng, (heads, d_rel), 1.0)
        table = np.float32(rng.normal(0, 1, (extent, d_rel))).astype(np.float64)
        sinks = _half(rng, heads, 2.0)
        gate_pre = _half(rng, (heads, d), 2.0)
        out = ref.attention_step(q, keys, values, first_pos, pos, r, table, sinks, window, extent)
        cases.append(
            {
                "name": name,
                "heads": heads,
                "kv_heads": kv_heads,
                "dim": d,
                "d_rel": d_rel,
                "extent": extent,
                "window": 0 if window is None else window,
                "first_pos": first_pos,
                "keys_count": t_keys,
                "pos": pos,
                "q": _f32(q),
                "keys": _f32(keys),
                "values": _f32(values),
                "r": _f32(r),
                "rel_table": _f32(table),
                "sinks": _f32(sinks),
                "gate_pre": _f32(gate_pre),
                "out": _f32(out),
                "gated": _f32(ref.gate(out, gate_pre)),
            }
        )
    return cases


def build() -> dict[str, dict]:
    rng = np.random.default_rng(0x1A4B_0101)
    return {
        "layer_ops.json": {
            "conv": conv_cases(rng),
            "clip": clip_cases(rng),
            "mix": mix_cases(rng),
            "combine": combine_case(rng),
        },
        # its own generator, so adding it left the earlier fixtures as they were
        "attention.json": {"cases": attention_cases(np.random.default_rng(0x1A4B_0102))},
    }


def main(argv: list[str]) -> int:
    check = argv == ["--check"]
    if argv and not check:
        print(__doc__, file=sys.stderr)
        return 2
    stale = []
    for name, doc in build().items():
        path = OUT_DIR / name
        text = render(doc)
        if check:
            if not path.is_file() or path.read_text() != text:
                stale.append(name)
            continue
        path.write_text(text)
    if stale:
        print("stale fixtures: " + ", ".join(stale), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
