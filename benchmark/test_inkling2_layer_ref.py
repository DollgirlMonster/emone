#!/usr/bin/env python3
"""Tests for `inkling2_layer_ref`, against formulations it does not share code
with: llama.cpp's own indexing for the convolution, plain loops for the mix,
and hand-worked values.

    cd benchmark && python3 -m unittest test_inkling2_layer_ref
"""

from __future__ import annotations

import unittest

import numpy as np

import inkling2_layer_fixtures as fixtures
import inkling2_layer_ref as ref


class ClipTest(unittest.TestCase):
    def test_short_rows_are_left_alone(self):
        x = np.array([[0.3, -0.4]])  # norm 0.5
        np.testing.assert_allclose(ref.l2_clip(x, None, 1.0), x)

    def test_long_rows_land_on_the_threshold(self):
        x = np.array([[3.0, 4.0], [0.0, -10.0]])
        y = ref.l2_clip(x, None, 2.0)
        np.testing.assert_allclose(y, [[1.2, 1.6], [0.0, -2.0]])

    def test_matches_llama_cpp_formula(self):
        # llama.cpp: x * min(1, t / |x|), written as t * l2_norm(x, eps = t).
        rng = np.random.default_rng(1)
        x = rng.normal(0, 3, (6, 16))
        s = rng.uniform(0.5, 2, (6, 16))
        xs = x * s
        want = xs * np.minimum(1, 5.0 / np.linalg.norm(xs, axis=1, keepdims=True))
        np.testing.assert_allclose(ref.l2_clip(x, s, 5.0), want, rtol=1e-12)

    def test_rejects_bad_threshold(self):
        for t in (0.0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                ref.l2_clip(np.ones((1, 2)), None, t)


class LogScaleTest(unittest.TestCase):
    def test_flat_before_the_floor(self):
        for pos in range(0, 128):
            self.assertEqual(ref.log_scale(pos, 128, 0.5), 1.0)

    def test_by_hand(self):
        # (pos + 1) / floor = e  ->  1 + alpha
        self.assertAlmostEqual(
            ref.log_scale(int(np.e * 1000) - 1, 1000, 0.25),
            1 + 0.25 * np.log(int(np.e * 1000) / 1000),
            places=12,
        )


class DepthMixTest(unittest.TestCase):
    def test_one_state_returns_it_normalized(self):
        s = np.array([[2.0, -2.0, 2.0, -2.0]])
        out = ref.depth_mix(s, np.array([[1.0, 2.0, 3.0, 4.0]]))
        np.testing.assert_allclose(out, s / np.sqrt(4 + 1e-6))

    def test_matches_loops(self):
        rng = np.random.default_rng(2)
        n, s, q = 32, 5, 3
        states = rng.normal(0, 2, (s, n))
        queries = rng.normal(0, 1, (q, n))
        want = np.zeros((q, n))
        for i in range(q):
            normed = [st / np.sqrt(np.mean(st**2) + 1e-6) for st in states]
            scores = [float(np.dot(queries[i], v)) / np.sqrt(n) for v in normed]
            e = [np.exp(sc - max(scores)) for sc in scores]
            for w, v in zip(e, normed, strict=True):
                want[i] += w / sum(e) * v
        np.testing.assert_allclose(ref.depth_mix(states, queries), want, rtol=1e-12)

    def test_order_of_states_does_not_matter(self):
        rng = np.random.default_rng(3)
        states = rng.normal(0, 1, (4, 16))
        queries = rng.normal(0, 1, (1, 16))
        np.testing.assert_allclose(
            ref.depth_mix(states, queries), ref.depth_mix(states[::-1], queries), rtol=1e-12
        )


def llama_conv_sequence(xs, history, weight, taps_seq):
    """The convolution over a whole sequence, indexed the way llama.cpp's
    `convolve` does it: `x = concat(past, cur)` along time, `ggml_ssm_conv`
    out[t, c] = sum_i x[t + i, c] * w[c, i], and each dynamic tap `lag` reads
    the view of `x` that starts at `K - 1 - lag`."""
    c, k = weight.shape
    t = xs.shape[0]
    x = np.concatenate([history.T, xs], axis=0)  # [K-1+T, C]
    out = np.zeros((t, c))
    for ti in range(t):
        for i in range(k):
            out[ti] += x[ti + i] * weight[:, i]
        if taps_seq is not None:
            heads = taps_seq.shape[1]
            for lag in range(k):
                window = x[k - 1 - lag + ti]
                out[ti] += window * np.repeat(taps_seq[ti, :, lag], c // heads)
    scale = np.sqrt((2 if taps_seq is not None else 1) * k + 1)
    return (xs + out) / scale, x[-(k - 1) :].T


class ShortConvTest(unittest.TestCase):
    def run_steps(self, with_taps):
        rng = np.random.default_rng(4 + with_taps)
        c, k, h, t = 16, 4, 4, 6
        weight = rng.normal(0, 0.5, (c, k))
        history = rng.normal(0, 1, (c, k - 1))
        xs = rng.normal(0, 1, (t, c))
        taps = rng.normal(0, 0.5, (t, h, k)) if with_taps else None
        want, want_hist = llama_conv_sequence(xs, history, weight, taps)
        hist = history
        for ti in range(t):
            out, hist = ref.short_conv_step(
                xs[ti], hist, weight, None if taps is None else taps[ti]
            )
            np.testing.assert_allclose(out, want[ti], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(hist, want_hist)

    def test_static_matches_llama_cpp_indexing(self):
        self.run_steps(False)

    def test_dynamic_taps_match_llama_cpp_indexing(self):
        self.run_steps(True)

    def test_by_hand(self):
        # K = 2, one channel: (cur + w0 * prev + w1 * cur) / sqrt(3)
        out, hist = ref.short_conv_step(np.array([2.0]), np.array([[1.0]]), np.array([[0.5, 0.25]]))
        self.assertAlmostEqual(out[0], (2 + 0.5 + 0.5) / np.sqrt(3))
        self.assertEqual(hist.tolist(), [[2.0]])
        # with a tap: lag 0 is the newest input, lag 1 the previous one
        out, _ = ref.short_conv_step(
            np.array([2.0]), np.array([[1.0]]), np.array([[0.0, 0.0]]), np.array([[10.0, 100.0]])
        )
        self.assertAlmostEqual(out[0], (2 + 10 * 2 + 100 * 1) / np.sqrt(5))


def llama_attention(q, keys, values, first_pos, pos, r, rel_table, sinks, window, extent):
    """The same attention the way llama.cpp's graph builds it: the bias table
    padded with one zero row and multiplied by R, the sink subtracted from
    every bias, the bias gathered per key by `set_input_relative_pos`
    (distance, or `extent` when out of range), added to the scaled scores
    with the causal and window mask, and a softmax with one more zero logit
    (`ggml_soft_max_add_sinks` with the zero sinks)."""
    heads, d = q.shape
    kv_heads = keys.shape[1]
    table = np.concatenate([rel_table, np.zeros((1, rel_table.shape[1]))])  # [extent + 1, d_rel]
    bias = table @ r.T - sinks[None, :]  # [extent + 1, H]
    key_pos = first_pos + np.arange(keys.shape[0])
    dist = pos - key_pos
    idx = np.where((dist >= 0) & (dist < extent), dist, extent)
    masked = (key_pos > pos) | ((pos - key_pos >= window) if window is not None else False)
    out = np.zeros((heads, d))
    for h in range(heads):
        g = h // (heads // kv_heads)
        logits = (
            keys[:, g] @ q[h] * (1 / np.sqrt(d)) + np.where(masked, -np.inf, 0.0) + bias[idx, h]
        )
        logits = np.append(logits, 0.0)
        p = np.exp(logits - logits.max())
        p /= p.sum()
        out[h] = p[:-1] @ values[:, g]
    return out


class AttentionTest(unittest.TestCase):
    def case(self, rng, window, first_pos, t_keys, pos):
        heads, kv_heads, d, d_rel, extent = 6, 2, 8, 4, 5
        return dict(
            q=rng.normal(0, 1, (heads, d)),
            keys=rng.normal(0, 1, (t_keys, kv_heads, d)),
            values=rng.normal(0, 1, (t_keys, kv_heads, d)),
            first_pos=first_pos,
            pos=pos,
            r=rng.normal(0, 1, (heads, d_rel)),
            rel_table=rng.normal(0, 1, (extent, d_rel)),
            sinks=rng.normal(0, 1, heads),
            window=window,
            extent=extent,
        )

    def test_matches_llama_cpp_formulation(self):
        rng = np.random.default_rng(8)
        # distances past the extent, a window, keys past the query (masked), a nonzero first position
        for window, first_pos, t_keys, pos in (
            (None, 0, 12, 11),
            (4, 3, 12, 14),
            (None, 7, 9, 12),
            (3, 0, 10, 9),
        ):
            c = self.case(rng, window, first_pos, t_keys, pos)
            np.testing.assert_allclose(
                ref.attention_step(**c), llama_attention(**c), rtol=1e-12, atol=1e-14
            )

    def test_one_key_by_hand(self):
        q = np.array([[2.0, 0.0, 0.0, 0.0]])
        k = np.array([[[1.0, 0.0, 0.0, 0.0]]])
        v = np.array([[[3.0, -1.0, 0.0, 1.0]]])
        r = np.array([[1.0, 2.0]])
        table = np.array([[0.5, 0.25]])  # distance 0: bias 0.5 + 0.5 = 1
        s = 2.0 / 2 + 1.0  # q.k / sqrt(4) + bias
        for sink in (-3.0, 0.0, 4.0):
            want = v[0, 0] * np.exp(s) / (np.exp(sink) + np.exp(s))
            got = ref.attention_step(q, k, v, 0, 0, r, table, np.array([sink]), None, 1)
            np.testing.assert_allclose(got[0], want, rtol=1e-13)

    def test_past_the_extent_has_no_bias(self):
        rng = np.random.default_rng(9)
        c = self.case(rng, None, 0, 12, 11)
        a = ref.attention_step(**c)
        c2 = dict(c, rel_table=c["rel_table"].copy())
        c2["rel_table"][:] = 0
        # only keys at distance < extent move when the table changes
        far = dict(c, keys=c["keys"][:6], values=c["values"][:6])  # distances 11..6, all >= 5
        np.testing.assert_allclose(
            ref.attention_step(**far), ref.attention_step(**dict(far, rel_table=c2["rel_table"]))
        )
        self.assertFalse(np.allclose(a, ref.attention_step(**c2)))

    def test_gate(self):
        np.testing.assert_allclose(
            ref.gate(np.array([2.0, 2.0]), np.array([0.0, np.log(3)])), [1.0, 1.5]
        )


class LoopControlTest(unittest.TestCase):
    def test_zero_controller_passes_cur_through(self):
        rng = np.random.default_rng(6)
        cur, msg = rng.normal(0, 1, 8), rng.normal(0, 1, 8)
        out = ref.loop_control(
            cur, msg, rng.normal(0, 1, (2, 16)), np.zeros((8, 2)), np.zeros((8, 2))
        )
        np.testing.assert_allclose(out, cur)

    def test_combine_is_the_end_of_control(self):
        rng = np.random.default_rng(7)
        n, r = 12, 3
        cur, msg = rng.normal(0, 1, n), rng.normal(0, 1, n)
        down, gain, forget = (
            rng.normal(0, 1, (r, 2 * n)),
            rng.normal(0, 1, (n, r)),
            rng.normal(0, 1, (n, r)),
        )
        gate = down @ np.concatenate([ref.rms_norm(cur, 1e-6), ref.rms_norm(msg, 1e-6)])
        np.testing.assert_allclose(
            ref.loop_control(cur, msg, down, gain, forget),
            ref.loop_combine(cur, msg, gain @ gate, forget @ gate),
            rtol=1e-12,
        )


class FixturesTest(unittest.TestCase):
    def test_committed_fixtures_are_current(self):
        stale = []
        for name, doc in fixtures.build().items():
            path = fixtures.OUT_DIR / name
            if not path.is_file() or path.read_text() != fixtures.render(doc):
                stale.append(name)
        self.assertEqual(stale, [], "run: cd benchmark && python3 inkling2_layer_fixtures.py")


if __name__ == "__main__":
    unittest.main()
