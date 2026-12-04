#!/usr/bin/env python3
"""Tests for the Inkling 2 numpy reference and its fixtures.

    cd benchmark && python3 -m unittest test_inkling2_ref -v

The reference is what the Swift reference and the Metal kernels are checked
against, so the reference itself is checked here against things it did not
compute: the published code points, llama.cpp's own NVFP4 block decode (a
different byte layout and scale convention reaching the same values), and a
dense formulation of the MoE. Needs numpy only; loads no model.
"""

from __future__ import annotations

import unittest

import numpy as np

import inkling2_fixtures as fixtures
import inkling2_ref as ref


class TablesTest(unittest.TestCase):
    def test_e2m1_code_points(self):
        self.assertEqual(ref.E2M1_VALUES[:8].tolist(), [0, 0.5, 1, 1.5, 2, 3, 4, 6])
        np.testing.assert_array_equal(ref.E2M1_VALUES[8:], -ref.E2M1_VALUES[:8])
        self.assertTrue(np.signbit(ref.E2M1_VALUES[8]))

    def test_e4m3fn_code_points(self):
        t = ref.E4M3FN_VALUES
        self.assertEqual(t[0x00], 0.0)
        self.assertEqual(t[0x01], 2.0**-9)  # smallest subnormal
        self.assertEqual(t[0x07], 7 * 2.0**-9)  # largest subnormal
        self.assertEqual(t[0x08], 2.0**-6)  # smallest normal
        self.assertEqual(t[0x38], 1.0)
        self.assertEqual(t[0x7E], 448.0)  # largest finite
        self.assertEqual(t[0xFE], -448.0)
        self.assertTrue(np.isnan(t[0x7F]) and np.isnan(t[0xFF]))
        self.assertEqual(int(np.isnan(t).sum()), 2)
        finite = t[~np.isnan(t)]
        self.assertTrue(np.all(np.diff(t[:0x7F]) > 0), "positive codes increase")
        self.assertEqual(finite.size, 254)

    def test_ue8m0_code_points(self):
        t = ref.UE8M0_VALUES
        self.assertEqual(t[127], 1.0)
        self.assertEqual(t[0], 2.0**-127)
        self.assertEqual(t[254], 2.0**127)
        self.assertTrue(np.isnan(t[255]))


class PackingTest(unittest.TestCase):
    def test_low_nibble_is_the_even_column(self):
        codes = ref.unpack_e2m1(np.array([[0x21, 0xF0]], dtype=np.uint8))
        self.assertEqual(codes.tolist(), [[1, 2, 0, 15]])

    def test_pack_round_trips(self):
        codes = np.random.default_rng(1).integers(0, 16, (5, 64)).astype(np.uint8)
        np.testing.assert_array_equal(ref.unpack_e2m1(ref.pack_e2m1(codes)), codes)

    def test_split_w13_matches_the_converter(self):
        # llama.cpp: np.concatenate([rows(packed[half::2]) for half in (0, 1)]),
        # and the first half of the fused gate_up is the gate.
        w13 = np.arange(12 * 3).reshape(12, 3)
        gate, up = ref.split_w13(w13)
        np.testing.assert_array_equal(
            np.concatenate([gate, up]), np.concatenate([w13[0::2], w13[1::2]])
        )
        self.assertEqual(gate[1].tolist(), w13[2].tolist())
        self.assertEqual(up[1].tolist(), w13[3].tolist())


def _llama_cpp_nvfp4(packed: np.ndarray, scales: np.ndarray, outer: float) -> np.ndarray:
    """llama.cpp's path: `_repack_nvfp4_rows` then `dequantize_row_nvfp4`.

    Transcribed, not imported: blocks of 64 holding 4 UE4M3 scales and 32
    bytes, where byte j of a 16-sub-block holds element j in its low nibble and
    element j+8 in its high nibble; values from the doubled table
    `kvalues_fp4` times `ue4m3 * 0.5`. A nibble-order or scale-convention slip
    in `ref` disagrees with this.
    """
    kvalues = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float64)
    rows = packed.shape[0]
    n_blocks = scales.shape[1]
    nibbles = np.stack([packed & 0x0F, packed >> 4], axis=-1).reshape(rows, n_blocks, 16)
    qs = (nibbles[:, :, :8] | (nibbles[:, :, 8:] << 4)).astype(np.uint8)
    out = np.empty((rows, n_blocks * 16))
    for r in range(rows):
        for s in range(n_blocks):
            d = 0.0 if scales[r, s] in (0, 0x7F) else ref.E4M3FN_VALUES[scales[r, s]] * 0.5
            for j in range(8):
                out[r, s * 16 + j] = kvalues[qs[r, s, j] & 0x0F] * d
                out[r, s * 16 + j + 8] = kvalues[qs[r, s, j] >> 4] * d
    return out * outer


class DequantTest(unittest.TestCase):
    def test_nvfp4_matches_llama_cpp_block_decode(self):
        rng = np.random.default_rng(2)
        packed = rng.integers(0, 256, (6, 64)).astype(np.uint8)
        scales = rng.integers(0, 0x7F, (6, 8)).astype(np.uint8)
        outer = 0.0137
        np.testing.assert_array_equal(
            ref.dequant_nvfp4(packed, scales, outer), _llama_cpp_nvfp4(packed, scales, outer)
        )

    def test_nvfp4_rejects_bad_scales(self):
        packed = np.zeros((1, 8), dtype=np.uint8)
        for bad in (0x80, 0xB8, 0x7F):
            with self.subTest(scale=hex(bad)), self.assertRaises(ValueError):
                ref.dequant_nvfp4(packed, np.array([[bad]], dtype=np.uint8), 1.0)
        with self.assertRaises(ValueError):
            ref.dequant_nvfp4(packed, np.zeros((1, 2), dtype=np.uint8), 1.0)

    def test_nvfp4_outer_scale_rules(self):
        self.assertEqual(ref.nvfp4_outer_scale(2688.0, 2688.0), 1.0)
        for amax, d in ((-1.0, 1.0), (np.nan, 1.0), (1.0, 0.0), (1.0, np.inf)):
            with self.subTest(amax=amax, d=d), self.assertRaises(ValueError):
                ref.nvfp4_outer_scale(amax, d)

    def test_mxfp8_by_hand(self):
        codes = np.zeros((1, 32), dtype=np.uint8)
        codes[0, 0] = 0x38  # 1.0
        codes[0, 1] = 0xC0  # -2.0
        codes[0, 2] = 0x01  # 2^-9
        w = ref.dequant_mxfp8(codes, np.array([[130]], dtype=np.uint8))  # * 2^3
        self.assertEqual(w[0, :3].tolist(), [8.0, -16.0, 2.0**-6])
        self.assertTrue(np.all(w[0, 3:] == 0))

    def test_mxfp8_rejects_nan(self):
        codes = np.zeros((1, 32), dtype=np.uint8)
        with self.assertRaises(ValueError):
            ref.dequant_mxfp8(codes, np.array([[255]], dtype=np.uint8))
        codes[0, 5] = 0x7F
        with self.assertRaises(ValueError):
            ref.dequant_mxfp8(codes, np.array([[127]], dtype=np.uint8))


class QuantizerTest(unittest.TestCase):
    """The quantizers only make fixtures; these keep the fixtures realistic."""

    def test_nvfp4_error_is_bounded_per_block(self):
        rng = np.random.default_rng(3)
        w = rng.normal(0, 0.05, (16, 256))
        packed, scales, amax = ref.quantize_nvfp4(w)
        outer = ref.nvfp4_outer_scale(amax, ref.NVFP4_DEFAULT_DENOMINATOR)
        dq = ref.dequant_nvfp4(packed, scales, outer)
        block_scale = np.repeat(ref.E4M3FN_VALUES[scales] * outer, 16, axis=1)
        # Largest E2M1 gap is 2, so rounding is within one block step, and the
        # E4M3 scale rounding can clip the block max by at most 1/16 of it.
        self.assertTrue(np.all(np.abs(w - dq) <= block_scale * 1.0 + np.abs(w) / 16 + 1e-12))
        self.assertLess(np.linalg.norm(w - dq) / np.linalg.norm(w), 0.15)

    def test_mxfp8_relative_error(self):
        rng = np.random.default_rng(4)
        w = rng.normal(0, 0.05, (16, 256))
        dq = ref.dequant_mxfp8(*ref.quantize_mxfp8(w))
        self.assertLess(np.linalg.norm(w - dq) / np.linalg.norm(w), 0.05)


class SituTest(unittest.TestCase):
    def test_by_hand(self):
        self.assertEqual(ref.situ(np.array([0.0]), np.array([5.0]), 4.0, 8.0)[0], 0.0)
        g, u = 1.25, -3.5
        want = 4.0 * np.tanh(g / 4.0) / (1 + np.exp(-g)) * 8.0 * np.tanh(u / 8.0)
        self.assertAlmostEqual(ref.situ(np.array([g]), np.array([u]), 4.0, 8.0)[0], want, places=15)

    def test_saturates(self):
        out = ref.situ(np.array([200.0]), np.array([1e6]), 4.0, 8.0)[0]
        self.assertAlmostEqual(out, 32.0, places=9)

    def test_linear_beta_zero_leaves_up_alone(self):
        g, u = np.array([0.7]), np.array([123.0])
        self.assertAlmostEqual(
            ref.situ(g, u, 4.0, 0.0)[0],
            4.0 * np.tanh(0.7 / 4.0) / (1 + np.exp(-0.7)) * 123.0,
            places=12,
        )


class RouteTest(unittest.TestCase):
    def test_weights_sum_to_route_scale(self):
        logits = np.random.default_rng(5).normal(0, 1, 16)
        _, w = ref.route(logits, None, 4, 8.0)
        self.assertAlmostEqual(w.sum(), 8.0, places=12)

    def test_bias_selects_but_does_not_weigh(self):
        logits = np.array([2.0, 1.0, 0.0, -1.0])
        bias = np.array([0.0, 0.0, 0.0, 5.0])
        ids, w = ref.route(logits, bias, 2, 1.0)
        self.assertEqual(ids.tolist(), [3, 0])
        p = 1 / (1 + np.exp(-logits))
        np.testing.assert_allclose(w, p[[3, 0]] / (p[3] + p[0]))

    def test_ties_go_to_the_lower_id(self):
        ids, _ = ref.route(np.zeros(6), None, 3, 1.0)
        self.assertEqual(ids.tolist(), [0, 1, 2])


class MoETest(unittest.TestCase):
    def test_matches_a_dense_formulation(self):
        rng = np.random.default_rng(6)
        hidden, n_ff, n_experts, k = 16, 8, 6, 3
        experts = [
            (
                rng.normal(0, 0.3, (n_ff, hidden)),
                rng.normal(0, 0.3, (n_ff, hidden)),
                rng.normal(0, 0.3, (hidden, n_ff)),
            )
            for _ in range(n_experts)
        ]
        router = rng.normal(0, 0.5, (n_experts, hidden))
        bias = rng.normal(0, 0.1, n_experts)
        x = rng.normal(0, 1, hidden)
        r = ref.moe(x, router, bias, experts, k, 8.0, 4.0, 8.0)

        p = 1 / (1 + np.exp(-(router @ x)))
        mask = np.zeros(n_experts)
        mask[np.argsort(-(p + bias), kind="stable")[:k]] = 1
        gates = p * mask / (p * mask).sum() * 8.0
        dense = sum(
            gates[e] * (experts[e][2] @ ref.situ(experts[e][0] @ x, experts[e][1] @ x, 4.0, 8.0))
            for e in range(n_experts)
        )
        np.testing.assert_allclose(r["y"], dense, rtol=1e-12, atol=1e-12)


class FixturesTest(unittest.TestCase):
    def test_committed_fixtures_are_current(self):
        stale = [
            name
            for name, doc in fixtures.build().items()
            if not (fixtures.OUT_DIR / name).is_file()
            or (fixtures.OUT_DIR / name).read_text() != fixtures.render(doc)
        ]
        self.assertEqual(stale, [], "run: cd benchmark && python3 inkling2_fixtures.py")


class KernelDecodeTest(unittest.TestCase):
    """The bit tricks `Metal/Inkling2/inkling2.metal` decodes with, checked
    over every code against the reference tables."""

    @staticmethod
    def half_bits(bits: int) -> float:
        return float(np.array([bits], dtype=np.uint16).view(np.float16)[0])

    def test_e2m1_as_half_bits(self):
        for n in range(16):
            got = self.half_bits(((n & 8) << 12) | ((n & 7) << 9)) * 2.0**14
            want = ref.E2M1_VALUES[n]
            self.assertEqual(got, want, f"E2M1 {n}")
            self.assertEqual(np.signbit(got), np.signbit(want), f"E2M1 sign {n}")

    def test_e4m3_as_half_bits(self):
        for c in range(256):
            want = ref.E4M3FN_VALUES[c]
            if np.isnan(want):
                continue  # rejected by the converter, never decoded
            got = self.half_bits(((c & 0x80) << 8) | ((c & 0x7F) << 7)) * 2.0**8
            self.assertEqual(got, want, f"E4M3 0x{c:02x}")

    def test_ue8m0_as_float_bits(self):
        for s in range(247):
            got = float(np.array([(s + 8) << 23], dtype=np.uint32).view(np.float32)[0])
            self.assertEqual(got * 2.0**-8, ref.UE8M0_VALUES[s], f"UE8M0 {s}")

    def test_little_endian_word_order(self):
        # Nibble i of a little-endian uint is element i (NVFP4); byte i is
        # element i (MXFP8).
        packed = ref.pack_e2m1(np.arange(8, dtype=np.uint8))
        word = int(np.frombuffer(packed.tobytes(), dtype="<u4")[0])
        self.assertEqual([(word >> (4 * i)) & 0xF for i in range(8)], list(range(8)))


if __name__ == "__main__":
    unittest.main()
