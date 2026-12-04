"""Tests for `inkling2_tensors`: the tensor plan against the checkpoint's own
`config.json` and `hf_quant_config.json`, and the header check.

    cd benchmark && python3 -m unittest test_inkling2_tensors
"""

from __future__ import annotations

import contextlib
import copy
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path

import inkling2_tensors as tensors
from inkling2_model import Config

FIX = tensors.FIXTURES


def load():
    config = Config.load(FIX / "config.json")
    with open(FIX / "hf_quant_config.json", encoding="utf-8") as f:
        quant = json.load(f)
    return config, quant


def header_for(plan) -> dict[str, dict]:
    """A header that matches the plan exactly, its first shape for each."""
    h = {}
    for t in plan:
        h[t.name] = {"dtype": tensors.DTYPES[t.stored], "shape": list(t.shape)}
        for name, (dtype, shape) in t.companions.items():
            h[name] = {"dtype": dtype, "shape": list(shape)}
    return h


class PlanTest(unittest.TestCase):
    def setUp(self):
        self.config, self.quant = load()
        self.plan = tensors.plan(self.config, self.quant)
        self.by_name = {t.name: t for t in self.plan}

    def test_covers_the_quant_config_exactly(self):
        listed = {
            n
            for g in self.quant["model"]["parameter_groups"]
            for n in g["tensors"]
            if n.startswith("model.llm.")
        }
        self.assertEqual(set(self.by_name), listed)
        self.assertEqual(len(self.plan), len(listed))

    def test_formats_by_layer(self):
        experts = [t for t in self.plan if t.name.endswith(("w13_weight", "w2_weight"))]
        self.assertEqual({t.layer for t in experts if t.stored == "nvfp4"}, set(range(20)))
        self.assertEqual({t.layer for t in experts if t.stored == "mxfp8"}, {20, 21, 22, 23})
        self.assertEqual({t.stored for t in self.plan if t not in experts}, {"f32", "bf16"})
        f32 = {t.name for t in self.plan if t.stored == "f32"}
        self.assertIn("model.llm.layers.7.mlp.gate.bias", f32)
        self.assertIn("model.llm.middle_cycle_cross_pass_kv_queries", f32)
        self.assertEqual(self.by_name["model.llm.layers.7.mlp.gate.weight"].stored, "bf16")

    def test_expert_shapes_by_hand(self):
        # hidden 2304, expert width 1152, 128 experts; NVFP4 packs two values a byte
        w13 = self.by_name["model.llm.layers.0.mlp.experts.w13_weight"]
        self.assertEqual(w13.shape, (128, 2304, 1152))
        self.assertEqual(
            w13.companions["model.llm.layers.0.mlp.experts.w13_weight_scale"],
            ("F8_E4M3", (128, 2304, 144)),
        )
        self.assertEqual(
            w13.companions["model.llm.layers.0.mlp.experts.w13_weight_amax"], ("F32", (128,))
        )
        w2 = self.by_name["model.llm.layers.19.mlp.experts.w2_weight"]
        self.assertEqual(w2.shape, (128, 2304, 576))
        mx = self.by_name["model.llm.layers.23.mlp.experts.w2_weight"]
        self.assertEqual(mx.shape, (128, 2304, 1152))
        self.assertEqual(
            mx.companions,
            {"model.llm.layers.23.mlp.experts.w2_weight_scale": ("U8", (128, 2304, 36))},
        )

    def test_layer_specific_tensors(self):
        # attn_queries.4 feeds layer 5, a full-attention layer: three queries
        q = self.by_name["model.llm.attn_res.attn_queries.4"]
        self.assertEqual((q.layer, q.shape), (5, (3, 2304)))
        self.assertEqual(self.by_name["model.llm.attn_res.attn_queries.0"].layer, 1)
        self.assertNotIn("model.llm.attn_res.attn_queries.23", self.by_name)
        ctl = {t.layer for t in self.plan if ".controllers." in t.name}
        self.assertEqual(ctl, set(range(6, 18)))
        self.assertEqual(
            self.by_name["model.llm.layers.6.controllers.k.down_weight"].shape, (64, 4608)
        )
        self.assertEqual(
            self.by_name["model.llm.layers.11.attn.k_sconv.weight_proj"].shape, (32, 2304)
        )
        self.assertEqual(self.by_name["model.llm.layers.11.attn.k_sconv.static_w"].shape, (4, 1024))
        self.assertIn("model.llm.layers.10.attn.k_sconv.weight", self.by_name)
        self.assertNotIn("model.llm.layers.11.attn.k_sconv.weight", self.by_name)
        self.assertNotIn("model.llm.layers.11.attn_norm.weight", self.by_name)
        self.assertEqual(self.by_name["model.llm.layers.0.attn.wr_du.weight"].shape, (384, 2304))
        self.assertEqual(
            self.by_name["model.llm.middle_cycle_cross_pass_queries"].shape, (24, 2304)
        )

    def _refuses(self, mutate, message):
        quant = copy.deepcopy(self.quant)
        mutate(quant["model"]["parameter_groups"])
        with self.assertRaisesRegex(ValueError, message):
            tensors.plan(self.config, quant)

    def test_refuses_a_tensor_in_two_groups(self):
        self._refuses(lambda g: g[0]["tensors"].append("model.llm.norm.weight"), "two quant groups")

    def test_refuses_a_missing_or_extra_tensor(self):
        self._refuses(
            lambda g: g[1]["tensors"].remove("model.llm.layers.3.mlp_norm.weight"), "differs"
        )
        self._refuses(
            lambda g: g[1]["tensors"].append("model.llm.layers.3.mystery.weight"), "differs"
        )

    def test_refuses_a_packed_non_expert(self):
        def move(g):
            g[1]["tensors"].remove("model.llm.layers.3.attn.wq_du.weight")
            g[2]["tensors"].append("model.llm.layers.3.attn.wq_du.weight")

        self._refuses(move, "only routed experts")

    def test_refuses_an_unknown_format(self):
        def fp4(g):
            g[2]["compute_dtype"] = "fp4"

        self._refuses(fp4, "unknown quant group")

        def scales(g):
            g[2]["weight_scale_format"] = "plain"

        self._refuses(scales, "amax_denominator")


class CheckTest(unittest.TestCase):
    def setUp(self):
        config, quant = load()
        self.plan = tensors.plan(config, quant)

    def test_a_matching_header_passes(self):
        h = header_for(self.plan)
        # a shape llama.cpp also accepts, and tensors outside the text model
        h["model.llm.layers.0.attn_sconv.weight"]["shape"] = [2304, 4]
        h["model.visual.proj_in.weight"] = {"dtype": "BF16", "shape": [1, 1]}
        self.assertEqual(tensors.check(self.plan, h), [])

    def test_differences_are_reported(self):
        h = header_for(self.plan)
        h["model.llm.layers.2.attn.wq_du.weight"]["dtype"] = "F16"
        h["model.llm.layers.2.attn.wk_dv.weight"]["shape"] = [2304, 1024]
        del h["model.llm.layers.2.mlp.experts.w2_weight_amax"]
        h["model.llm.layers.2.mystery"] = {"dtype": "BF16", "shape": [1]}
        problems = tensors.check(self.plan, h)
        self.assertEqual(len(problems), 4, problems)
        self.assertTrue(any("wq_du.weight: dtype F16" in p for p in problems))
        self.assertTrue(any("wk_dv.weight: shape (2304, 1024)" in p for p in problems))
        self.assertIn("missing model.llm.layers.2.mlp.experts.w2_weight_amax", problems)
        self.assertIn("unexpected model.llm.layers.2.mystery", problems)

    def test_reads_only_the_header(self):
        header = {
            "__metadata__": {"format": "pt"},
            "a": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]},
        }
        raw = json.dumps(header).encode()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x.safetensors"
            path.write_bytes(struct.pack("<Q", len(raw)) + raw + bytes(12))
            self.assertEqual(tensors.read_header(path), {"a": header["a"]})

    def test_main_check_exit_codes(self):
        h = header_for(self.plan)
        raw = json.dumps(h).encode()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "m.safetensors"
            path.write_bytes(struct.pack("<Q", len(raw)) + raw)
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                self.assertEqual(tensors.main(["--check", str(path)]), 0)
            self.assertIn("0 differences", printed.getvalue())
            # a planted mismatch: the check prints it and fails
            del h["model.llm.norm.weight"]
            raw = json.dumps(h).encode()
            path.write_bytes(struct.pack("<Q", len(raw)) + raw)
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                self.assertEqual(tensors.main(["--check", str(path)]), 1)
            self.assertIn("missing model.llm.norm.weight", printed.getvalue())


if __name__ == "__main__":
    unittest.main()
