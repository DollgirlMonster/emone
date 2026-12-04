#!/usr/bin/env python3
"""Tests for `inkling2_model`: the real config, and the schedule against
facts worked out by hand from llama.cpp's graph.

    cd benchmark && python3 -m unittest test_inkling2_model
"""

from __future__ import annotations

import copy
import json
import unittest

import inkling2_model as model
from inkling2_fixtures import OUT_DIR

CONFIG = OUT_DIR / "config.json"


class ConfigTest(unittest.TestCase):
    def setUp(self):
        self.c = model.Config.load(CONFIG)

    def test_the_real_values(self):
        c = self.c
        self.assertEqual(
            (c.hidden, c.layers, c.heads, c.kv_heads, c.head_dim), (2304, 24, 24, 8, 128)
        )
        self.assertEqual((c.experts, c.top_k, c.expert_width, c.route_scale), (128, 8, 1152, 8.0))
        self.assertEqual((c.situ_beta, c.situ_linear_beta), (4.0, 25.0))
        self.assertAlmostEqual(c.qk_clip, 16 * 2**0.5, places=12)
        self.assertEqual((c.rel_clip, c.d_rel, c.rel_extent, c.window), (8.0, 16, 1024, 1024))
        self.assertEqual((c.log_scale_floor, c.log_scale_alpha), (8192, 0.1))
        self.assertEqual((c.loop_start, c.loop_end, c.passes, c.gate_rank), (6, 18, 3, 64))
        self.assertEqual(
            (c.vocab, c.vocab_unpadded, c.final_softcap, c.eos), (201024, 200058, 30.0, 200006)
        )
        self.assertEqual(sorted(set(range(24)) - c.local_layers), [5, 11, 17, 23])

    def test_sizes(self):
        c = self.c
        self.assertEqual((c.visits, c.slots), (48, 48))
        self.assertEqual(
            c.conv_offsets(), {"k": 0, "v": 1024, "attn": 2048, "ffn": 4352, "total": 6656}
        )

    def refuse(self, edit):
        doc = json.loads(CONFIG.read_text())
        doc = copy.deepcopy(doc)
        edit(doc)
        with self.assertRaises(ValueError):
            model.Config.from_dict(doc)

    def test_refuses_what_is_not_implemented(self):
        self.refuse(lambda d: d.update(model_type="qwen3"))
        self.refuse(lambda d: d["text_config"].update(n_shared_experts=1))
        self.refuse(lambda d: d["text_config"].update(q_bias=True))
        self.refuse(lambda d: d["text_config"]["loop_config"].update(is_varloop=True))
        self.refuse(lambda d: d["text_config"]["loop_config"].update(core_start=7))
        self.refuse(lambda d: d["text_config"].update(swa_head_dim=64))
        self.refuse(lambda d: d["text_config"].update(rel_l2_clip_threshold=0.0))
        self.refuse(lambda d: d["text_config"].update(num_key_value_heads=7))


class ScheduleTest(unittest.TestCase):
    def setUp(self):
        self.c = model.Config.load(CONFIG)
        self.s = model.schedule(self.c)
        self.v = self.s["visits"]

    def test_layers_and_slots(self):
        layers = [v["layer"] for v in self.v]
        self.assertEqual(layers, list(range(18)) + list(range(6, 18)) * 2 + list(range(18, 24)))
        # every visit has its own slot; the core repeats in slots 24..47
        slots = [v["slot"] for v in self.v]
        self.assertEqual(sorted(slots), list(range(48)))
        self.assertEqual(slots[18:30], list(range(24, 36)))
        self.assertEqual(slots[30:42], list(range(36, 48)))
        self.assertEqual(slots[42:], list(range(18, 24)))
        for v in self.v:
            self.assertEqual(model.layer_of_slot(self.c, v["slot"]), v["layer"])
        self.assertEqual(
            [v["pass"] for v in self.v], [None] * 6 + [0] * 12 + [1] * 12 + [2] * 12 + [None] * 6
        )

    def test_global_layers_mix_three_queries(self):
        for v in self.v[1:]:
            self.assertEqual(v["attn_mix"]["queries"], 1 if v["local"] else 3)
        self.assertIsNone(self.v[0]["attn_mix"])
        self.assertEqual(
            [v["visit"] for v in self.v if not v["local"]], [5, 11, 17, 23, 29, 35, 41, 47]
        )

    def test_blocks_by_hand(self):
        v = self.v
        # layer 0 starts the first block: its FFN input is attention alone
        self.assertEqual(v[0]["ffn_mix"], ["embed", "mid0"])
        self.assertEqual(v[0]["mid_sum"], ["attn"])
        self.assertEqual(v[1]["attn_mix"]["states"], ["embed", "out0"])
        self.assertEqual(v[1]["mid_sum"], ["out0", "attn"])
        # layer 6 (first core visit) starts block 2 from the prelude output
        self.assertEqual(v[6]["input"], "out5")
        self.assertEqual(v[6]["ffn_mix"], ["embed", "out5", "mid6"])
        # pass 1 restarts from the prelude, with pass 0's last block and output as its bank
        self.assertEqual(v[18]["input"], "out5")
        self.assertEqual(v[18]["attn_mix"]["states"], ["embed", "out5"])
        self.assertEqual(v[18]["messages"], {"states": ["out11", "out17"]})
        self.assertEqual(v[30]["messages"], {"states": ["out23", "out29"]})
        self.assertTrue(all(x["messages"] == v[18]["messages"] for x in v[18:30]))
        self.assertTrue(all(x["messages"] is None for x in v[:18] + v[42:]))
        # after the loop, layer 18 starts a block from the last pass's output
        self.assertEqual(v[42]["input"], "out41")
        self.assertEqual(v[42]["ffn_mix"], ["embed", "out5", "out35", "out41", "mid42"])
        self.assertEqual(self.s["output_mix"], ["embed", "out5", "out35", "out41", "out47"])

    def test_mixes_stay_small(self):
        most = max(
            len(m)
            for v in self.v
            for m in ([v["ffn_mix"]] + ([v["attn_mix"]["states"]] if v["attn_mix"] else []))
        )
        self.assertEqual(most, 5)


class FixtureTest(unittest.TestCase):
    def test_committed_schedule_is_current(self):
        import inkling2_model_fixtures as fixtures

        stale = [
            name
            for name, doc in fixtures.build().items()
            if not (fixtures.OUT_DIR / name).is_file()
            or (fixtures.OUT_DIR / name).read_text() != fixtures.render(doc)
        ]
        self.assertEqual(stale, [], "run: cd benchmark && python3 inkling2_model_fixtures.py")


if __name__ == "__main__":
    unittest.main()
