"""Tests for `inkling2_forward`: the numpy forward over a converted snapshot.

    cd benchmark && python3 -m unittest test_inkling2_forward

The snapshot is converted from the synthetic checkpoint of
`test_prepare_inkling2` (the real config shrunk, the real quant config, random
weights). The first layer visit is recomputed here from the checkpoint's own
tensors, under their checkpoint names and with the converter's transforms
done by hand, so the snapshot's names, the converter's transforms and the
forward's wiring of that visit are all held to something they did not make.
The rest of the wiring is the schedule, which the forward executes as written
and `test_inkling2_model` tests. Whether the result matches the real model is
a run on the real snapshot against llama.cpp, not something a test here can
show.
"""

from __future__ import annotations

import copy
import json
import pathlib
import tempfile
import unittest

import numpy as np

import inkling2_forward as fw
import inkling2_layer_ref as lr
import inkling2_ref as ref
from test_prepare_inkling2 import Checkpoint, prep, quiet, small_config

TOKENS = [5, 17, 3, 30]


def widen(dtype: str, a: np.ndarray) -> np.ndarray:
    return (
        fw.bf16_to_f32(a).astype(np.float64) if dtype == "BF16" else np.asarray(a, dtype=np.float64)
    )


class ForwardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(cls.tmp.name)
        doc = small_config()
        doc["text_config"]["log_scaling_n_floor"] = 1  # tau is not 1 from position 1
        cls.ckpt = Checkpoint(root, doc=doc)
        cls.snap = root / "out"
        quiet(prep.convert, cls.ckpt.dir, cls.snap)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def src(self, name: str) -> np.ndarray:
        dtype, a = self.ckpt.arrays["model.llm." + name]
        return widen(dtype, a)

    def model(self) -> fw.Model:
        return fw.Model(fw.Snapshot(self.snap))

    def test_logits_are_finite_and_repeatable(self):
        a, b = self.model(), self.model()
        for t in TOKENS:
            la, lb = a.step(t), b.step(t)
            self.assertEqual(la.shape, (37,))
            self.assertTrue(np.isfinite(la).all())
            np.testing.assert_array_equal(la, lb)
            self.assertLessEqual(np.abs(la).max(), a.c.final_softcap)

    def test_every_slot_is_visited_once_per_token(self):
        m = self.model()
        m.trace = []
        for t in TOKENS[:3]:
            m.step(t)
        c = m.c
        visits = m.trace[: c.visits]
        self.assertEqual(sorted(v["slot"] for v in visits), list(range(c.slots)))
        self.assertEqual(len(m.trace), 3 * c.visits)
        self.assertTrue(all(len(s.keys) == 3 for s in m.slots))
        self.assertTrue(all(len(set(v["experts"])) == c.top_k for v in m.trace))

    def test_refuses_a_snapshot_that_disagrees_with_its_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            bad = pathlib.Path(d)
            for p in self.snap.iterdir():
                (bad / p.name).write_bytes(p.read_bytes())
            doc = json.loads((bad / "inkling2.json").read_text())
            doc["tensors"]["layers.3.attn.wq"]["shape"] = [1, 1]
            (bad / "inkling2.json").write_text(json.dumps(doc))
            with self.assertRaisesRegex(fw.SnapshotError, "layers.3.attn.wq"):
                fw.Snapshot(bad)

    def test_unknown_token_is_refused(self):
        with self.assertRaises(ValueError):
            self.model().step(37)

    # ------------------------------------------------------------------ by hand, from the checkpoint

    def w(self, name: str) -> np.ndarray:
        return self.src(name)

    def experts(self, layer: int) -> list:
        out = []
        for e in range(self.c.experts):
            mats = []
            for w in ("w13_weight", "w2_weight"):
                n = f"model.llm.layers.{layer}.mlp.experts.{w}"
                if n + "_amax" in self.ckpt.arrays:
                    outer = ref.nvfp4_outer_scale(
                        float(self.ckpt.src(n + "_amax")[e]),
                        float(self.ckpt.src(n + "_outer_scale_denominator")[0]),
                    )
                    mats.append(
                        ref.dequant_nvfp4(
                            self.ckpt.src(n)[e], self.ckpt.src(n + "_scale")[e], outer
                        )
                    )
                else:
                    mats.append(
                        ref.dequant_mxfp8(self.ckpt.src(n)[e], self.ckpt.src(n + "_scale")[e])
                    )
            gate, up = ref.split_w13(mats[0])
            out.append((gate, up, mats[1]))
        return out

    def conv(self, name: str) -> np.ndarray:
        """A conv weight as [C, K], tap 0 the oldest, from either stored form."""
        if name.endswith("static_w"):
            return self.w(name)[::-1].T
        return self.w(name).reshape(-1, self.c.conv_kernel)

    def control(self, layer: int, which: str, cur, msg):
        L = f"layers.{layer}.controllers.{which}."
        return lr.loop_control(
            cur,
            msg,
            self.w(L + "down_weight"),
            self.w(L + "gain_weight"),
            self.w(L + "forget_weight"),
        )

    def hand_visit(
        self, v: dict, named: dict, slot: fw.Slot, pos: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """One visit from the checkpoint's tensors under their own names: (mid, out)."""
        c, il = self.c, v["layer"]
        L = f"layers.{il}."
        local = il in c.local_layers
        cur = named[v["input"]]
        ins = [cur] * 3
        if il > 0:
            q = self.w(f"attn_res.attn_queries.{il - 1}").reshape(-1, c.hidden)
            mixed = lr.depth_mix(np.stack([named[n] for n in v["attn_mix"]["states"]]), q)
            ins = [mixed[0]] * 3 if local else list(mixed)
        msgs = None
        if v["messages"] is not None:
            i = il - c.loop_start
            qs, kvs = (
                self.w("middle_cycle_cross_pass_queries"),
                self.w("middle_cycle_cross_pass_kv_queries"),
            )
            query = np.stack([qs[2 * i], kvs[2 * i], kvs[2 * i + 1], qs[2 * i + 1]])
            msgs = lr.depth_mix(np.stack([named[n] for n in v["messages"]["states"]]), query)
            ins = [self.control(il, w, ins[j], msgs[j]) for j, w in enumerate(("attn", "k", "v"))]
        if local:
            ins = [lr.rms_norm(x, c.rms_eps, self.w(L + "attn_norm.weight")) for x in ins]
        else:
            ins = [
                lr.rms_norm(x, c.rms_eps, self.w(L + n))
                for x, n in zip(
                    ins,
                    ("q_input_norm.weight", "k_input_norm.weight", "v_input_norm.weight"),
                    strict=True,
                )
            ]
        qi, ki, vi = ins
        A = L + "attn."
        kw = A + ("k_sconv.weight" if local else "k_sconv.static_w")
        vw = A + ("v_sconv.weight" if local else "v_sconv.static_w")
        kt = None if local else (self.w(A + "k_sconv.weight_proj") @ ki).reshape(c.kv_heads, -1)
        vt = None if local else (self.w(A + "v_sconv.weight_proj") @ vi).reshape(c.kv_heads, -1)
        k, _ = lr.short_conv_step(
            self.w(A + "wk_dv.weight") @ ki, slot.conv["k"], self.conv(kw), kt
        )
        val, _ = lr.short_conv_step(
            self.w(A + "wv_dv.weight") @ vi, slot.conv["v"], self.conv(vw), vt
        )
        q = lr.l2_clip(
            (self.w(A + "wq_du.weight") @ qi).reshape(c.heads, -1),
            self.w(A + "q_l2_clip.scale").reshape(c.heads, -1),
            c.qk_clip,
        )
        r = lr.l2_clip(
            (self.w(A + "wr_du.weight") @ qi).reshape(c.heads, -1),
            self.w(A + "rel_l2_clip.scale").reshape(c.heads, -1),
            c.rel_clip,
        )
        if not local:
            tau = 1 + c.log_scale_alpha * np.log(max(1.0, (pos + 1) / c.log_scale_floor))
            q, r = q * tau, r * tau
        keys = np.stack(slot.keys + [lr.l2_clip(k.reshape(c.kv_heads, -1), None, c.qk_clip)])
        vals = np.stack(slot.values + [lr.rms_norm(val.reshape(c.kv_heads, -1), c.rms_eps)])
        extent = c.window if local else c.rel_extent
        att = lr.attention_step(
            q,
            keys,
            vals,
            0,
            pos,
            r,
            self.w(A + "rel_logits_proj.proj").T,
            self.w(A + "attn_sink_proj.weight") @ qi,
            c.window if local else None,
            extent,
        )
        att = lr.gate(att.reshape(-1), self.w(A + "gate_attn.weight") @ qi)
        att, _ = lr.short_conv_step(
            self.w(A + "wo_ud.weight") @ att, slot.conv["attn"], self.conv(L + "attn_sconv.weight")
        )
        mid = att if v["block_start"] else cur + att
        f = lr.depth_mix(
            np.stack([named[n] for n in v["ffn_mix"][:-1]] + [mid]),
            self.w(f"attn_res.mlp_queries.{il}").reshape(1, -1),
        )[0]
        if msgs is not None:
            f = self.control(il, "mlp", f, msgs[3])
        f = lr.rms_norm(f, c.rms_eps, self.w(L + "mlp_norm.weight"))
        y = ref.moe(
            f,
            self.w(L + "mlp.gate.weight"),
            self.w(L + "mlp.gate.bias"),
            self.experts(il),
            c.top_k,
            c.route_scale,
            c.situ_beta,
            c.situ_linear_beta,
        )["y"]
        y, _ = lr.short_conv_step(y, slot.conv["ffn"], self.conv(L + "mlp_sconv.weight"))
        return mid, mid + y

    def close(self, got: np.ndarray, want: np.ndarray, what: str) -> None:
        np.testing.assert_allclose(
            got, want, rtol=2e-4, atol=2e-4 * np.abs(want).max(), err_msg=what
        )

    def test_visits_match_the_checkpoint(self):
        """Each kind of visit at position 1: local and global, block start or not, the first
        pass and the looped ones, the last layer; then the output."""
        m = self.model()
        self.c = m.c
        m.step(TOKENS[0])
        before = copy.deepcopy(m.slots)
        logits = m.step(TOKENS[1])
        named = m.states
        plan = {v["visit"]: v for v in m.plan["visits"]}
        kinds = set()
        for n in (0, 1, 5, 6, 11, 18, 19, 23, 30, 35, 47):
            v = plan[n]
            kinds.add((v["local"], v["block_start"], v["messages"] is not None))
            mid, out = self.hand_visit(v, named, before[v["slot"]], 1)
            self.close(named[f"mid{n}"], mid, f"mid{n}")
            self.close(named[f"out{n}"], out, f"out{n}")
        # every kind there is: blocks start on a local layer, so a global one never starts one
        self.assertEqual(len(kinds), 6)
        c = self.c
        x = lr.depth_mix(
            np.stack([named[n] for n in m.plan["output_mix"]]),
            self.w("attn_res.output_query").reshape(1, -1),
        )[0]
        want = self.w("unembed.weight") @ lr.rms_norm(x, c.rms_eps, self.w("norm.weight"))
        want = c.final_softcap * np.tanh(want / c.final_softcap)
        self.close(logits, want[: c.vocab_unpadded], "logits")

    def test_past_the_window_and_the_extent(self):
        """Position 10: the local layers' window (8) drops the oldest keys, and on the
        global layers the oldest keys are past the relative extent (8)."""
        m = self.model()
        self.c = m.c
        tokens = [(7 * i + 3) % 37 for i in range(11)]
        for t in tokens[:-1]:
            m.step(t)
        before = copy.deepcopy(m.slots)
        m.step(tokens[-1])
        plan = {v["visit"]: v for v in m.plan["visits"]}
        for n in (1, 5, 19, 23):
            mid, out = self.hand_visit(plan[n], m.states, before[plan[n]["slot"]], 10)
            self.close(m.states[f"mid{n}"], mid, f"mid{n}")
            self.close(m.states[f"out{n}"], out, f"out{n}")

    def test_main_prints_the_greedy_tokens(self):
        import contextlib
        import io

        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.assertEqual(
                fw.main(["--snapshot", str(self.snap), "--tokens", "5,17", "--generate", "2"]), 0
            )
        lines = printed.getvalue().splitlines()
        self.assertEqual(lines[0], "prompt ids: 5,17")
        self.assertTrue(lines[-1].startswith("generated ids: "))
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(fw.main(["--snapshot", str(self.snap / "nope"), "--tokens", "5"]), 1)


class SnapshotFixtureTest(unittest.TestCase):
    def test_the_swift_fixtures_are_current(self):
        import inkling2_snapshot_fixtures as fixtures

        self.assertEqual(
            fixtures.main(["--check"]),
            0,
            "run: cd benchmark && python3 inkling2_snapshot_fixtures.py",
        )


if __name__ == "__main__":
    unittest.main()
