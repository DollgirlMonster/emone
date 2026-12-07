"""Tests for dflash_policy: the step-aside port matches the Swift rule, and
the replay and the hindsight bound agree with hand-worked cases."""

import json
import os
import random
import tempfile
import unittest

import dflash_policy as dp


def costs(draft=10.0, per_row=5.0, base=15.0):
    return dp.Costs(draft=draft, verify={r: base + per_row * (r - 1) for r in range(2, 17)})


def prompt(accs, qs=None, confs=None, decode_ms=15.0, first=100):
    p = dp.Prompt(0, decode_ms, first, first + len(accs) - 1)
    for i, k in enumerate(accs):
        p.acc[first + i] = k
        p.q[first + i] = qs[i] if qs else [0.9] * 15
        if confs:
            p.conf[first + i] = confs[i]
    return p


class StepAsideMatchesSwift(unittest.TestCase):
    """The cases of DFlashDrafterGPUTests' step-aside tests, on the port."""

    def test_classic(self):
        a = dp.StepAside(rule="classic")

        def lose(n=8):
            for _ in range(n):
                a.record(2, 30, 10)

        lose(7)
        self.assertEqual(a.remaining, 0)
        lose(1)
        self.assertEqual((a.remaining, a.pause), (16, 32))
        steps = 0
        while a.take_step():
            steps += 1
        self.assertEqual(steps, 16)
        lose(1)
        self.assertEqual(a.remaining, 0)
        lose(7)
        self.assertEqual(a.remaining, 32)
        while a.take_step():
            pass
        for _ in range(8):
            a.record(4, 30, 10)
        self.assertEqual((a.remaining, a.pause), (0, 16))
        for _ in range(12):
            lose()
            while a.take_step():
                pass
        self.assertEqual(a.pause, 512)
        lose()
        self.assertEqual(a.remaining, 512)

    def test_early(self):
        a = dp.StepAside()

        def record(n, tokens, ms):
            for _ in range(n):
                a.record(tokens, ms, 10)

        record(2, 2, 30)
        self.assertEqual(a.remaining, 0)
        record(1, 2, 30)
        self.assertEqual((a.remaining, a.pause, a.probing), (16, 32, True))
        while a.take_step():
            pass
        record(2, 2, 21)
        self.assertEqual(a.remaining, 0)
        record(1, 2, 21)
        self.assertEqual((a.remaining, a.pause), (32, 64))
        while a.take_step():
            pass
        record(3, 4, 30)
        self.assertEqual((a.remaining, a.probing, a.pause), (0, False, 64))
        record(5, 4, 30)
        self.assertEqual((a.remaining, a.pause), (0, 16))
        mild = dp.StepAside()
        for _ in range(7):
            mild.record(2, 21, 10)
        self.assertEqual(mild.remaining, 0)
        mild.record(2, 21, 10)
        self.assertEqual(mild.remaining, 16)
        blind = dp.StepAside()
        for _ in range(24):
            blind.record(1, 100, 0)
        self.assertEqual(blind.remaining, 0)


class Replay(unittest.TestCase):
    def test_plain_steps_when_nothing_lands(self):
        # No draft ever lands and the drafter knows it: EVICT takes one row
        # (a plain step after a draft), which only the aside rule stops.
        p = prompt([0] * 64, qs=[[0.01] * 15] * 64)
        c = costs()
        self.assertAlmostEqual(dp.bound(p, c), 64 * 15.0)
        plain_start_only = dp.replay(p, c, dp.Rule("x", plain_start=64, aside=None))
        self.assertAlmostEqual(plain_start_only.ms, 64 * 15.0)
        self.assertEqual(plain_start_only.passes, 0)

    def test_every_draft_lands(self):
        # Every pass of 16 rows keeps 16 tokens for 10 + 90 ms: 6.25 ms a token.
        p = prompt([15] * 64, qs=[[0.99] * 15] * 64)
        c = costs()
        out = dp.replay(p, c, dp.Rule("always", plain_start=0, aside=None))
        self.assertEqual(out.passes, 4)
        self.assertAlmostEqual(out.ms, 4 * (10 + 15 + 5 * 15))
        self.assertAlmostEqual(dp.bound(p, c), out.ms)

    def test_limit_caps_the_last_pass(self):
        p = prompt([15] * 20, qs=[[0.99] * 15] * 20)
        out = dp.replay(p, costs(), dp.Rule("always", plain_start=0, aside=None))
        # 16 tokens, then a pass capped at the 4 still wanted.
        self.assertEqual(out.passes, 2)
        self.assertAlmostEqual(out.ms, (10 + 90) + (10 + 15 + 15))

    def test_gate_reads_the_last_picks(self):
        # Confidence low on the first half: the gate keeps those plain.
        n = 32
        confs = [0.3] * 16 + [0.99] * 16
        p = prompt([3] * n, qs=[[0.95] * 15] * n, confs=confs)
        gated = dp.replay(
            p, costs(), dp.Rule("g", plain_start=0, aside=None, gate=0.9, gate_tokens=1)
        )
        # Positions 100 (no confidence yet: drafts) ... the first pass keeps 4.
        self.assertGreater(gated.aside_steps, 8)
        self.assertGreater(gated.passes, 2)

    def test_bound_beats_every_rule(self):
        rng = random.Random(7)
        for _ in range(20):
            n = rng.randint(20, 120)
            accs = [rng.choice([0, 0, 1, 2, 3, 5, 8, 15]) for _ in range(n)]
            qs = [[rng.random() for _ in range(15)] for _ in range(n)]
            confs = [rng.random() for _ in range(n)]
            p = prompt(accs, qs=qs, confs=confs)
            c = costs(draft=rng.uniform(5, 15), per_row=rng.uniform(3, 8))
            best = dp.bound(p, c)
            for rule in dp.rules():
                self.assertLessEqual(best, dp.replay(p, c, rule).ms + 1e-9, rule.name)
            self.assertLessEqual(best, p.steps * p.decode_ms + 1e-9)


class Costs(unittest.TestCase):
    def test_verify_is_a_line_through_the_widths(self):
        normal = []
        for prompt in range(2):
            # Each prompt's first pass is left out.
            normal.append(
                {"prompt": prompt, "kind": "pass", "rows": 2, "draft_ms": 99.0, "step_ms": 999.0}
            )
            for rows, ms, n in ((2, 20.0, 6), (4, 30.0, 3), (8, 50.0, 1)):
                for _ in range(n):
                    normal.append(
                        {
                            "prompt": prompt,
                            "kind": "pass",
                            "rows": rows,
                            "draft_ms": 10.0,
                            "step_ms": ms,
                        }
                    )
        c = dp.costs_from(normal)
        self.assertEqual(c.draft, 10.0)
        self.assertAlmostEqual(c.verify[2], 20.0)
        self.assertAlmostEqual(c.verify[6], 40.0)
        self.assertAlmostEqual(c.verify[16], 90.0)

    def test_scaled(self):
        c = dp.scaled(costs(draft=10.0, per_row=5.0, base=15.0), draft=0.5, per_row=0.5)
        self.assertEqual(c.draft, 5.0)
        self.assertAlmostEqual(c.verify[2], 20.0)
        self.assertAlmostEqual(c.verify[10], 20.0 + 0.5 * 40.0)


class Files(unittest.TestCase):
    def test_reads_traces_and_reports(self):
        normal = [
            {"prompt": 0, "kind": "plain", "P": 10, "N": 40, "decode_ms": 15.0, "identical": True}
        ]
        # The oracle run's plain decode came later, under other load: the
        # normal run's is the one its passes were timed against.
        oracle = [dict(normal[0], decode_ms=99.0)]
        pos = 10
        for i in range(39):
            kind = "aside" if i < 4 else "pass"
            rows = 1 if kind == "aside" else 4
            normal.append(
                {
                    "prompt": 0,
                    "kind": kind,
                    "pos": pos,
                    "rows": rows,
                    "acc": 0,
                    "draft_ms": 0.0 if kind == "aside" else 10.0,
                    "step_ms": 30.0,
                    "q": [] if kind == "aside" else [0.5] * 15,
                    "p": [0.9],
                }
            )
            pos += 1
        for i in range(39):
            oracle.append(
                {
                    "prompt": 0,
                    "kind": "oracle",
                    "pos": 10 + i,
                    "rows": 16,
                    "acc": i % 4,
                    "draft_ms": 10.0,
                    "step_ms": 90.0,
                    "q": [0.5] * 15,
                    "p": [0.8] * 16,
                }
            )
        with tempfile.TemporaryDirectory() as scratch:
            paths = []
            for name, lines in (("n.jsonl", normal), ("o.jsonl", oracle)):
                path = os.path.join(scratch, name)
                with open(path, "w") as handle:
                    handle.write("\n".join(json.dumps(entry) for entry in lines) + "\n")
                paths.append(path)
            said = []
            results = dp.report(*paths, say=said.append)
        self.assertIn("current", results)
        self.assertIn("bound (hindsight)", results)
        c = dp.costs_from(normal)
        self.assertEqual(c.draft, 10.0)
        self.assertEqual(c.verify[4], 30.0)
        self.assertTrue(any(line.startswith("  conf[0.80,0.90)") for line in said))
        self.assertTrue(any(line.endswith("plain ms/token 0:15.00") for line in said))


if __name__ == "__main__":
    unittest.main()
