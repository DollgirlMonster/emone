#!/usr/bin/env python3
"""Replay rules for when DFlash drafts, offline, from dflash-run traces.

A normal traced run (`dflash-run --trace normal.jsonl`) gives the costs: the
drafter's time, each verify width's time, a plain step's time. An oracle run
of the same prompts (`--oracle --trace oracle.jsonl`) gives, at every
position, how many drafts a pass there would keep (`acc`), the drafter's
probability of each draft (`q`) and the target's confidence in its own pick
(`p[0]`). A pass's outcome does not depend on what ran before it (verify rows
are decode's arithmetic, and the drafter sees every committed token's
features either way), so any rule can be replayed on these, including the
best possible one, which knows every outcome in advance.

    python3 benchmark/dflash_policy.py usual-off.jsonl usual-off-oracle.jsonl \\
        [more normal/oracle pairs ...]

Prints, per pair: the costs used; how the replayed current rule compares to
what the normal run measured (the check that the replay is faithful); each
rule's speedup over plain decode per prompt, with the mean and the worst; and
how often drafts land by the target's recent confidence.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass, field

MAX_ROWS = 16
# The prior verify table (ms by rows) the loop starts from; only used for
# widths a normal run never measured, scaled to the ones it did.
PRIOR = {1: 17.2, 2: 25.4, 4: 36.3, 6: 49.7, 8: 60.8, 12: 85.5, 16: 109.2}


def interpolate(points: dict[int, float], rows: int) -> float:
    """Linear between known widths, along the last segment past either end."""
    known = sorted(points)
    if rows in points:
        return points[rows]
    if len(known) == 1:
        return points[known[0]]
    lower, upper = known[0], known[1]
    for index in range(1, len(known)):
        lower, upper = known[index - 1], known[index]
        if rows <= upper:
            break
    slope = (points[upper] - points[lower]) / (upper - lower)
    return max(0.0, points[lower] + slope * (rows - lower))


@dataclass
class Costs:
    draft: float
    verify: dict[int, float]  # rows (2...16) -> verify and commit ms

    def pass_ms(self, rows: int, step: float) -> float:
        return self.draft + (step if rows == 1 else self.verify[rows])


@dataclass
class Prompt:
    index: int
    decode_ms: float  # plain decode ms per token
    first: int  # first boundary position
    last: int  # last boundary position
    acc: dict[int, int] = field(default_factory=dict)
    q: dict[int, list[float]] = field(default_factory=dict)
    conf: dict[int, float] = field(default_factory=dict)  # pick after position

    @property
    def steps(self) -> int:
        return self.last - self.first + 1


def read_lines(path: str) -> list[dict]:
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def costs_from(normal: list[dict], min_samples: int = 3) -> Costs:
    """Medians from a normal run, each prompt's first pass left out (it
    carries one-time costs, as the loop's own bookkeeping leaves it out)."""
    seen: set[int] = set()
    drafts: list[float] = []
    by_rows: dict[int, list[float]] = {}
    for line in normal:
        if line["kind"] not in ("pass", "decode"):
            continue
        if line["prompt"] not in seen:
            seen.add(line["prompt"])
            continue
        drafts.append(line["draft_ms"])
        if line["kind"] == "pass":
            by_rows.setdefault(line["rows"], []).append(line["step_ms"])
    if not drafts:
        raise ValueError("the normal trace has no drafted passes")
    kept = {r: v for r, v in by_rows.items() if len(v) >= min_samples} or by_rows
    measured = {r: statistics.median(v) for r, v in kept.items()}
    if len(measured) == 1:
        # One width measured: the prior's shape through it.
        ((rows, ms),) = measured.items()
        scale = ms / interpolate(PRIOR, rows)
        verify = {r: interpolate(PRIOR, r) * scale for r in range(2, MAX_ROWS + 1)}
    else:
        # A verify costs about a fixed time plus a time per row: the line
        # through the widths' medians, each weighted by its passes, so a
        # width seen a few times does not bend the rest.
        weight = {r: len(kept[r]) for r in measured}
        total = sum(weight.values())
        mean_r = sum(r * weight[r] for r in measured) / total
        mean_ms = sum(measured[r] * weight[r] for r in measured) / total
        spread = sum(weight[r] * (r - mean_r) ** 2 for r in measured)
        slope = max(
            0.0, sum(weight[r] * (r - mean_r) * (measured[r] - mean_ms) for r in measured) / spread
        )
        verify = {r: mean_ms + slope * (r - mean_r) for r in range(2, MAX_ROWS + 1)}
    return Costs(draft=statistics.median(drafts), verify=verify)


def scaled(costs: Costs, draft: float = 1.0, per_row: float = 1.0) -> Costs:
    """These costs with the drafter's time and each verify row past the
    second scaled: what a faster drafter or a cheaper verify row would give."""
    base = costs.verify[2]
    return Costs(
        draft=costs.draft * draft,
        verify={r: base + per_row * (ms - base) for r, ms in costs.verify.items()},
    )


def prompts_from(oracle: list[dict]) -> list[Prompt]:
    decode = {entry["prompt"]: entry["decode_ms"] for entry in oracle if entry["kind"] == "plain"}
    by_prompt: dict[int, list[dict]] = {}
    for line in oracle:
        if line["kind"] in ("oracle", "decode"):
            by_prompt.setdefault(line["prompt"], []).append(line)
    prompts = []
    for index, lines in sorted(by_prompt.items()):
        if index not in decode:
            continue
        positions = [entry["pos"] for entry in lines]
        prompt = Prompt(index, decode[index], min(positions), max(positions))
        for entry in lines:
            prompt.acc[entry["pos"]] = entry["acc"] if entry["kind"] == "oracle" else 0
            prompt.q[entry["pos"]] = entry["q"]
            if entry["p"]:
                prompt.conf[entry["pos"]] = entry["p"][0]
        prompts.append(prompt)
    return prompts


def expected_produced(probs: list[float], rows: int) -> float:
    expected, reach = 1.0, 1.0
    for i in range(min(rows - 1, len(probs))):
        reach *= probs[i]
        expected += reach
    return expected


def evict_rows(probs: list[float], costs: Costs, step: float, max_rows: int = MAX_ROWS) -> int:
    best, best_rate = 1, 1.0 / costs.pass_ms(1, step)
    for rows in range(2, max(2, max_rows) + 1):
        rate = expected_produced(probs, rows) / costs.pass_ms(rows, step)
        if rate > best_rate:
            best, best_rate = rows, rate
    return best


class StepAside:
    """`DFlashStepAside`, rule `early` or `classic`, with its constants
    overridable to try others."""

    def __init__(
        self,
        rule="early",
        window=8,
        probe=3,
        early_excess=2.0,
        first_pause=16,
        max_pause=512,
        growth=2,
    ):
        self.rule, self.window, self.probe = rule, window, probe
        self.early_excess, self.first_pause, self.max_pause = early_excess, first_pause, max_pause
        self.growth = growth
        self.pause, self.remaining, self.probing = first_pause, 0, False
        self.tokens: list[int] = []
        self.millis: list[float] = []

    def record(self, count: int, ms: float, decode_ms: float) -> None:
        self.tokens.append(count)
        self.millis.append(ms)
        if len(self.tokens) > self.window:
            self.tokens.pop(0)
            self.millis.pop(0)
        if decode_ms <= 0:
            return
        passes = len(self.tokens)
        excess = sum(self.millis) - decode_ms * sum(self.tokens)
        full = passes == self.window
        if self.rule == "classic":
            if not full:
                return
            losing = excess > 0
        elif self.probing:
            if passes < self.probe:
                return
            losing = excess > 0
            if not losing:
                self.probing = False
        elif full:
            losing = excess > 0
        elif passes >= self.probe and excess > self.early_excess * decode_ms:
            losing = True
        else:
            return
        if losing:
            self.remaining = self.pause
            self.pause = min(self.pause * self.growth, self.max_pause)
            self.tokens.clear()
            self.millis.clear()
            self.probing = self.rule == "early"
        elif full:
            self.pause = self.first_pause

    def take_step(self) -> bool:
        if self.remaining > 0:
            self.remaining -= 1
            return True
        return False


@dataclass
class Rule:
    """A rule for when to draft: the decoder's own (plain start, step aside,
    EVICT) with optional changes. `gate` drafts only while the mean of the
    target's confidence in the last `gate_tokens` committed tokens is at
    least `gate`; `calibrate` raises the drafter's probabilities to that power
    before EVICT reads them."""

    name: str
    plain_start: int = 4
    aside: dict | None = field(default_factory=dict)  # None: never step aside
    gate: float | None = None
    gate_tokens: int = 4
    calibrate: float = 1.0
    max_rows: int = MAX_ROWS
    # Hindsight, to split the bound's lead: each pass verifies exactly the
    # rows that land (`rows`), or a pass that would lose is a plain step
    # instead (`skip`).
    hindsight_rows: bool = False
    hindsight_skip: bool = False


@dataclass
class Outcome:
    ms: float
    passes: int = 0
    aside_steps: int = 0
    tokens: int = 0


def replay(prompt: Prompt, costs: Costs, rule: Rule) -> Outcome:
    step = prompt.decode_ms
    aside = StepAside(**rule.aside) if rule.aside is not None else None
    plain_start = rule.plain_start
    passes_here = 0
    out = Outcome(ms=0.0)
    p = prompt.first
    end = prompt.last + 1
    while p < end:
        limit = end - p
        plain = False
        if plain_start > 0:
            plain_start -= 1
            plain = True
        elif aside is not None and aside.take_step():
            plain = True
        elif rule.gate is not None:
            recent = [prompt.conf[x] for x in range(p - rule.gate_tokens, p) if x in prompt.conf]
            plain = bool(recent) and sum(recent) / len(recent) < rule.gate
        if plain:
            out.ms += step
            out.aside_steps += 1
            p += 1
            continue
        probs = [x**rule.calibrate for x in prompt.q[p]]
        rows = evict_rows(probs, costs, step, rule.max_rows)
        if rule.hindsight_rows:
            rows = min(MAX_ROWS, prompt.acc[p] + 1)
        rows = min(rows, max(1, limit))
        tokens = 1 if rows == 1 else min(prompt.acc[p], rows - 1) + 1
        tokens = min(tokens, limit)
        ms = costs.pass_ms(rows, step)
        if rule.hindsight_skip and ms > tokens * step:
            out.ms += step
            out.aside_steps += 1
            p += 1
            continue
        passes_here += 1
        out.passes += 1
        if aside is not None and passes_here > 1:
            aside.record(tokens, ms, step)
        out.ms += ms
        p += tokens
    out.tokens = prompt.steps
    return out


def bound(prompt: Prompt, costs: Costs) -> float:
    """The least time any rule could take, knowing every pass's outcome."""
    step = prompt.decode_ms
    end = prompt.last + 1
    best = {end: 0.0}
    for p in range(prompt.last, prompt.first - 1, -1):
        t = step + best[p + 1]
        k = prompt.acc[p]
        for rows in range(2, min(MAX_ROWS, k + 1) + 1):
            tokens = min(rows, end - p)
            t = min(t, costs.verify[rows] + costs.draft + best[p + tokens])
        best[p] = t
    return best[prompt.first]


def measured(normal: list[dict]) -> dict[int, float]:
    """Each prompt's measured speedup in the normal run: plain ms for its
    steps over the time its traced steps took."""
    decode = {entry["prompt"]: entry["decode_ms"] for entry in normal if entry["kind"] == "plain"}
    spent: dict[int, float] = {}
    tokens: dict[int, int] = {}
    for line in normal:
        if line["kind"] in ("pass", "decode", "aside"):
            index = line["prompt"]
            spent[index] = spent.get(index, 0.0) + line["draft_ms"] + line["step_ms"]
            tokens[index] = tokens.get(index, 0) + line["acc"] + 1
    return {i: decode[i] * tokens[i] / spent[i] for i in spent if i in decode and spent[i] > 0}


def rules() -> list[Rule]:
    out = [
        Rule("current"),
        Rule("classic", aside={"rule": "classic"}),
        Rule("no-aside", aside=None),
        Rule("probe1", aside={"probe": 1}),
        Rule("pause-x4", aside={"growth": 4}),
        Rule("probe1-x4", aside={"probe": 1, "growth": 4}),
    ]
    for tokens in (1, 2, 4, 8):
        for gate in (0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95):
            out.append(Rule(f"gate{tokens}@{gate}", gate=gate, gate_tokens=tokens))
            out.append(
                Rule(f"gate{tokens}@{gate}-noaside", gate=gate, gate_tokens=tokens, aside=None)
            )
    for power in (0.5, 0.7, 0.85, 1.5, 2.0):
        out.append(Rule(f"calib^{power}", calibrate=power))
    out.append(Rule("hindsight-rows", hindsight_rows=True))
    out.append(Rule("hindsight-skip", hindsight_skip=True))
    out.append(
        Rule("hindsight-both", plain_start=0, aside=None, hindsight_rows=True, hindsight_skip=True)
    )
    return out


# What a faster drafter or a cheaper verify row would give, under the
# current rule: (name, drafter time factor, per-row verify factor).
SCENARIOS = [
    ("draft x0.75", 0.75, 1.0),
    ("draft x0.5", 0.5, 1.0),
    ("draft x0.25", 0.25, 1.0),
    ("row x0.75", 1.0, 0.75),
    ("row x0.5", 1.0, 0.5),
    ("draft x0.5 row x0.75", 0.5, 0.75),
]


def confidence_table(prompts: list[Prompt], costs: Costs, tokens: int = 4) -> list[str]:
    """Positions by the mean target confidence of the last `tokens` picks:
    how many, the mean drafts a full pass keeps, and how often a pass sized
    with hindsight beats plain steps."""
    edges = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.01]
    rows = []
    for lo, hi in zip(edges, edges[1:], strict=False):
        accs, wins = [], 0
        for prompt in prompts:
            for p in range(prompt.first, prompt.last + 1):
                recent = [prompt.conf[x] for x in range(p - tokens, p) if x in prompt.conf]
                if not recent:
                    continue
                mean = sum(recent) / len(recent)
                if not lo <= mean < hi:
                    continue
                k = prompt.acc[p]
                accs.append(k)
                rows_used = min(MAX_ROWS, k + 1)
                if (
                    rows_used > 1
                    and costs.pass_ms(rows_used, prompt.decode_ms) < (k + 1) * prompt.decode_ms
                ):
                    wins += 1
        if accs:
            rows.append(
                f"  conf[{lo:.2f},{min(hi, 1.0):.2f})  n={len(accs):5d}  "
                f"mean_acc={statistics.mean(accs):5.2f}  pass_wins={wins / len(accs):5.1%}"
            )
    return rows


def report(normal_path: str, oracle_path: str, say=print) -> dict[str, list[float]]:
    normal = read_lines(normal_path)
    oracle = read_lines(oracle_path)
    costs = costs_from(normal)
    prompts = prompts_from(oracle)
    # A plain step costs what the normal run's plain decode took: the oracle
    # run's own plain decode is minutes later, under whatever load came then,
    # while the normal run's passes were timed back to back with it.
    plain_ms = {entry["prompt"]: entry["decode_ms"] for entry in normal if entry["kind"] == "plain"}
    for prompt in prompts:
        prompt.decode_ms = plain_ms.get(prompt.index, prompt.decode_ms)
    say(f"== {normal_path} + {oracle_path}")
    verify = " ".join(f"{r}:{costs.verify[r]:.1f}" for r in (2, 3, 4, 6, 8, 12, 16))
    plain = " ".join(f"{p.index}:{p.decode_ms:.2f}" for p in prompts)
    say(f"costs: draft {costs.draft:.2f} ms, verify {verify}; plain ms/token {plain}")
    real = measured(normal)
    results: dict[str, list[float]] = {}
    header = "rule".ljust(32) + "".join(f"p{p.index}".rjust(7) for p in prompts) + "   mean  worst"
    say(header)

    def row(name: str, speedups: list[float]) -> None:
        results[name] = speedups
        cells = "".join(f"{s:7.3f}" for s in speedups)
        say(name.ljust(32) + cells + f"  {statistics.mean(speedups):5.3f}  {min(speedups):5.3f}")

    if real:
        row("measured (normal run)", [real.get(p.index, math.nan) for p in prompts])
    row("bound (hindsight)", [p.decode_ms * p.steps / bound(p, costs) for p in prompts])
    for rule in rules():
        row(rule.name, [p.decode_ms * p.steps / replay(p, costs, rule).ms for p in prompts])
    current = Rule("current")
    for name, draft, per_row in SCENARIOS:
        cheaper = scaled(costs, draft, per_row)
        row(
            f"{name}: current",
            [p.decode_ms * p.steps / replay(p, cheaper, current).ms for p in prompts],
        )
        row(f"{name}: bound", [p.decode_ms * p.steps / bound(p, cheaper) for p in prompts])
    say("drafts kept by the target's confidence in its last 4 picks:")
    for line in confidence_table(prompts, costs):
        say(line)
    return results


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("traces", nargs="+", help="normal and oracle trace pairs")
    args = parser.parse_args(argv)
    if len(args.traces) % 2:
        parser.error("traces come in pairs: a normal run, then its oracle run")
    pooled: dict[str, list[float]] = {}
    for normal, oracle in zip(args.traces[::2], args.traces[1::2], strict=True):
        for name, speedups in report(normal, oracle).items():
            pooled.setdefault(name, []).extend(speedups)
    if len(args.traces) > 2:
        print("== every prompt")
        ranked = sorted(pooled.items(), key=lambda kv: -statistics.mean(kv[1]))
        for name, speedups in ranked:
            finite = [s for s in speedups if not math.isnan(s)]
            if finite:
                print(
                    name.ljust(32) + f"mean {statistics.mean(finite):5.3f}  "
                    f"worst {min(finite):5.3f}  n={len(finite)}"
                )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
