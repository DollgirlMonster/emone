#!/usr/bin/env python3
"""Write the synthetic snapshot and `forward.json` for the Swift Inkling 2 loader
and forward tests.

    cd benchmark && python3 inkling2_snapshot_fixtures.py          # rewrite them
    cd benchmark && python3 inkling2_snapshot_fixtures.py --check  # fail if stale

The snapshot is the converter's output for the synthetic checkpoint of
`test_prepare_inkling2` (the real config shrunk, the real quant config, random
weights from a fixed seed), with `log_scaling_n_floor` set to 1 so that a global
layer's `tau` is not 1 from position 1. It is about 1.8 MB and lands in
`Inkling2Fixtures/snapshot/`.

`forward.json` is `inkling2_forward` run on it: for each of `TOKENS`, the
logits and every named state of that token (the normalized embedding and each
visit's `mid` and output), in float32. The Swift forward is held to these.

`--check` compares the snapshot's files byte for byte (the converter only
copies and transposes) and `forward.json` numerically, because the forward's
float32 products may round differently with another BLAS.
"""

from __future__ import annotations

import json
import pathlib
import shutil
import sys
import tempfile

import numpy as np

import inkling2_forward as fw
from inkling2_fixtures import OUT_DIR, render
from test_prepare_inkling2 import Checkpoint, prep, quiet, small_config

SNAPSHOT = OUT_DIR / "snapshot"
FORWARD = OUT_DIR / "forward.json"
TOKENS = [5, 17, 3, 30, 5]
RTOL, ATOL = 1e-5, 1e-6


def f32(a: np.ndarray) -> list[float]:
    """Float32 values, each written with the fewest digits that read back exactly."""
    return [float(str(x)) for x in np.asarray(a, dtype=np.float32).reshape(-1)]


def forward_doc(snapshot: pathlib.Path) -> dict:
    model = fw.Model(fw.Snapshot(snapshot))
    steps = []
    for token in TOKENS:
        logits = model.step(token)
        steps.append(
            {
                "token": token,
                "logits": f32(logits),
                "states": {name: f32(x) for name, x in model.states.items()},
            }
        )
    return {"tokens": TOKENS, "steps": steps}


def build(into: pathlib.Path) -> tuple[pathlib.Path, dict]:
    doc = small_config()
    doc["text_config"]["log_scaling_n_floor"] = 1
    ckpt = Checkpoint(into, doc=doc)
    out = into / "out"
    quiet(prep.convert, ckpt.dir, out)
    return out, forward_doc(out)


def same_numbers(a, b) -> bool:
    if isinstance(a, dict):
        return (
            isinstance(b, dict)
            and a.keys() == b.keys()
            and all(same_numbers(a[k], b[k]) for k in a)
        )
    if isinstance(a, list) and a and isinstance(a[0], float):
        return (
            isinstance(b, list)
            and len(a) == len(b)
            and bool(np.allclose(a, b, rtol=RTOL, atol=ATOL))
        )
    if isinstance(a, list):
        return (
            isinstance(b, list)
            and len(a) == len(b)
            and all(same_numbers(x, y) for x, y in zip(a, b, strict=True))
        )
    return a == b


def stale(out: pathlib.Path, doc: dict) -> list[str]:
    found = []
    want = {p.name for p in out.iterdir()}
    have = {p.name for p in SNAPSHOT.iterdir()} if SNAPSHOT.is_dir() else set()
    if want != have:
        found.append("snapshot/ (files differ)")
    else:
        found += [
            f"snapshot/{n}"
            for n in sorted(want)
            if (out / n).read_bytes() != (SNAPSHOT / n).read_bytes()
        ]
    if not FORWARD.is_file() or not same_numbers(doc, json.loads(FORWARD.read_text())):
        found.append("forward.json")
    return found


def main(argv: list[str]) -> int:
    check = argv == ["--check"]
    if argv and not check:
        print(__doc__, file=sys.stderr)
        return 2
    with tempfile.TemporaryDirectory() as tmp:
        out, doc = build(pathlib.Path(tmp))
        if check:
            found = stale(out, doc)
            if found:
                print("stale fixtures: " + ", ".join(found), file=sys.stderr)
                return 1
            return 0
        if SNAPSHOT.exists():
            shutil.rmtree(SNAPSHOT)
        shutil.copytree(out, SNAPSHOT)
        FORWARD.write_text(render(doc))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
