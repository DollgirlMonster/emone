#!/usr/bin/env python3
"""Write `schedule.json`, the layer schedule of the real config, for the Swift
`Inkling2Schedule` tests.

    cd benchmark && python3 inkling2_model_fixtures.py          # rewrite it
    cd benchmark && python3 inkling2_model_fixtures.py --check  # fail if stale
"""

from __future__ import annotations

import sys

import inkling2_model as model
from inkling2_fixtures import OUT_DIR, render


def build() -> dict[str, dict]:
    c = model.Config.load(OUT_DIR / "config.json")
    return {"schedule.json": model.schedule(c)}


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
