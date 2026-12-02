#!/usr/bin/env python3
"""Split fine-task accuracy into 'got the layout' vs 'named it precisely'.

    python scripts/stage1_breakdown.py

`layout`   the predicted predicate falls in the same coarse class as the gold
`specific` exact match, restricted to gold predicates that are specific
`joint`    among layout-correct items, how often the predicate was exact

The point of the split: a rule with an eight-word vocabulary can win on layout
and score zero on specificity, which is a different failure from being wrong.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import stage1  # noqa: E402


def main() -> int:
    rows = []
    for path in sorted((ROOT / "results/stage1").glob("fine__*.jsonl")):
        rows.extend(json.loads(line) for line in path.open(encoding="utf-8") if line.strip())
    table = stage1.breakdown(rows)
    out = ROOT / "results/stage1/breakdown.json"
    out.write_text(json.dumps(table, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{'cell':28s}{'n':>5s}{'layout':>9s}{'specific':>10s}{'joint':>8s}")
    for key in sorted(table):
        block = table[key]
        spec = "—" if block["specific"] is None else f"{block['specific'] * 100:.1f}"
        joint = "—" if block["joint"] is None else f"{block['joint'] * 100:.1f}"
        print(f"{key:28s}{block['n']:>5d}{block['layout'] * 100:>9.1f}{spec:>10s}{joint:>8s}")
    print(f"wrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
