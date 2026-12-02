#!/usr/bin/env python3
"""Re-score existing predictions under a coarser, defensible taxonomy.

No model calls: collapsing a label set is a partition, so every stored answer can
be re-scored offline. Two collapses:

    positional   on / in / touching -> overlap   (they share one geometric signature)
    semantic     47 PSG verbs -> 10 verb families

Also reports the `decidable` column, which drops `front` -- a class that needs
depth and cannot be produced by any coordinate method.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import stage1  # noqa: E402

S1 = ROOT / "results/stage1"
OUT = S1 / "collapsed.json"


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def dedupe(rows: list[dict]) -> list[dict]:
    latest = {}
    for row in rows:
        key = (row["method"], row["condition"], row["task"], row["item_id"])
        if row.get("error") and key in latest and not latest[key].get("error"):
            continue
        latest[key] = row
    return list(latest.values())


def main() -> int:
    rows = []
    for path in S1.glob("*.jsonl"):
        if path.name == "collapsed.json":
            continue
        rows.extend(load(path))
    rows = dedupe(rows)

    positional = defaultdict(lambda: {"n": 0, "raw": 0, "merged": 0, "decidable": 0, "decidable_n": 0})
    semantic = defaultdict(lambda: {"n": 0, "raw": 0, "family": 0})
    for row in rows:
        key = (row["method"], row["condition"], row["task"])
        if row["task"] == "coarse":
            gold, pred = row["gold_coarse"], row.get("pred")
            block = positional[key]
            block["n"] += 1
            block["raw"] += int(pred == gold)
            gp, pp = stage1.collapse_positional(gold), stage1.collapse_positional(pred)
            block["merged"] += int(gp == pp)
            if gold not in stage1.UNDECIDABLE:
                block["decidable_n"] += 1
                block["decidable"] += int(gp == pp)
        elif row["task"] == "semantic":
            gold = row["gold_semantic"]
            pred = row.get("pred")
            block = semantic[key]
            block["n"] += 1
            block["raw"] += int(pred == gold)
            block["family"] += int(stage1.collapse_semantic(pred) == stage1.collapse_semantic(gold))

    result = {"positional": {}, "semantic": {}}
    for key, b in positional.items():
        n = max(1, b["n"])
        dn = max(1, b["decidable_n"])
        result["positional"]["|".join(key)] = {
            "n": b["n"],
            "raw_8class": round(b["raw"] / n, 4),
            "merged_5class": round(b["merged"] / n, 4),
            "decidable_4class": round(b["decidable"] / dn, 4),
        }
    for key, b in semantic.items():
        n = max(1, b["n"])
        result["semantic"]["|".join(key)] = {
            "n": b["n"],
            "raw_47class": round(b["raw"] / n, 4),
            "verb_family_10": round(b["family"] / n, 4),
        }

    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{'cell':34s}{'n':>5s}{'8-class':>9s}{'5-class':>9s}{'decidable':>11s}")
    for key in sorted(result["positional"]):
        b = result["positional"][key]
        print(f"{key:34s}{b['n']:>5d}{b['raw_8class'] * 100:>9.1f}{b['merged_5class'] * 100:>9.1f}"
              f"{b['decidable_4class'] * 100:>11.1f}")
    print(f"\n{'cell':34s}{'n':>5s}{'47 verbs':>10s}{'10 families':>13s}")
    for key in sorted(result["semantic"]):
        b = result["semantic"][key]
        print(f"{key:34s}{b['n']:>5d}{b['raw_47class'] * 100:>10.1f}{b['verb_family_10'] * 100:>13.1f}")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
