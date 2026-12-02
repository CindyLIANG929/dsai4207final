#!/usr/bin/env python3
"""External check of the bbox rule layer on VRD's human spatial predicates.

PSG is mask-annotated, so it can tell us whether our mask geometry agrees with
humans. VRD is the complementary test: boxes only, human-written predicates,
5,000 images and 70 predicates. It answers a different question from the main
experiment — not "which representation is better" but "do geometric rules
reproduce what people call a spatial relation at all".

This script never fabricates numbers: if the annotations are absent it prints
where to put them and exits.

Expected layout:
    data/vrd/annotations_train.json
    data/vrd/annotations_test.json
Each file is a JSON list of
    {"filename": str,
     "objects": [{"name": str, "bbox": [x, y, w, h]}],
     "relationships": [{"subject": {...}, "object": {...}, "predicate": str}]}

Usage:
    python scripts/vrd_check.py --split test
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/analysis/vrd_check.json"

# VRD's 70 predicates are mostly actions; only these describe layout.
SPATIAL = {
    "to the left of": "left_of",
    "to the right of": "right_of",
    "above": "above",
    "below": "below",
    "on": "on",
    "under": "under",
    "near": "near",
}
UNDECIDABLE = {"in front of", "behind"}   # need depth; a box cannot carry it

MARGIN = 0.10
NEAR_GAP = 0.15


def to_xyxy(bbox):
    x, y, w, h = bbox
    return [x, y, x + w, y + h]


def geometry(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    return {
        "dx": (ax1 + ax2) / 2 - (bx1 + bx2) / 2,
        "dy": (ay1 + ay2) / 2 - (by1 + by2) / 2,
        "min_w": min(ax2 - ax1, bx2 - bx1),
        "min_h": min(ay2 - ay1, by2 - by1),
        "ix": max(0.0, min(ax2, bx2) - max(ax1, bx1)),
        "gap": (max(bx1 - ax2, ax1 - bx2, 0.0) ** 2 + max(by1 - ay2, ay1 - by2, 0.0) ** 2) ** 0.5,
        "bottom_to_top": ay2 - by1,
    }


def predict(g) -> set[str]:
    out = set()
    if g["dx"] < -MARGIN * g["min_w"]:
        out.add("left_of")
    if g["dx"] > MARGIN * g["min_w"]:
        out.add("right_of")
    if g["dy"] < -MARGIN * g["min_h"]:
        out.add("above")
    if g["dy"] > MARGIN * g["min_h"]:
        out.add("below")
    if g["gap"] <= NEAR_GAP * g["min_h"]:
        out.add("near")
    if 0 < g["bottom_to_top"] <= 0.15 * g["min_h"] and g["ix"] > 0:
        out.add("on")
    if g["dy"] > 0 and g["ix"] > 0:
        out.add("under")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--path", default=None)
    args = ap.parse_args()

    path = Path(args.path) if args.path else ROOT / f"data/vrd/annotations_{args.split}.json"
    if not path.exists():
        print(f"missing {path}")
        print("Download the VRD annotations (Lu et al., ECCV 2016) and place them under data/vrd/.")
        print("Nothing is reported until the file exists; this check must not invent numbers.")
        return 1

    data = json.loads(path.read_text(encoding="utf-8"))
    gold = Counter()
    hit = defaultdict(Counter)
    undecidable = Counter()
    for item in data:
        for rel in item.get("relationships", []):
            predicate = str(rel.get("predicate", "")).strip().lower()
            if predicate in UNDECIDABLE:
                undecidable[predicate] += 1
                continue
            mapped = SPATIAL.get(predicate)
            if not mapped:
                continue
            try:
                a = to_xyxy(rel["subject"]["bbox"])
                b = to_xyxy(rel["object"]["bbox"])
            except (KeyError, TypeError, ValueError):
                continue
            gold[mapped] += 1
            if mapped in predict(geometry(a, b)):
                hit[mapped][predicate] += 1

    report = {
        "split": args.split,
        "images": len(data),
        "spatial_relations": sum(gold.values()),
        "per_predicate": {
            p: {"n": gold[p], "rule_recall": round(hit[p][k] / gold[p], 4)}
            for p in gold for k in [next(k for k, v in SPATIAL.items() if v == p)]
        },
        "overall_rule_recall": round(sum(sum(c.values()) for c in hit.values()) / max(1, sum(gold.values())), 4),
        "undecidable_from_boxes": dict(undecidable),
        "note": "bbox-only geometric rules against human predicates; no model involved",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
