#!/usr/bin/env python3
"""Compare the 3B arm (R2 zero-shot / R3 LoRA) and place it next to the 9B row.

    python scripts/compare_lora.py

The only causal comparison is R2 -> R3 (same model, same evidence, only weights
differ). The 9B row is context: it saw the full object list at native resolution,
so the 3B arm is not an ablation of it.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from scene.stats import mcnemar_exact, wilson  # noqa: E402

LORA = ROOT / "results/lora"
NINE = ROOT / "results/relations_v2p/specific__img_bbox.jsonl"


def load(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        out[r["item_id"]] = r
    return out


def main() -> int:
    r2 = load(LORA / "r2_ab.jsonl")
    r3 = load(LORA / "r3_lora.jsonl")
    nine = {}
    for line in NINE.open(encoding="utf-8"):
        r = json.loads(line)
        if not r.get("error") and r.get("pred"):
            nine[r["item_id"]] = {"gold": r["gold_specific"], "pred": r["pred"]["predicate"]}

    def stat(d, name):
        if not d:
            return
        ok = [r for r in d.values() if r.get("pred")]
        hit = sum(1 for r in ok if r["pred"] == r["gold"])
        n = len(d)
        lo, hi = wilson(hit, n)
        print(f"{name:12s} n={n}  parsed={len(ok)} ({len(ok) / n * 100:.0f}%)  "
              f"acc={hit / n * 100:5.1f}%  [{lo * 100:.1f},{hi * 100:.1f}]")

    print("== 3B 这条线（紧凑证据：只给 A/B 两个框） ==")
    stat(r2, "R2 零样本")
    stat(r3, "R3 LoRA")

    if r2 and r3:
        shared = sorted(set(r2) & set(r3))
        only3 = sum(1 for i in shared if r3[i]["pred"] == r3[i]["gold"] and r2[i]["pred"] != r3[i]["gold"])
        only2 = sum(1 for i in shared if r2[i]["pred"] == r2[i]["gold"] and r3[i]["pred"] != r2[i]["gold"])
        print(f"\nR2 vs R3（配对 n={len(shared)}）：R3 独对 {only3} / R2 独对 {only2}，"
              f"McNemar p={mcnemar_exact(only3, only2):.4f}")

        per = defaultdict(lambda: [0, 0, 0])
        for i in shared:
            g = r3[i]["gold"]
            per[g][0] += 1
            per[g][1] += r2[i]["pred"] == g
            per[g][2] += r3[i]["pred"] == g
        print("\n逐谓词（只列变化 >=2 的）")
        rows = sorted(((c - b, g, n, b, c) for g, (n, b, c) in per.items()))
        for d, g, n, b, c in rows:
            if abs(d) >= 2:
                print(f"  {g:14s} n={n:2d}  R2 {b:2d} -> R3 {c:2d}  ({d:+d})")

    if r3 and nine:
        shared = sorted(set(r3) & set(nine))
        a = sum(1 for i in shared if r3[i]["pred"] == r3[i]["gold"])
        b = sum(1 for i in shared if nine[i]["pred"] == nine[i]["gold"])
        print(f"\n参考：9B 零样本（全物体、原图）在同一批 {len(shared)} 题上 {b} 题，"
              f"R3 {a} 题。输入不同，只能当参照，不是消融。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
