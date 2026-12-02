#!/usr/bin/env python3
"""Paired comparison of representation conditions, with intervals.

The same pairs are asked under every condition, so a percentage next to a
percentage is not evidence: the intervals overlap and both numbers come from the
same items. For each condition against `bbox` this reports

    acc     with a Wilson 95% interval
    delta   with a paired bootstrap 95% interval (resampling pairs, not conditions)
    p       exact McNemar on the discordant pairs, Holm-corrected across conditions

    python scripts/compare_conditions.py                 # every condition vs bbox
    python scripts/compare_conditions.py crop bbox_diff  # a subset, still vs bbox

Writes results/relations_v2/paired.json (the folder the report and figures read).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import relation_axes as R  # noqa: E402
from scene.stats import bootstrap_delta, holm, mcnemar_exact, wilson  # noqa: E402

# Two folders by design: the position axis is balanced over layout classes, the
# predicate axis over predicates. Reading both from one folder would compare the
# 300-pair set against the 260-pair set and call the difference an effect.
REL = Path(os.environ.get("SCENE_REL_OUT") or ROOT / "results/relations_v2")
REL_P = Path(os.environ.get("SCENE_REL_P_OUT") or ROOT / "results/relations_v2p")
BASELINE = "bbox"


def folder(task: str) -> Path:
    return REL_P if task == "specific" else REL


def rows(task: str, condition: str) -> dict[str, dict]:
    path = folder(task) / f"{task}__{condition}.jsonl"
    if not path.exists():
        return {}
    out = {}
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        if row.get("error") or not row.get("pred"):
            continue
        out[row["item_id"]] = row          # later rows overwrite: reruns win
    return out


def score(task: str, condition: str, defined: dict) -> tuple[set[str], set[str]]:
    """(evaluated item ids, correctly answered item ids)."""
    seen, good = set(), set()
    for item_id, row in rows(task, condition).items():
        if task == "simple":
            flags = defined.get(item_id)
            if not flags or not (flags["x"] and flags["y"]):
                continue
            seen.add(item_id)
            if all(bool(row["pred"][f]) == row["gold_simple"][f] for f in R.SIMPLE):
                good.add(item_id)
        else:
            seen.add(item_id)
            if row["pred"].get("predicate") == row["gold_specific"]:
                good.add(item_id)
    return seen, good


def compare(task: str, conditions: list[str], defined: dict) -> list[dict]:
    base_seen, base_good = score(task, BASELINE, defined)
    out = []
    for c in conditions:
        seen, good = score(task, c, defined)
        shared = seen & base_seen
        n = len(shared)
        if not n:
            continue
        hit = len(good & shared)
        lo, hi = wilson(hit, n)
        pairs = [(i, i in good, i in base_good) for i in sorted(shared)]
        delta, dlo, dhi = bootstrap_delta(pairs)
        only_new = sum(1 for _, a, b in pairs if a and not b)
        only_base = sum(1 for _, a, b in pairs if b and not a)
        out.append({
            "condition": c, "n": n,
            # six decimals: rounding to 4 and then printing *100:.1f double-rounds
            # 114/260 to 43.9 while the report says 43.8
            "accuracy": round(hit / n, 6), "ci_low": round(lo, 6), "ci_high": round(hi, 6),
            "baseline": round(len(base_good & shared) / n, 6),
            "delta": round(delta, 6), "delta_low": round(dlo, 6), "delta_high": round(dhi, 6),
            "flip_to_right": only_new, "flip_to_wrong": only_base,
            "p": round(mcnemar_exact(only_new, only_base), 4),
        })
    adjusted = holm({r["condition"]: r["p"] for r in out})
    for r in out:
        r["p_holm"] = round(adjusted[r["condition"]], 4)
        r["significant_gain"] = bool(r["p_holm"] < 0.05 and r["delta"] > 0)
        r["significant_loss"] = bool(r["p_holm"] < 0.05 and r["delta"] < 0)
    return out


def fmt_ci(low: float, high: float) -> str:
    return f"[{low * 100:.0f},{high * 100:.0f}]"


def main() -> int:
    items, _ = R.build_items()
    defined = {i["item_id"]: i["defined"] for i in items}
    want = sys.argv[1:] or None

    payload = {}
    for task in ("specific", "simple"):
        pool = {p.stem.split("__")[1] for p in folder(task).glob(f"{task}__*.jsonl")}
        pool = {c for c in pool if not c.endswith(("_swap", "_clar")) and c != "labels"}
        pool.add(BASELINE)
        if want:
            pool = ({c for c in pool if c in want} | {BASELINE})
        result = compare(task, sorted(pool), defined)
        result.sort(key=lambda r: -r["accuracy"])
        payload[task] = result

        base_acc = next(r["accuracy"] for r in result if r["condition"] == BASELINE)
        print(f"\n{task} · n={result[0]['n']} · baseline `{BASELINE}` {base_acc * 100:.1f}%")
        header = f"  {'condition':12s}{'acc':>7s}{'95% CI':>10s}{'delta':>8s}{'95% CI':>12s}{'+':>4s}{'-':>4s}{'p':>8s}{'p_holm':>8s}"
        print(header)
        for r in result:
            mark = " *" if r["p_holm"] < 0.05 else ""
            print(f"  {r['condition']:12s}{r['accuracy'] * 100:>6.1f}%"
                  f"{fmt_ci(r['ci_low'], r['ci_high']):>10s}"
                  f"{r['delta'] * 100:>+7.1f}"
                  f"{fmt_ci(r['delta_low'], r['delta_high']):>12s}"
                  f"{r['flip_to_right']:>4d}{r['flip_to_wrong']:>4d}"
                  f"{r['p']:>8.3f}{r['p_holm']:>8.3f}{mark}")

    (REL / "paired.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
