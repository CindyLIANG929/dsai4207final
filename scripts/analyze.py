#!/usr/bin/env python3
"""Second-order analysis: did the model answer from the representation it was given?

Two models can reach the same accuracy for opposite reasons. This script
separates them on the items where the representation's best possible answer is
*wrong* (oracle != gold):

    faithful   the model reproduced the representation's answer  -> it read the input
    transcended the model produced the pixel-correct answer        -> it used outside knowledge
    other      neither

On a `fill` item under `bbox`, the representation implies 1.0 (a box is fully
occupied by definition) while the pixel truth might be 0.63. A model that
answers 0.63 did not read the boxes -- it guessed from the image or the prior.
That is a faithfulness failure, not a win, and it is invisible in plain accuracy.

Output: results/analysis/analysis.json
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "results/predictions"
OUT = ROOT / "results/analysis/analysis.json"

FAMILIES = ["contact", "enclosure", "fill", "components", "area_compare",
            "box_overlap", "bbox_state", "occlusion"]


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def same(a, b, tol=0.05) -> bool:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= tol
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return all(same(x, y, 1.0) for x, y in zip(a, b))
    return a == b


def main() -> int:
    conditions = [p.stem for p in sorted(PRED.glob("*.jsonl")) if not p.stem.endswith("__oracle")]
    report = {"conditions": {}, "faithfulness": {}, "error_profile": {}}

    for condition in conditions:
        model_rows = {(r["item_id"]): r for r in read(PRED / f"{condition}.jsonl") if not r.get("error")}
        oracle_rows = {r["item_id"]: r for r in read(PRED / f"{condition}__oracle.jsonl") if not r.get("error")}

        # error profile per family. Correctness is decided first: on the
        # occlusion family abstaining *is* the correct answer, so counting
        # "answered unknown" as a separate outcome would hide 30 correct items.
        profile = defaultdict(Counter)
        for item_id, row in model_rows.items():
            family = row["family"]
            if row.get("parse_error") or row.get("error"):
                profile[family]["parse_error"] += 1
            elif row["correct"]:
                profile[family]["correct"] += 1
            elif row.get("value") == "unknown":
                profile[family]["abstain_wrong"] += 1
            else:
                profile[family]["wrong"] += 1
        report["error_profile"][condition] = {f: dict(c) for f, c in sorted(profile.items())}

        # faithfulness on representation-limited items (oracle wrong, model answered)
        faithful = defaultdict(Counter)
        for item_id, oracle_row in oracle_rows.items():
            if oracle_row["correct"]:
                continue  # representation can express it; nothing to test here
            model_row = model_rows.get(item_id)
            if not model_row or model_row.get("value") == "unknown" or model_row.get("error"):
                faithful[oracle_row["family"]]["abstained_or_missing"] += 1
                continue
            matches_oracle = same(model_row.get("value"), oracle_row.get("value"))
            matches_gold = same(model_row.get("value"), model_row["gold"])
            if matches_oracle:
                faithful[oracle_row["family"]]["faithful"] += 1
            elif matches_gold:
                faithful[oracle_row["family"]]["transcended"] += 1
            else:
                faithful[oracle_row["family"]]["neither"] += 1
        report["faithfulness"][condition] = {f: dict(c) for f, c in sorted(faithful.items())}

        # token efficiency
        rows = list(model_rows.values())
        tokens = [r.get("prompt_tokens") or 0 for r in rows]
        correct = sum(1 for r in rows if r["correct"])
        report["conditions"][condition] = {
            "n": len(rows),
            "correct": correct,
            "accuracy": round(correct / len(rows), 4) if rows else None,
            "mean_prompt_tokens": round(sum(tokens) / len(tokens), 1) if tokens else None,
            "tokens_per_correct": round(sum(tokens) / correct, 1) if correct else None,
            "abstain_rate": round(sum(1 for r in rows if r.get("value") == "unknown") / len(rows), 4) if rows else None,
        }

        # response bias on yes/no families: a constant answer scores 50% on a
        # balanced set, so the yes-rate is needed to interpret the accuracy.
        bias = {}
        for family in ("contact", "enclosure", "box_overlap"):
            group = [r for r in rows if r["family"] == family and r.get("value") in {"yes", "no"}]
            if not group:
                continue
            bias[family] = {
                "n": len(group),
                "yes_rate": round(sum(1 for r in group if r["value"] == "yes") / len(group), 4),
                "gold_yes_rate": round(sum(1 for r in group if r["gold"] is True) / len(group), 4),
            }
        report.setdefault("response_bias", {})[condition] = bias

        # prior collapse: on `fill`, 1.0 is the box-stereotype answer. A model
        # that answers 1.0 under the mask condition ignored the scanlines.
        fill_rows = [r for r in rows if r["family"] == "fill" and isinstance(r.get("value"), (int, float))]
        if fill_rows:
            at_one = sum(1 for r in fill_rows if abs(float(r["value"]) - 1.0) <= 0.02)
            report["conditions"][condition]["fill_at_one_rate"] = round(at_one / len(fill_rows), 4)

    totals = {}
    for condition, families in report["faithfulness"].items():
        agg = Counter()
        for counts in families.values():
            agg.update(counts)
        base = agg["faithful"] + agg["transcended"] + agg["neither"]
        totals[condition] = {
            "representation_limited_items": base,
            "faithful_rate": round(agg["faithful"] / base, 4) if base else None,
            "transcended_rate": round(agg["transcended"] / base, 4) if base else None,
            "neither_rate": round(agg["neither"] / base, 4) if base else None,
        }
    report["faithfulness_totals"] = totals
    report["prior_collapse"] = {
        condition: block.get("fill_at_one_rate") for condition, block in report["conditions"].items()
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"{'condition':9s} {'n':>4s} {'acc':>6s} {'tok':>7s} {'tok/ok':>8s} {'faithful':>9s} {'transc':>7s}")
    for condition, block in report["conditions"].items():
        total = totals.get(condition, {})
        print(f"{condition:9s} {block['n']:>4d} {str(block['accuracy']):>6s} "
              f"{block['mean_prompt_tokens']:>7} {str(block['tokens_per_correct']):>8} "
              f"{str(total.get('faithful_rate')):>9} {str(total.get('transcended_rate')):>7}")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
