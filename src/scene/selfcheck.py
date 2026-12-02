"""A label-free self-check for spatial relations, and the deferral policy it buys.

The simple axis has an exact oracle, so a model that computes the comparison
should satisfy one invariant: swapping A and B must mirror the answer. `left`
becomes `right`, `above` becomes `under`, `overlap` stays. That invariant needs
no answer key, so it can be checked on unlabeled data -- which is the only
situation where you would actually need it.

If the model is reading, the two answers agree. If it is guessing, they need not.
This module measures whether that agreement predicts correctness, and turns it
into a policy: answer with the model when the two directions agree, hand the pair
to the geometric solver when they do not.

    python scripts/run_selfcheck.py
"""

from __future__ import annotations

import json
from pathlib import Path

from . import relation_axes as R

ROOT = Path(__file__).resolve().parents[2]
REL = ROOT / "results/relations"
OUT = ROOT / "results/relations/selfcheck.json"

MIRROR = {"left": "right", "right": "left", "above": "under", "under": "above", "overlap": "overlap"}
DIRECTIONAL = ["left", "right", "above", "under"]
AXIS = {"left": "x", "right": "x", "above": "y", "under": "y"}


def _rows(condition: str) -> dict[str, dict]:
    path = REL / f"simple__{condition}.jsonl"
    if not path.exists():
        return {}
    out = {}
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        if not row.get("error") and row.get("pred"):
            out[row["item_id"]] = row
    return out


def agreement(base: dict, swap: dict) -> tuple[int, int]:
    """How many defined directional fields mirror correctly, out of how many."""
    hit = total = 0
    for field in DIRECTIONAL:
        if base[field] is None:
            continue
        total += 1
        hit += int(bool(swap[field]) == (not bool(base[field])))
    hit += int(bool(swap["overlap"]) == bool(base["overlap"]))
    return hit, total + 1


def mechanism(condition: str = "bbox") -> dict:
    """Is the model comparing the two boxes, or reading absolute position?

    Two models of the same answer:

        relational  "A is left" means A's centre x is smaller than B's
        absolute    "A is left" means A sits in the left half of the photo

    They make different predictions. Swapping A and B leaves the absolute cue
    untouched, so an absolute reader gives the same answer both ways; a relational
    reader must mirror. And the answer should track the absolute cue better than
    the true relation. Both are measured here.
    """
    items, feats = R.build_items()
    scenes = {s["scene_id"]: s for s in feats["scenes"]}
    base, swap = _rows(condition), _rows(f"{condition}_swap")

    def centre(scene, oid):
        b = scene["objects"][oid]["bbox"]
        return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2

    out = {}
    for axis, field in (("x", "left"), ("y", "above")):
        table = {"both": 0, "mirror": 0, "neither": 0}
        rel_hit = abs_hit = n = 0
        for item in items:
            item_id = item["item_id"]
            if item_id not in base or f"{item_id}__swap" not in swap:
                continue
            if not item["defined"][axis]:
                continue
            first = bool(base[item_id]["pred"][field])
            second = bool(swap[f"{item_id}__swap"]["pred"][field])
            if first and second:
                table["both"] += 1
            elif not first and not second:
                table["neither"] += 1
            else:
                table["mirror"] += 1
            scene = scenes[item["scene_id"]]
            cx, cy = centre(scene, item["subject"])
            limit = scene["width"] if axis == "x" else scene["height"]
            absolute = (cx if axis == "x" else cy) < limit / 2
            truth = item["gold_simple"][field]
            rel_hit += int(first == truth)
            abs_hit += int(first == absolute)
            n += 1
        out[axis] = {
            "n": n,
            "both_true": table["both"],
            "both_false": table["neither"],
            "mirrored": table["mirror"],
            "antisymmetry_rate": round(table["mirror"] / n, 4) if n else None,
            "agrees_with_relation": round(rel_hit / n, 4) if n else None,
            "agrees_with_absolute": round(abs_hit / n, 4) if n else None,
        }
    return out


def analyse(condition: str = "bbox") -> dict:
    items, _ = R.build_items()
    defined = {i["item_id"]: i["defined"] for i in items}
    gold = {i["item_id"]: i["gold_simple"] for i in items}
    base = _rows(condition)
    swap = _rows(f"{condition}_swap")
    if not swap:
        raise SystemExit(f"no {condition}_swap rows; run scripts/run_relation_axes.py {condition}_swap")

    pairs = []
    for item_id, row in base.items():
        other = swap.get(f"{item_id}__swap")
        if not other or item_id not in gold:
            continue
        flags = defined.get(item_id, {"x": True, "y": True})
        if not (flags["x"] and flags["y"]):
            continue  # match the stage-1 denominator: only fully posed pairs
        fields = list(R.SIMPLE)
        hit, total = 0, 0
        for f in fields:
            hit += int(bool(row["pred"][f]) == gold[item_id][f])
            total += 1
        correct = hit == total
        a_hit, a_total = 0, 0
        for f in fields:
            a_total += 1
            a_hit += int(bool(other["pred"][f]) == (not bool(row["pred"][f])) if f != "overlap"
                         else bool(other["pred"][f]) == bool(row["pred"][f]))
        pairs.append({
            "item_id": item_id, "correct": correct,
            "agreement": a_hit, "agreement_max": a_total,
            "exact_mirror": a_hit == a_total,
            # the model's own abstention: both members of a complementary pair false
            "abstained": (not row["pred"]["above"] and not row["pred"]["under"])
                         or (not row["pred"]["left"] and not row["pred"]["right"]),
        })

    n = len(pairs)
    exact = [p for p in pairs if p["exact_mirror"]]
    loose = [p for p in pairs if not p["exact_mirror"]]
    acc_all = sum(p["correct"] for p in pairs) / n
    acc_exact = sum(p["correct"] for p in exact) / len(exact) if exact else None
    acc_loose = sum(p["correct"] for p in loose) / len(loose) if loose else None

    curve = []
    for k in range(0, 5):
        kept = [p for p in pairs if p["agreement"] >= k]
        if not kept:
            continue
        deferred = n - len(kept)
        earned = sum(p["correct"] for p in kept) + deferred  # deferred goes to the oracle
        rate = deferred / n
        curve.append({
            "min_agreement": k,
            "coverage": round(len(kept) / n, 4),
            "defer_rate": round(rate, 4),
            "accuracy": round(earned / n, 4),
            # what random deferral at the same rate would give, since the oracle is perfect
            "random_baseline": round((1 - rate) * acc_all + rate * 1.0, 4),
        })

    ab = [p for p in pairs if p["abstained"]]
    kept_acc = (sum(p["correct"] for p in pairs if not p["abstained"])
                / max(1, len([p for p in pairs if not p["abstained"]])))
    deferred_policy = (sum(p["correct"] for p in pairs if not p["abstained"]) + len(ab)) / n
    payload = {
        "condition": condition,
        "n_pairs": n,
        "accuracy": round(acc_all, 4),
        "exact_mirror_rate": round(len(exact) / n, 4),
        "accuracy_when_mirror": round(acc_exact, 4) if acc_exact is not None else None,
        "accuracy_when_not": round(acc_loose, 4) if acc_loose is not None else None,
        "n_not": len(loose),
        "abstain_rate": round(len(ab) / n, 4),
        "accuracy_when_abstained": round(sum(p["correct"] for p in ab) / len(ab), 4) if ab else None,
        "defer_on_abstain": {"coverage": round(1 - len(ab) / n, 4),
                             "model_accuracy_on_kept": round(kept_acc, 4),
                             "accuracy_after_defer": round(deferred_policy, 4)},
        "deferral_curve": curve,
        "mechanism": mechanism(condition),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nself-check on `{condition}` · {n} pairs (fully posed only)")
    print(f"  accuracy                 {acc_all * 100:5.1f}%")
    print(f"  all four fields mirror   {payload['exact_mirror_rate'] * 100:5.1f}%  "
          f"(n={len(exact)}; chance 6.25%)")
    if payload["accuracy_when_mirror"] is not None:
        print(f"  accuracy | mirror        {payload['accuracy_when_mirror'] * 100:5.1f}%  "
              f"(n={len(exact)})")
    print(f"  accuracy | not mirror    {(acc_loose or 0) * 100:5.1f}%  (n={len(loose)})")
    policy = payload["defer_on_abstain"]
    print(f"  abstain rate             {payload['abstain_rate'] * 100:5.1f}%  "
          f"acc {(payload['accuracy_when_abstained'] or 0) * 100:.1f}%")
    print(f"  defer on abstain         keep {policy['coverage'] * 100:.0f}%  "
          f"model {policy['model_accuracy_on_kept'] * 100:.1f}%  "
          f"after defer {policy['accuracy_after_defer'] * 100:.1f}%")
    print(f"\n  {'keep if agreement >=':>22s}{'coverage':>10s}{'defer':>8s}{'accuracy':>10s}{'random':>9s}")
    for row in curve:
        print(f"  {row['min_agreement']:>22d}{row['coverage'] * 100:>9.0f}%{row['defer_rate'] * 100:>7.0f}%"
              f"{row['accuracy'] * 100:>9.1f}%{row['random_baseline'] * 100:>8.1f}%")
    return payload


if __name__ == "__main__":
    import sys
    analyse(sys.argv[1] if len(sys.argv) > 1 else "bbox")
