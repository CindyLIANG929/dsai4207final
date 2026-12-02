#!/usr/bin/env python3
"""Re-score the predicate axis the way PSG-style benchmarks do.

The old scoring treated each pair as a single-label question, which is stricter than
PSG itself: the dataset annotates several predicates per pair ("on" and "standing on"),
and the official triplet-recall protocol counts a prediction correct if it matches any
annotated triplet. Three numbers, all on the same predictions (no re-running):

    strict     predicted == the one label we kept  (what the report used)
    any-of     predicted is in the pair's annotated set  (PSG-style hit)
    set F1     precision/recall over the annotated set (multi-label)

Plus macro-recall mR, the average of per-predicate recall -- the metric PSG papers use
precisely because class frequencies are so skewed.

    python scripts/score_relaxed.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import relation_axes as R, stage1  # noqa: E402
from scene.data import load_scenes  # noqa: E402
from scene.stats import mcnemar_exact, wilson  # noqa: E402

REL_P = ROOT / "results/relations_v2p"
OUT = ROOT / "results/relations_v2p/relaxed_score.json"


def gold_sets(items: list[dict], spatial_only: bool = False) -> dict[str, set[str]]:
    """The annotated predicate set for each pair.

    `spatial_only=False` is PSG's own protocol: any annotated triplet counts, so
    an action label the pair really carries ("looking at") is a hit even though it
    is not a layout. Filtering to the spatial vocabulary is the stricter variant
    the first version used; it hides the 13 pairs that carry an action as well.
    """
    scenes = {s["scene_id"]: s for s in load_scenes(stage1.DATASET / "scenes.jsonl")}
    out = {}
    for item in items:
        scene = scenes[item["scene_id"]]
        valid = {rel["predicate"] for rel in (scene.get("official_relations") or [])
                 if (not spatial_only or rel["predicate"] in stage1.LAYOUT_OF)
                 and rel["subject_id"] == item["subject"] and rel["object_id"] == item["object"]}
        out[item["item_id"]] = valid or {item["gold_specific"]}
    return out


def load_preds(condition: str) -> dict[str, str]:
    path = REL_P / f"specific__{condition}.jsonl"
    out = {}
    if not path.exists():
        return out
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        if row.get("error") or not row.get("pred"):
            continue
        out[row["item_id"]] = row["pred"]["predicate"]
    return out


def score(preds: dict[str, str], sets: dict[str, set[str]], primary: dict[str, str]) -> dict:
    ids = [i for i in preds if i in sets]
    strict = sum(1 for i in ids if preds[i] == primary[i])
    relaxed = sum(1 for i in ids if preds[i] in sets[i])

    # multi-label precision / recall over the annotated set
    tp = sum(1 for i in ids if preds[i] in sets[i])
    precision = tp / len(ids) if ids else 0.0          # one prediction per pair
    recall = sum(len({preds[i]} & sets[i]) / len(sets[i]) for i in ids) / len(ids) if ids else 0.0
    f1_micro = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    # per-predicate recall (mR) and macro F1, counted on the annotated sets
    hit = defaultdict(int)
    total = defaultdict(int)
    for i in ids:
        for g in sets[i]:
            total[g] += 1
            if preds[i] == g:
                hit[g] += 1
    mr = sum(hit[g] / total[g] for g in total) / len(total) if total else 0.0

    return {"n": len(ids), "strict": strict / len(ids), "relaxed": relaxed / len(ids),
            "precision": precision, "recall": recall, "f1": f1_micro, "mR": mr,
            "strict_hits": strict, "relaxed_hits": relaxed}


def baseline(sets: dict[str, set[str]], primary: dict[str, str], rule: str) -> tuple[str, float]:
    """Best constant answer: the predicate that covers the most pairs."""
    cover = defaultdict(int)
    for item_id, valid in sets.items():
        for g in valid:
            cover[g] += 1
    best = max(cover, key=cover.get)
    if rule == "strict":
        acc = sum(1 for i in sets if primary[i] == best) / len(sets)
    else:
        acc = cover[best] / len(sets)
    return best, acc


def main() -> int:
    items, _ = R.build_predicate_items()
    sets = gold_sets(items)                       # PSG protocol: any annotated label
    sets_sp = gold_sets(items, spatial_only=True)  # layout-only variant
    primary = {i["item_id"]: i["gold_specific"] for i in items}
    multi = sum(1 for v in sets.values() if len(v) > 1)
    multi_sp = sum(1 for v in sets_sp.values() if len(v) > 1)

    report = {"items": len(items), "multi_label_pairs": multi,
              "multi_label_pairs_spatial": multi_sp,
              "mean_set_size": sum(len(v) for v in sets.values()) / len(sets)}
    print(f"items {len(items)} · multi-label pairs {multi} "
          f"({multi / len(items) * 100:.1f}%) · spatial-only {multi_sp} · mean set size "
          f"{report['mean_set_size']:.2f}")

    for rule in ("strict", "relaxed"):
        label, acc = baseline(sets, primary, rule)
        report[f"baseline_{rule}"] = {"label": label, "accuracy": acc}
        print(f"baseline({rule}): always '{label}' -> {acc * 100:.1f}%")

    preds = {c: load_preds(c) for c in ("bbox", "img_bbox")}
    for condition, p in preds.items():
        if not p:
            continue
        s = score(p, sets, primary)
        lo, hi = wilson(s["relaxed_hits"], s["n"])
        report[condition] = s
        s_sp = score(p, sets_sp, primary)
        report[f"{condition}_spatial"] = s_sp
        print(f"{condition:9s} n={s['n']}  strict {s['strict'] * 100:5.1f}%  "
              f"any-of {s['relaxed'] * 100:5.1f}% [{lo * 100:.0f},{hi * 100:.0f}]  "
              f"(spatial-only {s_sp['relaxed'] * 100:5.1f}%)  "
              f"set-F1 {s['f1']:.3f}  mR {s['mR']:.3f}")

    if all(preds.get(c) for c in ("bbox", "img_bbox")):
        shared = [i for i in preds["bbox"] if i in preds["img_bbox"] and i in sets]
        for rule in ("strict", "relaxed"):
            ok = (lambda i, c: preds[c][i] == primary[i]) if rule == "strict" \
                else (lambda i, c: preds[c][i] in sets[i])
            a = sum(1 for i in shared if ok(i, "img_bbox") and not ok(i, "bbox"))
            b = sum(1 for i in shared if ok(i, "bbox") and not ok(i, "img_bbox"))
            report[f"mcnemar_{rule}"] = {"img_only": a, "bbox_only": b,
                                          "p": mcnemar_exact(a, b)}
            print(f"{rule:8s} paired: img-only {a} / bbox-only {b}  p={mcnemar_exact(a, b):.4f}")

    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
