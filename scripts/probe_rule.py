#!/usr/bin/env python3
"""Is the rule weak, or is the label unrecoverable from boxes?

Two tests on the same 400-scene set:

1. geometry ceiling -- a k-NN over box features, trained and tested on disjoint
   scenes. This is roughly "the best any box-only rule could do with these
   cues". If it sits near the hand-written rule, the rule is not the problem.
2. near-duplicate pairs -- pairs whose box configuration is almost identical
   but whose gold predicates differ. Those are the cases no coordinate
   comparison can separate, by construction.

    python scripts/probe_rule.py
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys_path = ROOT / "src"
import sys

sys.path.insert(0, str(sys_path))

from scene import stage1  # noqa: E402

FEATURES = ROOT / "data/psg400/features.json"


def pair_features(scene, subject, obj):
    s, o = scene["objects"][subject], scene["objects"][obj]
    sb, ob = s["bbox"], o["bbox"]
    sc, oc = s["centroid"], o["centroid"]
    ws, hs = max(1.0, sb[2] - sb[0]), max(1.0, sb[3] - sb[1])
    wo, ho = max(1.0, ob[2] - ob[0]), max(1.0, ob[3] - ob[1])
    inter_x = max(0.0, min(sb[2], ob[2]) - max(sb[0], ob[0]))
    inter_y = max(0.0, min(sb[3], ob[3]) - max(sb[1], ob[1]))
    gap = max(sb[0] - ob[2], ob[0] - sb[2], sb[1] - ob[3], ob[1] - sb[3], 0.0)
    inside = 1.0 if (ob[0] < sc[0] < ob[2] and ob[1] < sc[1] < ob[3]) else 0.0
    return [
        (sc[0] - oc[0]) / ws,
        (sc[1] - oc[1]) / ho,
        inter_x / min(ws, wo),
        inter_y / min(hs, ho),
        (sb[3] - ob[1]) / ho,          # support cue: subject bottom vs object top
        gap / max(ws, hs),
        float(np.log(s["area"] / max(1.0, o["area"]))),
        inside,
        ws / hs,
        wo / ho,
    ]


def main() -> int:
    scenes = json.loads(FEATURES.read_text(encoding="utf-8"))["scenes"]
    scenes = sorted(scenes, key=lambda s: s["scene_id"])
    split = int(len(scenes) * 0.8)
    train_scenes, test_scenes = scenes[:split], scenes[split:]

    def collect(group):
        rows = []
        for scene in group:
            for rel in scene["relations"]:
                if rel["subject_id"] not in scene["objects"] or rel["object_id"] not in scene["objects"]:
                    continue
                gold = stage1.COARSE.get(rel["predicate"], "other")
                rows.append((pair_features(scene, rel["subject_id"], rel["object_id"]), gold, rel, scene,
                             rel["subject_id"], rel["object_id"]))
        return rows

    train, test = collect(train_scenes), collect(test_scenes)
    X = np.asarray([r[0] for r in train], dtype=float)
    y = [r[1] for r in train]
    mu, sigma = X.mean(0), X.std(0) + 1e-9
    Xn = (X - mu) / sigma
    Xt = (np.asarray([r[0] for r in test], dtype=float) - mu) / sigma

    # k-NN: the empirical ceiling of a box-only decision rule
    dist = ((Xt[:, None, :] - Xn[None, :, :]) ** 2).sum(-1)
    k = 15
    nn = np.argsort(dist, axis=1)[:, :k]
    preds = []
    for row in nn:
        votes = Counter(y[i] for i in row)
        preds.append(votes.most_common(1)[0][0])
    acc = sum(p == r[1] for p, r in zip(preds, test)) / len(test)

    majority = Counter(y).most_common(1)[0][0]
    base = sum(1 for r in test if r[1] == majority) / len(test)

    rule_acc = sum(stage1.rule_coarse(r[3], r[4], r[5]) == r[1] for r in test) / len(test)

    print(f"train relations {len(train)}  test relations {len(test)}")
    print(f"majority-class baseline      {base:.3f}  (always '{majority}')")
    print(f"hand-written rule            {rule_acc:.3f}")
    print(f"k-NN over box features (k={k}) {acc:.3f}")
    print(f"gold distribution (test)     {dict(Counter(r[1] for r in test))}")

    # near-duplicate pairs with different labels
    Xtr = np.asarray([r[0] for r in train], dtype=float)
    print("\nnear-duplicate box configurations with different gold labels:")
    shown = 0
    for i in range(len(test)):
        for j in range(i + 1, len(test)):
            if test[i][1] == test[j][1]:
                continue
            d = np.abs(Xt[i] - Xt[j]).sum()
            if d < 0.35:
                a, b = test[i], test[j]
                print(f"  dist={d:.2f}  {a[2]['predicate']:12s} vs {b[2]['predicate']:12s}"
                      f"  | {a[2]['subject_id']} vs {a[2]['object_id']}")
                shown += 1
                break
        if shown >= 6:
            break

    out = {"train": len(train), "test": len(test), "majority_baseline": round(base, 4),
           "hand_rule": round(rule_acc, 4), "knn": round(acc, 4), "k": k}
    (ROOT / "results/stage1/rule_probe.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                         encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
