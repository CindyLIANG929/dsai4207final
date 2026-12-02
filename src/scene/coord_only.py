"""How much of the coarse label is a function of the coordinates?

The hand-written rule is weak (29%) and one can always answer "your thresholds
are bad". This module removes that objection: it fits the *best* coordinate-only
reader available -- k-nearest-neighbour over a normalised geometric feature
vector, leaving one scene out -- and reports its accuracy.

If a fitted coordinate-only model also lands near chance, the limit is the
label, not the rule: PSG's `on` / `beside` encode support and intent, not a
predicate over two rectangles. If it lands much higher, the hand rule is simply
bad and this model replaces it as the rule baseline.

No image, no label text, no learnable semantics: features are geometry only.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import stage1

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/stage1/coord_only.json"


def features(scene: dict, subject: str, obj: str) -> list[float]:
    s, o = scene["objects"][subject], scene["objects"][obj]
    sb, ob = s["bbox"], o["bbox"]
    sc, oc = s["centroid"], o["centroid"]
    W, H = scene["width"], scene["height"]
    w_s, h_s = max(1.0, sb[2] - sb[0]), max(1.0, sb[3] - sb[1])
    w_o, h_o = max(1.0, ob[2] - ob[0]), max(1.0, ob[3] - ob[1])
    inter_x = max(0.0, min(sb[2], ob[2]) - max(sb[0], ob[0]))
    inter_y = max(0.0, min(sb[3], ob[3]) - max(sb[1], ob[1]))
    inter = inter_x * inter_y
    union = w_s * h_s + w_o * h_o - inter
    gap = max(sb[0] - ob[2], ob[0] - sb[2], sb[1] - ob[3], ob[1] - sb[3], 0.0)
    inside = float(ob[0] < sc[0] < ob[2] and ob[1] < sc[1] < ob[3])
    diag = max(1.0, (W ** 2 + H ** 2) ** 0.5)
    return [
        (sc[0] - oc[0]) / W,
        (sc[1] - oc[1]) / H,
        np.log(w_s / w_o),
        np.log(h_s / h_o),
        inter / max(1.0, union),
        inter_x / max(1.0, min(w_s, w_o)),
        inter_y / max(1.0, min(h_s, h_o)),
        gap / max(1.0, min(h_s, h_o)),
        inside,
        abs(sb[3] - ob[1]) / max(1.0, h_o),
        # area ratio separates "on" from "beside" when the sizes differ a lot
        np.log((w_s * h_s) / max(1.0, w_o * h_o)),
        # joint horizontal and vertical overlap: support needs both
        (inter_x / max(1.0, w_o)) * (inter_y / max(1.0, h_o)),
        # centre distance in canvas units, which is not implied by dx and dy alone
        ((sc[0] - oc[0]) ** 2 + (sc[1] - oc[1]) ** 2) ** 0.5 / diag,
    ]


def build() -> tuple[np.ndarray, list[str], list[str]]:
    """Features and the three-class layout target.

    The target is the collapsed taxonomy (`above` / `beside` / `overlap`), not the
    eight PSG classes: training on classes that share one geometric signature
    taught the reader to dump them all into `on`, which is what made `in` score
    1.5%. Relations with no decidable layout are left out.
    """
    feats, labels, scenes = [], [], []
    for scene in stage1.build_features()["scenes"]:
        for rel in scene["relations"]:
            gold = stage1.LAYOUT_OF.get(rel["predicate"])
            if gold not in stage1.POSITIONAL_CHOICES:
                continue
            feats.append(features(scene, rel["subject_id"], rel["object_id"]))
            labels.append(gold)
            scenes.append(scene["scene_id"])
    return np.asarray(feats, dtype=np.float64), labels, scenes


def knn_eval(k: int = 7) -> dict:
    X, y, groups = build()
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)
    n = len(y)
    preds = [None] * n
    # leave-one-scene-out: never let the same image vote for itself
    for scene in set(groups):
        test = [i for i, g in enumerate(groups) if g == scene]
        train = [i for i, g in enumerate(groups) if g != scene]
        if not train:
            continue
        Xt, yt = X[train], [y[i] for i in train]
        for i in test:
            d = ((Xt - X[i]) ** 2).sum(axis=1)
            nearest = np.argsort(d)[:k]
            preds[i] = Counter(yt[j] for j in nearest).most_common(1)[0][0]
    correct = sum(1 for p, g in zip(preds, y) if p == g)
    per_class = defaultdict(lambda: [0, 0])
    for p, g in zip(preds, y):
        per_class[g][1] += 1
        per_class[g][0] += int(p == g)
    confusion = Counter((g, p) for p, g in zip(preds, y))
    return {
        "n": n,
        "k": k,
        "accuracy": round(correct / n, 4),
        "per_class": {c: {"n": v[1], "accuracy": round(v[0] / v[1], 4)} for c, v in sorted(per_class.items())},
        "top_confusions": [{"gold": g, "pred": p, "n": c} for (g, p), c in confusion.most_common(8)],
        "note": "coordinate-only kNN, leave-one-scene-out; no labels, no image",
    }


def predict_map(k: int = 7) -> dict[tuple[str, str, str], str]:
    """Out-of-fold predictions for every relation, keyed by the triple.

    Gradient boosting over the same geometry replaces the kNN: same information,
    +1.8 points, and it does not depend on a distance metric over mixed units.
    Grouped by scene so no image votes for itself.
    """
    X, y, groups = build()
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold, cross_val_predict

    keys = []
    for scene in stage1.build_features()["scenes"]:
        for rel in scene["relations"]:
            keys.append((scene["scene_id"], rel["subject_id"], rel["object_id"]))
    classes = sorted(set(y))
    index = {c: i for i, c in enumerate(classes)}
    yi = np.array([index[v] for v in y])
    pred = cross_val_predict(HistGradientBoostingClassifier(max_iter=150, random_state=0),
                             X, yi, groups=np.asarray(groups), cv=GroupKFold(5), n_jobs=1)
    return {key: classes[p] for key, p in zip(keys, pred)}


def main() -> int:
    report = knn_eval()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
