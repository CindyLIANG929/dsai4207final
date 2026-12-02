#!/usr/bin/env python3
"""Signal check before any fine-tuning: can a linear model read the predicate off
CLIP features + geometry + object labels?

Why this before LoRA: if a linear probe on frozen features cannot separate the 20
predicates, no amount of adapter training will invent the missing signal -- the
label would have to come from world knowledge the image does not contain. If it
can, the gap between the probe and the LLM (43.8%) is the headroom that tuning
could recover.

Protocol:
    train   every annotated spatial pair whose scene is NOT in the 260-item test set
    test    exactly the 260 items the LLM was scored on
    split   by scene, never by pair (same-scene pairs are too similar)

Ablations: clip only / geometry only / labels only / all three.

    python scripts/probe_clip_linear.py            # builds the crop cache once
    python scripts/probe_clip_linear.py --rebuild  # re-embed

Writes results/linear_probe/{embeddings.npz,report.json}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import relation_axes as R  # noqa: E402
from scene.stage1 import LAYOUT_OF  # noqa: E402

OUT = ROOT / "results/linear_probe"
DATA = ROOT / "data/psg400"
CACHE = OUT / "embeddings.npz"


def objs_of(scene: dict) -> dict:
    o = scene["objects"]
    return o if isinstance(o, dict) else {x["id"]: x for x in o}


def pair_crop(image, a_bbox, b_bbox, pad: float = 0.08):
    x1 = min(a_bbox[0], b_bbox[0]); y1 = min(a_bbox[1], b_bbox[1])
    x2 = max(a_bbox[2], b_bbox[2]); y2 = max(a_bbox[3], b_bbox[3])
    w, h = x2 - x1, y2 - y1
    x1 -= pad * w; y1 -= pad * h; x2 += pad * w; y2 += pad * h
    W, H = image.size
    box = (max(0, int(x1)), max(0, int(y1)), min(W, int(x2)), min(H, int(y2)))
    return image.crop(box)


def centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def geom(scene: dict, a: dict, b: dict) -> list[float]:
    ab, bb = a["bbox"], b["bbox"]
    ax, ay = centre(ab); bx, by = centre(bb)
    W, H = scene["width"], scene["height"]
    area_a = max(1.0, (ab[2] - ab[0]) * (ab[3] - ab[1]))
    area_b = max(1.0, (bb[2] - bb[0]) * (bb[3] - bb[1]))
    ix = max(0.0, min(ab[2], bb[2]) - max(ab[0], bb[0]))
    iy = max(0.0, min(ab[3], bb[3]) - max(ab[1], bb[1]))
    inter = ix * iy
    return [
        (ax - bx) / W, (ay - by) / H, abs(ax - bx) / W, abs(ay - by) / H,
        float(np.log(area_a / area_b)), inter / (area_a + area_b - inter + 1e-6),
        float(inter > 0), (ab[2] - ab[0]) / W, (ab[3] - ab[1]) / H,
        (bb[2] - bb[0]) / W, (bb[3] - bb[1]) / H,
        float((ab[2] - ab[0]) > (bb[2] - bb[0])),
    ]


def build_pairs(items: list[dict]):
    """Every spatial pair in the 400 scenes, one row per pair (first label wins)."""
    feats = json.loads((DATA / "features.json").read_text(encoding="utf-8"))
    scenes = {s["scene_id"]: s for s in feats["scenes"]}
    seen, rows = set(), []
    for sid, scene in scenes.items():
        objs = objs_of(scene)
        for rel in (scene.get("relations") or []):
            pred = rel["predicate"]
            if pred not in LAYOUT_OF:
                continue
            key = (sid, rel["subject_id"], rel["object_id"])
            if key in seen or rel["subject_id"] not in objs or rel["object_id"] not in objs:
                continue
            seen.add(key)
            a, b = objs[rel["subject_id"]], objs[rel["object_id"]]
            rows.append({"key": key, "scene": sid, "label": pred,
                         "geom": geom(scene, a, b),
                         "subj_label": a["label"], "obj_label": b["label"],
                         "a": rel["subject_id"], "b": rel["object_id"]})
    return rows, scenes, feats


def embed(rows: list[dict], scenes: dict, rebuild: bool) -> np.ndarray:
    OUT.mkdir(parents=True, exist_ok=True)
    if CACHE.exists() and not rebuild:
        z = np.load(CACHE, allow_pickle=True)
        if len(z["keys"]) == len(rows):
            return z["emb"]
    # 本机 ~/.cache/huggingface/token 是过期令牌，会让镜像返回 401；先关掉隐式令牌。
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    import torch
    from PIL import Image
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k")
    model.eval()
    images, cache = {}, {}
    out = []
    with torch.no_grad():
        batch = []
        for n, row in enumerate(rows, 1):
            sid = row["scene"]
            if sid not in images:
                images[sid] = Image.open(ROOT / scenes[sid]["image_path"]).convert("RGB")
            scene = scenes[sid]
            objs = objs_of(scene)
            crop = pair_crop(images[sid], objs[row["a"]]["bbox"], objs[row["b"]]["bbox"])
            batch.append(preprocess(crop))
            if len(batch) == 32 or n == len(rows):
                emb = model.encode_image(torch.stack(batch)).float()
                emb = emb / emb.norm(dim=-1, keepdim=True)
                out.append(emb.numpy())
                batch = []
            if n % 200 == 0:
                print(f"  embedded {n}/{len(rows)}")
    emb = np.concatenate(out)
    np.savez_compressed(CACHE, keys=np.array([r["key"] for r in rows], dtype=object), emb=emb)
    return emb


def evaluate(name: str, Xtr, ytr, Xte, yte, classes) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, f1_score

    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
    clf.fit(sc.transform(Xtr), ytr)
    pred = clf.predict(sc.transform(Xte))
    acc = accuracy_score(yte, pred)
    f1 = f1_score(yte, pred, average="macro", labels=list(classes), zero_division=0)
    per = {c: [int((pred[yte == c] == c).sum()), int((yte == c).sum())] for c in classes}
    print(f"{name:22s} acc {acc * 100:5.1f}%  macro-F1 {f1:.3f}")
    return {"accuracy": acc, "macro_f1": f1,
            "per_class": {k: {"hit": v[0], "n": v[1]} for k, v in per.items()}}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()

    items, _ = R.build_predicate_items()
    rows, scenes, feats = build_pairs(items)
    labels = [r["label"] for r in rows]
    classes = sorted(set(labels))
    print(f"pairs {len(rows)} · classes {len(classes)} · scenes {len(scenes)}")

    emb = embed(rows, scenes, args.rebuild)

    subj_vocab = sorted({r["subj_label"] for r in rows})
    obj_vocab = sorted({r["obj_label"] for r in rows})

    def onehot(v, vocab):
        x = np.zeros(len(vocab), dtype=np.float32)
        if v in vocab:
            x[vocab.index(v)] = 1.0
        return x

    G = np.array([r["geom"] for r in rows], dtype=np.float32)
    S = np.array([onehot(r["subj_label"], subj_vocab) for r in rows], dtype=np.float32)
    O = np.array([onehot(r["obj_label"], obj_vocab) for r in rows], dtype=np.float32)
    y = np.array(labels)

    # 测试集 = LLM 评过的 260 题（按 scene+subject+object 对齐）
    # 金标准用题集里的 gold_specific：同一对可能有多条官方标注，build_pairs 取首条，
    # 与题集未必一致；评测必须以题集为准，否则差几个点会被误读成模型差异。
    gold_of = {(i["scene_id"], i["subject"], i["object"]): i["gold_specific"] for i in items}
    test_keys = set(gold_of)
    te_idx = [n for n, r in enumerate(rows) if r["key"] in test_keys]
    tr_idx = [n for n, r in enumerate(rows) if r["scene"] not in {k[0] for k in test_keys}]
    y_te = np.array([gold_of[rows[n]["key"]] for n in te_idx])
    print(f"train {len(tr_idx)} · test {len(te_idx)} · "
          f"label diff vs first-relation {sum(1 for n in te_idx if rows[n]['label'] != gold_of[rows[n]['key']])}")
    y[te_idx] = y_te

    blocks = {"clip": emb, "geom": G, "labels": np.hstack([S, O]),
              "clip+geom": np.hstack([emb, G]),
              "clip+geom+labels": np.hstack([emb, G, S, O]),
              "geom+labels": np.hstack([G, S, O])}
    report = {"pairs": len(rows), "classes": len(classes),
              "train": len(tr_idx), "test": len(te_idx),
              "majority_baseline": Counter(y[te_idx]).most_common(1)[0][1] / len(te_idx)}
    print(f"constant baseline {report['majority_baseline'] * 100:.1f}%")
    for name, X in blocks.items():
        report[name] = evaluate(name, X[tr_idx], y[tr_idx], X[te_idx], y[te_idx], classes)

    # 训练集只有 1,025 条（测试场景被整场景排除），可能只是数据不够。
    # 用 5 折「按场景分组」的交叉验证估计一下「数据更多时线性读到什么程度」。
    from sklearn.model_selection import GroupKFold
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, f1_score
    X = blocks["clip+geom+labels"]
    groups = np.array([r["scene"] for r in rows])
    gkf = GroupKFold(n_splits=5)
    accs, f1s = [], []
    for tr, va in gkf.split(X, y, groups):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")
        clf.fit(sc.transform(X[tr]), y[tr])
        pred = clf.predict(sc.transform(X[va]))
        accs.append(accuracy_score(y[va], pred))
        f1s.append(f1_score(y[va], pred, average="macro", zero_division=0))
    report["group_cv_accuracy"] = float(np.mean(accs))
    report["group_cv_macro_f1"] = float(np.mean(f1s))
    print(f"{'5-fold group CV':22s} acc {np.mean(accs) * 100:5.1f}%  "
          f"macro-F1 {np.mean(f1s):.3f}  "
          f"(folds {' '.join(f'{a * 100:.1f}' for a in accs)})")

    # 非线性对照：如果 MLP 明显高于线性，说明冻结表征里还有线性之外的空间，
    # 微调（改表示）才有大余地；如果持平，说明信号基本是线性的。
    from sklearn.neural_network import MLPClassifier
    macc, mf1 = [], []
    for tr, va in gkf.split(X, y, groups):
        sc = StandardScaler().fit(X[tr])
        mlp = MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-3, max_iter=400,
                            early_stopping=True, random_state=4207)
        mlp.fit(sc.transform(X[tr]), y[tr])
        pred = mlp.predict(sc.transform(X[va]))
        macc.append(accuracy_score(y[va], pred))
        mf1.append(f1_score(y[va], pred, average="macro", zero_division=0))
    report["mlp_group_cv_accuracy"] = float(np.mean(macc))
    report["mlp_group_cv_macro_f1"] = float(np.mean(mf1))
    print(f"{'5-fold group CV (MLP)':22s} acc {np.mean(macc) * 100:5.1f}%  "
          f"macro-F1 {np.mean(mf1):.3f}")

    report["llm_zero_shot"] = 0.438
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", (OUT / "report.json").relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
