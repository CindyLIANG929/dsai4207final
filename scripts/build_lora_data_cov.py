#!/usr/bin/env python3
"""Coverage-aware LoRA training set for the predicate axis.

The first version inherited `build_pairs`, which keeps only the 14 layout
predicates (LAYOUT_OF whitelist). The test set covers 20, so seven labels had no
training pairs and the adapter could only overwrite them.

This builder takes every relation in the 52-word vocabulary from the non-test
scenes, caps the head classes, and repeats the rare ones so each covered class has
at least ~20 effective examples. Classes with zero available pairs are reported,
not silently dropped.

    python scripts/build_lora_data_cov.py --cap 60 --min-eff 20

Writes data/lora_cov/{train,dev}.jsonl and prints a coverage table.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from scene import relation_axes as R  # noqa: E402
from vl_common import evidence_ab  # noqa: E402

OUT = ROOT / "data/lora_cov"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=60)
    ap.add_argument("--min-eff", type=int, default=20)
    ap.add_argument("--dev-frac", type=float, default=0.1)
    args = ap.parse_args()

    items, feats = R.build_predicate_items()
    scenes = {s["scene_id"]: s for s in feats["scenes"]}
    vocab = set(R.vocabulary(feats))
    test_scenes = {i["scene_id"] for i in items}
    test_labels = Counter(i["gold_specific"] for i in items)

    # 1) 所有 pair（非测试场景，52 词表内）
    #    同一对物体常有多个关系（"on" + "lying on"）。取"最具体"的那个——
    #    也就是全局最罕见的谓词——否则稀有类永远被 "on" 吞掉。
    global_cnt = Counter()
    for scene in scenes.values():
        for rel in (scene.get("relations") or []):
            if rel["predicate"] in vocab:
                global_cnt[rel["predicate"]] += 1

    per_pair: dict[tuple, list[str]] = defaultdict(list)
    for sid, scene in scenes.items():
        if sid in test_scenes:
            continue
        for rel in (scene.get("relations") or []):
            pred = rel["predicate"]
            if pred not in vocab:
                continue
            if rel["subject_id"] not in scene["objects"] or rel["object_id"] not in scene["objects"]:
                continue
            per_pair[(sid, rel["subject_id"], rel["object_id"])].append(pred)

    by_label: dict[str, list[dict]] = defaultdict(list)
    for (sid, a, b), preds in per_pair.items():
        pred = min(preds, key=lambda w: (global_cnt[w], w))
        by_label[pred].append({"scene": sid, "a": a, "b": b, "label": pred})

    # 2) 头部封顶、尾部重复到 min-eff；场景轮转，避免同一张图塞太多 pair
    chosen = []
    for label, rows in by_label.items():
        rows.sort(key=lambda r: r["scene"])
        cap = min(len(rows), args.cap)
        base = rows[:cap]
        if len(base) < args.min_eff:
            reps = min(4, math.ceil(args.min_eff / max(1, len(base))))
            base = base * reps
        chosen.extend(base)

    # 3) 按场景切 dev；稀有类的场景一律留在 train，否则 1-4 对的类会被 dev 吃空
    rare_scenes = {r["scene"] for label, rows in by_label.items() if len(rows) < args.min_eff for r in rows}
    pool = sorted({r["scene"] for r in chosen} - rare_scenes)
    dev_scenes = pool[:: int(1 / args.dev_frac)][:15]
    dev = [r for r in chosen if r["scene"] in dev_scenes]
    train = [r for r in chosen if r["scene"] not in dev_scenes]

    OUT.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("dev", dev)):
        with (OUT / f"{name}.jsonl").open("w", encoding="utf-8") as fh:
            for i, r in enumerate(part):
                scene = scenes[r["scene"]]
                item = {"subject": r["a"], "object": r["b"],
                        "subject_label": scene["objects"][r["a"]]["label"],
                        "object_label": scene["objects"][r["b"]]["label"]}
                prompt = R.prompt_specific(item, evidence_ab(scene, item), sorted(vocab))
                fh.write(json.dumps({
                    "item_id": f'{r["scene"]}__{r["a"]}__{r["b"]}__{i}',
                    "scene_id": r["scene"], "image": scene["image_path"], "prompt": prompt,
                    "gold": r["label"], "target": json.dumps({"predicate": r["label"]}),
                }, ensure_ascii=False) + "\n")
        print(f"{name}: {len(part)} pairs, {len({r['scene'] for r in part})} scenes")

    print("\n覆盖表（训练集）")
    have = Counter(r["label"] for r in train)
    for w in sorted(test_labels, key=lambda x: (have.get(x, 0), x)):
        print(f"  {w:16s} test={test_labels[w]:3d}  train={have.get(w, 0):3d}"
              + ("   ← 无训练样本" if have.get(w, 0) == 0 else ""))
    print(f"\n缺失类: {[w for w in test_labels if have.get(w, 0) == 0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
