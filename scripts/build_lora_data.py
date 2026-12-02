#!/usr/bin/env python3
"""Build LoRA training data for the predicate axis, matching the img_bbox condition.

Splits by scene: every scene that appears in the 260-item test set is excluded, so
the adapter has never seen a test pair (or its neighbours). From the remaining
scenes, 100 pairs are held out as dev for early stopping.

    python scripts/build_lora_data.py
    -> data/lora/{train,dev}.jsonl   (prompt + target + image path)

Target format is the same JSON the zero-shot runs were scored on, so a parse
failure is a failure in both settings.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from scene import relation_axes as R  # noqa: E402
from probe_clip_linear import build_pairs  # noqa: E402
from vl_common import evidence_ab  # noqa: E402

OUT = ROOT / "data/lora"


def main() -> int:
    items, feats = R.build_predicate_items()
    scenes = {s["scene_id"]: s for s in feats["scenes"]}
    vocab = R.vocabulary(feats)

    test_scenes = {i["scene_id"] for i in items}
    rows, _, _ = build_pairs(items)
    train_pool = [r for r in rows if r["scene"] not in test_scenes]

    # 按场景切 dev，避免同场景泄漏
    dev_scenes = sorted({r["scene"] for r in train_pool})[::7][:12]
    dev = [r for r in train_pool if r["scene"] in dev_scenes]
    train = [r for r in train_pool if r["scene"] not in dev_scenes]

    OUT.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", train), ("dev", dev)):
        path = OUT / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for r in part:
                scene = scenes[r["scene"]]
                item = {"subject": r["a"], "object": r["b"],
                        "subject_label": r["subj_label"], "object_label": r["obj_label"]}
                evidence = evidence_ab(scene, item)
                prompt = R.prompt_specific(item, evidence, vocab)
                fh.write(json.dumps({
                    "item_id": f'{r["scene"]}__{r["a"]}__{r["b"]}',
                    "scene_id": r["scene"],
                    "image": scene["image_path"],
                    "prompt": prompt,
                    "gold": r["label"],
                    "target": json.dumps({"predicate": r["label"]}, ensure_ascii=False),
                }, ensure_ascii=False) + "\n")
        print(f"{name}: {len(part)} pairs -> {path.relative_to(ROOT)}"
              f" ({len({r['scene'] for r in part})} scenes)")

    print(f"test: {len(items)} items from {len(test_scenes)} scenes (excluded)")
    print(f"vocab: {len(vocab)} predicates")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
