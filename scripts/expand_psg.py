#!/usr/bin/env python3
"""Extract a larger PSG subset from the parquet mirror, byte-for-byte.

The mirror stores JPEG/PNG bytes inline, so nothing is re-encoded: rows are
copied straight to disk. Kept as a separate dataset name so the earlier
40-scene results stay reproducible.

    python scripts/expand_psg.py --scenes 400 --name psg400
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parents[1]
PARQUET = Path(os.environ.get(
    "PSG_PARQUET",
    ROOT / "data/raw/psg_hf/validation-00000-of-00001.parquet",
))

# PSG predicates that describe layout. Everything else is an action, which no
# geometry can recover -- that gap is the point of the coarse/fine split.
SPATIAL = {"over", "in front of", "beside", "on", "in", "attached to", "hanging from",
           "painted on", "walking on", "running on", "standing on", "lying on", "sitting on",
           "flying over", "touching", "enclosing", "leaning on", "parked on", "driving on"}

COARSE = {
    "over": "above", "flying over": "above",
    "in front of": "front",
    "beside": "beside",
    "on": "on", "standing on": "on", "sitting on": "on", "lying on": "on",
    "walking on": "on", "running on": "on", "parked on": "on", "driving on": "on",
    "painted on": "on", "leaning on": "on", "attached to": "on", "hanging from": "on",
    "in": "in", "enclosing": "in",
    "touching": "touching",
}


def load_maps():
    readme = (PARQUET.parent / "README.md").read_text(encoding="utf-8")
    meta = yaml.safe_load(readme.split("---")[1])
    feats = {f["name"]: f for f in meta["dataset_info"]["features"]}
    labels = {int(k): v for k, v in feats["labels"]["list"]["class_label"]["names"].items()}
    preds = {int(k): v for k, v in feats["relations"]["struct"][2]["list"]["class_label"]["names"].items()}
    return labels, preds


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", type=int, default=400)
    ap.add_argument("--name", default="psg400")
    args = ap.parse_args()

    out = ROOT / "data" / args.name
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    labels, preds = load_maps()

    parquet = pq.ParquetFile(PARQUET)
    rows, stats = [], Counter()
    for batch in parquet.iter_batches(batch_size=64):
        for row in batch.to_pylist():
            if len(rows) >= args.scenes:
                break
            scene_id = f"psg_{row['id']}"
            img_path = out / "images" / f"{scene_id}.jpg"
            msk_path = out / "masks" / f"{scene_id}.png"
            if not img_path.exists():
                img_path.write_bytes(row["image"]["bytes"])
            if not msk_path.exists():
                msk_path.write_bytes(row["panoptic_mask"]["bytes"])

            counters, objects = Counter(), []
            for index, box in enumerate(row["boxes"]):
                name = labels[int(row["labels"][index])]
                counters[name] += 1
                objects.append({
                    "id": f"{name.replace(' ', '_').replace('-', '_')}_{counters[name]}",
                    "index": index,
                    "label": name,
                    "bbox": [float(v) for v in box],
                    "segment_id": int(row["segments"]["id"][index]),
                    "mask_area": int(row["segments"]["area"][index]),
                    "isthing": bool(row["segments"]["isthing"][index]),
                })

            relations = []
            for i, pred_id in enumerate(row["relations"]["predicate"]):
                s_idx = int(row["relations"]["subject_index"][i])
                o_idx = int(row["relations"]["object_index"][i])
                name = preds[int(pred_id)]
                if s_idx >= len(objects) or o_idx >= len(objects):
                    continue
                relations.append({
                    "subject_id": objects[s_idx]["id"],
                    "predicate": name,
                    "object_id": objects[o_idx]["id"],
                })
                stats["spatial" if name in SPATIAL else "action"] += 1

            rows.append({
                "scene_id": scene_id,
                "width": int(row["width"]),
                "height": int(row["height"]),
                "objects": objects,
                "official_relations": relations,
                "provenance": {
                    "image_path": str(img_path.relative_to(ROOT)).replace("\\", "/"),
                    "mask_path": str(msk_path.relative_to(ROOT)).replace("\\", "/"),
                    "source": "wliafe/PSG validation split (= official test split)",
                },
            })
        if len(rows) >= args.scenes:
            break

    scenes_path = out / "scenes.jsonl"
    scenes_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    manifest = {
        "name": args.name,
        "scenes": len(rows),
        "objects": sum(len(r["objects"]) for r in rows),
        "relations": sum(len(r["official_relations"]) for r in rows),
        "spatial_relations": stats["spatial"],
        "action_relations": stats["action"],
        "scenes_file": str(scenes_path.relative_to(ROOT)).replace("\\", "/"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
