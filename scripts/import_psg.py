#!/usr/bin/env python3
"""Import the processed PSG scenes into this project as a self-contained dataset.

Input: a `scenes.jsonl` produced by the sibling project (one row per scene, with
`provenance.mask_path` / `provenance.image_path` pointing at PNG/JPG files).

Output:
    data/scenes.jsonl        same schema, paths rewritten to data/images|masks
    data/images/*.jpg
    data/masks/*.png
    data/manifest.json       source hashes and counts

Usage:
    python scripts/import_psg.py --source /path/to/sibling/project
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    # no default: the upstream checkout lives outside this repository, and a
    # hard-coded absolute path is what made the build unreproducible elsewhere
    ap.add_argument("--source", required=True, help="path to the sibling project that owns data/processed/scenes.jsonl")
    args = ap.parse_args()
    source = Path(args.source)
    scenes_path = source / "data/processed/scenes.jsonl"
    if not scenes_path.exists():
        raise SystemExit(f"missing {scenes_path}")

    (ROOT / "data/images").mkdir(parents=True, exist_ok=True)
    (ROOT / "data/masks").mkdir(parents=True, exist_ok=True)

    rows, copied = [], set()
    for line in scenes_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        scene = json.loads(line)
        prov = scene["provenance"]
        mask_src = source / prov["mask_path"]
        image_src = source / prov["image_path"]
        for src, folder, suffix in ((mask_src, "masks", ".png"), (image_src, "images", image_src.suffix)):
            dst = ROOT / "data" / folder / (scene["scene_id"] + suffix)
            if not dst.exists():
                shutil.copy2(src, dst)
            copied.add(dst.name)
            if folder == "masks":
                prov["mask_path"] = f"data/masks/{dst.name}"
            else:
                prov["image_path"] = f"data/images/{dst.name}"
        rows.append(scene)

    (ROOT / "data/scenes.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )
    masks = sorted((ROOT / "data/masks").glob("*.png"))
    manifest = {
        "source_project": str(source),
        "source_file": str(scenes_path),
        "source_file_sha256": sha256(scenes_path),
        "scenes": len(rows),
        "objects": sum(len(r["objects"]) for r in rows),
        "official_relations": sum(len(r.get("official_relations", [])) for r in rows),
        "masks": len(masks),
        "files_copied": len(copied),
        "upstream": {
            "dataset": "PSG (Panoptic Scene Graph Generation)",
            "mirror": "wliafe/PSG validation split = official test split",
            "paper": "https://arxiv.org/abs/2207.11247",
        },
    }
    (ROOT / "data/manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
