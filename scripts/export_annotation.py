#!/usr/bin/env python3
"""Export the bbox-vs-mask disagreement set for human adjudication.

Geometry alone cannot decide who is right: a box can touch another box while
the objects do not touch, and the official annotation is sparse. So the only
way to turn "bbox over-claims contact" into a number is to look at the crops.

Output:
    results/annotation/queue.csv     one row per pair, `label` left empty
    results/annotation/crops/*.jpg   union crop with both boxes drawn
    results/annotation/sheet.html    contact sheet for fast review

Label values to fill in: yes / no / unsure.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]

import sys
sys.path.insert(0, str(ROOT / "src"))

from scene.data import load_features, load_scenes  # noqa: E402
from scene.geom import decode_segment_map, encloses, touching  # noqa: E402

OUT = ROOT / "results/annotation"
CONTACT_TOL = 4


def gap(a, b) -> float:
    dx = max(b[0] - a[2], a[0] - b[2], 0.0)
    dy = max(b[1] - a[3], a[1] - b[3], 0.0)
    return (dx * dx + dy * dy) ** 0.5


def contains(outer, inner) -> bool:
    return inner[0] >= outer[0] - 1 and inner[1] >= outer[1] - 1 and inner[2] <= outer[2] + 1 and inner[3] <= outer[3] + 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-scene", type=int, default=12)
    ap.add_argument("--no-crops", action="store_true")
    args = ap.parse_args()

    features = {s["scene_id"]: s for s in load_features()["scenes"]}
    raw = {s["scene_id"]: s for s in load_scenes()}
    (OUT / "crops").mkdir(parents=True, exist_ok=True)

    rows = []
    for scene_id, scene in features.items():
        source = raw[scene_id]
        shapes = {}
        if not args.no_crops:
            seg = decode_segment_map(ROOT / source["provenance"]["mask_path"])
            image = Image.open(ROOT / source["provenance"]["image_path"]).convert("RGB")
        count = 0
        for key, block in scene["pairs"].items():
            if count >= args.per_scene:
                break
            a, b = key.split("|")
            oa, ob = scene["objects"][a], scene["objects"][b]
            checks = []
            if gap(oa["bbox"], ob["bbox"]) <= CONTACT_TOL and not block["touch"]:
                checks.append(("contact", "yes", "no"))
            if contains(oa["bbox"], ob["bbox"]) and not block["a_encloses_b"]:
                checks.append(("enclosure", "yes", "no"))
            for relation, bbox_says, mask_says in checks:
                annotation_id = f"{scene_id}__{a}__{relation}__{b}"
                crop_rel = ""
                if not args.no_crops:
                    x1 = int(min(oa["bbox"][0], ob["bbox"][0])) - 24
                    y1 = int(min(oa["bbox"][1], ob["bbox"][1])) - 24
                    x2 = int(max(oa["bbox"][2], ob["bbox"][2])) + 24
                    y2 = int(max(oa["bbox"][3], ob["bbox"][3])) + 24
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(image.width, x2), min(image.height, y2)
                    crop = image.crop((x1, y1, x2, y2)).copy()
                    draw = ImageDraw.Draw(crop)
                    draw.rectangle([oa["bbox"][0] - x1, oa["bbox"][1] - y1, oa["bbox"][2] - x1, oa["bbox"][3] - y1],
                                   outline=(220, 38, 38), width=3)
                    draw.rectangle([ob["bbox"][0] - x1, ob["bbox"][1] - y1, ob["bbox"][2] - x1, ob["bbox"][3] - y1],
                                   outline=(37, 99, 235), width=3)
                    path = OUT / "crops" / f"{annotation_id}.jpg"
                    crop.save(path, quality=88)
                    crop_rel = str(path.relative_to(ROOT))
                official = [r for r in scene["official_relations"]
                            if r["subject"] == a and r["object"] == b and r["predicate"] in {"on", "in", "attached to", "over", "beside"}]
                isthing = {o["id"]: bool(o.get("isthing", True)) for o in source["objects"]}
                rows.append({
                    "annotation_id": annotation_id, "scene_id": scene_id, "subject": a, "object": b,
                    "relation": relation, "bbox_says": bbox_says, "mask_says": mask_says,
                    "subject_stuff": int(not isthing.get(a, True)), "object_stuff": int(not isthing.get(b, True)),
                    "official_predicate": official[0]["predicate"] if official else "",
                    "crop": crop_rel, "label": "", "notes": "",
                })
                count += 1

    queue = OUT / "queue.csv"
    with queue.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    if not args.no_crops:
        cards = []
        for row in rows:
            src = row["crop"].split("crops/")[-1]
            cards.append(
                f'<div class="card"><img src="crops/{src}">'
                f'<div class="meta"><b>{row["relation"]}</b> · {row["subject"]} → {row["object"]}<br>'
                f'bbox says <b>{row["bbox_says"]}</b>, mask says <b>{row["mask_says"]}</b>'
                f'{(" · official: " + row["official_predicate"]) if row["official_predicate"] else ""}</div></div>'
            )
        (OUT / "sheet.html").write_text(f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>Scene annotation sheet</title><style>
body{{background:#f8fafc;color:#0f172a;font-family:-apple-system,"Segoe UI",sans-serif;padding:24px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:14px}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:8px;overflow:hidden}}
img{{width:100%;display:block}} .meta{{padding:8px 10px;font-size:12px;color:#475569}}
</style></head><body><h2>{len(rows)} disagreement pairs</h2>
<p>Red box = subject, blue box = object. Question: does the stated relation actually hold in the image?</p>
<div class="grid">{''.join(cards)}</div></body></html>""", encoding="utf-8")

    summary = {
        "pairs": len(rows),
        "by_relation": {r: sum(1 for x in rows if x["relation"] == r) for r in ("contact", "enclosure")},
        "involving_stuff": sum(1 for x in rows if x["subject_stuff"] or x["object_stuff"]),
        "thing_only": sum(1 for x in rows if not x["subject_stuff"] and not x["object_stuff"]),
        "by_scene": len({x["scene_id"] for x in rows}),
        "queue": str(queue.relative_to(ROOT)),
        "sheet": str((OUT / "sheet.html").relative_to(ROOT)) if not args.no_crops else None,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
