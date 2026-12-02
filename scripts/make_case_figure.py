#!/usr/bin/env python3
"""Annotate one object pair on its original photograph.

    python scripts/make_case_figure.py psg_1593263 bed_1 rug_merged_1

Draws A in red, B in blue, plus a caption strip with the question and the answers,
so a failure can be read without cross-referencing jsonl.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import stage1  # noqa: E402
from scene.data import load_scenes  # noqa: E402

OUT = ROOT / "results/figures"
SCALE = 2


def font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # older Pillow
        return ImageFont.load_default()


def chip(draw, xy, text, fill, text_fill="white", size=22):
    f = font(size)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=f)
    pad = 5
    x, y = xy
    draw.rectangle([x, y, x + (right - left) + pad * 2, y + (bottom - top) + pad * 2], fill=fill)
    draw.text((x + pad, y + pad - 2), text, font=f, fill=text_fill)


def main() -> int:
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    scene_id, subject, obj = sys.argv[1], sys.argv[2], sys.argv[3]

    scenes = {s["scene_id"]: s for s in load_scenes(stage1.DATASET / "scenes.jsonl")}
    scene = scenes[scene_id]
    objects = {o["id"]: o for o in scene["objects"]}
    image = Image.open(ROOT / scene["provenance"]["image_path"]).convert("RGB")
    image = image.resize((image.width * SCALE, image.height * SCALE), Image.LANCZOS)

    draw = ImageDraw.Draw(image)
    box_s = [v * SCALE for v in objects[subject]["bbox"]]
    box_o = [v * SCALE for v in objects[obj]["bbox"]]
    pad = 3
    for box, colour, label, anchor_top in (
        (box_s, (220, 38, 38), f"A {subject} ({objects[subject]['label']})", True),
        (box_o, (37, 99, 235), f"B {obj} ({objects[obj]['label']})", False),
    ):
        draw.rectangle([box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad],
                       outline=colour, width=4)
        cx = max(4, min(box[0], image.width - 260))
        cy = box[1] - 32 if anchor_top and box[1] > 40 else box[3] + 6
        cy = max(4, min(cy, image.height - 34))
        chip(draw, (cx, cy), label, colour)

    # caption strip: a comparison table, because T/F strings at this size are
    # unreadable and a wrong field is what the figure is meant to show
    specific = simple = None
    for line in (ROOT / "results/relations/specific__img_bbox.jsonl").open(encoding="utf-8"):
        row = json.loads(line)
        if row.get("scene_id") == scene_id and row.get("subject") == subject and row.get("object") == obj:
            specific = row
            break
    for line in (ROOT / "results/relations/simple__bbox.jsonl").open(encoding="utf-8"):
        row = json.loads(line)
        if row.get("scene_id") == scene_id and row.get("subject") == subject and row.get("object") == obj:
            simple = row
            break

    fields = ["left", "right", "above", "under", "overlap"]
    strip_h = 200
    canvas = Image.new("RGB", (image.width, image.height + strip_h), (248, 250, 252))
    canvas.paste(image, (0, 0))
    d = ImageDraw.Draw(canvas)
    y0 = image.height + 10

    d.text((12, y0), f"{scene_id} · {scene['width']}x{scene['height']} · "
                     f"{len(scene['objects'])} objects · A = {subject} · B = {obj}",
           font=font(20), fill=(15, 23, 42))
    y0 += 30

    if specific:
        ok = specific["pred"]["predicate"] == specific["gold_specific"]
        d.text((12, y0), "specific (one of 52):", font=font(19), fill=(51, 65, 85))
        d.text((210, y0), f"predicted {specific['pred']['predicate']!r}", font=font(19),
               fill=(185, 28, 28) if not ok else (21, 128, 61))
        d.text((430, y0), f"gold {specific['gold_specific']!r}", font=font(19), fill=(51, 65, 85))
    y0 += 30

    if simple:
        d.text((12, y0), "simple (five booleans):", font=font(19), fill=(51, 65, 85))
        x0 = 250
        w, h = 76, 26
        for i, f in enumerate(fields):
            d.text((x0 + i * w + 8, y0), f, font=font(15), fill=(100, 116, 139))
        y0 += 22
        for label, key, colour in (("predicted", "pred", (51, 65, 85)), ("gold", None, (100, 116, 139))):
            d.text((150, y0 + 4), label, font=font(17), fill=colour)
            for i, f in enumerate(fields):
                value = bool(simple["pred"][f]) if key else bool(simple["gold_simple"][f])
                same = bool(simple["pred"][f]) == bool(simple["gold_simple"][f])
                bg = (220, 252, 231) if same else (254, 226, 226)
                border = (34, 197, 94) if same else (220, 38, 38)
                x = x0 + i * w
                d.rectangle([x, y0, x + w - 6, y0 + h], fill=bg, outline=border, width=2)
                d.text((x + 26, y0 + 3), "T" if value else "F", font=font(17),
                       fill=(22, 101, 52) if same else (153, 27, 27))
            y0 += h + 6
        wrong = [f for f in fields if bool(simple["pred"][f]) != bool(simple["gold_simple"][f])]
        d.text((150, y0 + 2), ("flipped: " + ", ".join(wrong)) if wrong else "all five match",
               font=font(17), fill=(185, 28, 28) if wrong else (21, 128, 61))

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{scene_id}__{subject}__{obj}.png"
    canvas.save(path)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
