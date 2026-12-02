#!/usr/bin/env python3
"""Draw every panoptic region in one scene, numbered, with a legend.

    python scripts/make_all_boxes_figure.py psg_1592074

Numbers rather than text labels on the image: with 40+ boxes the ids collide and
the picture becomes unreadable. The legend carries the names.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import stage1  # noqa: E402
from scene.data import load_scenes  # noqa: E402

OUT = ROOT / "results/figures"
SCALE = 2
PALETTE = [
    (220, 38, 38), (37, 99, 235), (22, 163, 74), (217, 119, 6), (147, 51, 234),
    (8, 145, 178), (219, 39, 119), (101, 163, 13), (180, 83, 9), (79, 70, 229),
]


def font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def main() -> int:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    scene_id = sys.argv[1]
    scenes = {s["scene_id"]: s for s in load_scenes(stage1.DATASET / "scenes.jsonl")}
    scene = scenes[scene_id]

    base = Image.open(ROOT / scene["provenance"]["image_path"]).convert("RGB")
    base = base.resize((base.width * SCALE, base.height * SCALE), Image.LANCZOS)

    objects = scene["objects"]
    legend_w = 420
    # fit the legend into the photo's height instead of growing the canvas past it
    row_h = max(15, min(22, (base.height - 70) // max(1, len(objects))))
    canvas = Image.new("RGB", (base.width + legend_w, max(base.height, row_h * len(objects) + 60)),
                       (248, 250, 252))
    canvas.paste(base, (0, 0))
    draw = ImageDraw.Draw(canvas)

    for index, obj in enumerate(objects, 1):
        colour = PALETTE[index % len(PALETTE)]
        x1, y1, x2, y2 = [v * SCALE for v in obj["bbox"]]
        draw.rectangle([x1, y1, x2, y2], outline=colour, width=3)
        # number chip just outside the top-left corner, flipped inside if clipped
        label = str(index)
        tw = draw.textbbox((0, 0), label, font=font(15))[2] + 8
        cx, cy = x1 - 1, y1 - 18
        if cy < 0:
            cy = y1 + 1
        draw.rectangle([cx, cy, cx + tw, cy + 16], fill=colour)
        draw.text((cx + 4, cy + 1), label, font=font(15), fill="white")

    draw.text((base.width + 14, 10), f"{scene_id}", font=font(20), fill=(15, 23, 42))
    draw.text((base.width + 14, 36), f"{scene['width']}x{scene['height']} · {len(objects)} regions",
              font=font(16), fill=(100, 116, 139))
    for index, obj in enumerate(objects, 1):
        y = 66 + (index - 1) * row_h
        colour = PALETTE[index % len(PALETTE)]
        draw.rectangle([base.width + 14, y + 3, base.width + 28, y + 15], fill=colour)
        draw.text((base.width + 36, y + 1), f'{index:2d}  {obj["id"]} · {obj["label"]}',
                  font=font(14), fill=(30, 41, 59))

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{scene_id}__all_objects.png"
    canvas.save(path)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
