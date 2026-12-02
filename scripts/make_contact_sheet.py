#!/usr/bin/env python3
"""A contact sheet of the corpus, so the data is visible before any number is read."""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import stage1  # noqa: E402
from scene.data import load_scenes  # noqa: E402

OUT = ROOT / "results/figures/contact_sheet.png"
COLS, ROWS, THUMB = 3, 2, 340


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def main() -> int:
    scenes = load_scenes(stage1.DATASET / "scenes.jsonl")
    # spread across the set rather than the first six, which share a photographer
    picks = [scenes[i * len(scenes) // (COLS * ROWS)] for i in range(COLS * ROWS)]
    box_w, box_h = THUMB - 8, int((THUMB - 8) * 0.75)
    cell_h = box_h + 30
    sheet = Image.new("RGB", (COLS * THUMB, ROWS * cell_h), (248, 250, 252))
    draw = ImageDraw.Draw(sheet)
    for i, scene in enumerate(picks):
        img = Image.open(ROOT / scene["provenance"]["image_path"]).convert("RGB")
        img.thumbnail((box_w, box_h), Image.LANCZOS)
        x = (i % COLS) * THUMB + 4
        y = (i // COLS) * cell_h
        # letterbox into a fixed cell so rows line up whatever the aspect ratio
        draw.rectangle([x, y, x + box_w, y + box_h], fill=(226, 232, 240))
        sheet.paste(img, (x + (box_w - img.width) // 2, y + (box_h - img.height) // 2))
        draw.text((x, y + box_h + 6),
                  f'{scene["scene_id"]} · {scene["width"]}x{scene["height"]} · {len(scene["objects"])} obj',
                  font=font(15), fill=(51, 65, 85))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(OUT)
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
