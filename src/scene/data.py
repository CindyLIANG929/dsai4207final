"""Scene loading and the cached pixel-feature table.

The feature table is the single source of truth for gold answers. It is built
once from the masks and then frozen, so item generation, the oracle and the
metrics all read the same numbers.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

from .geom import ObjectShape, boxes_overlap, decode_segment_map, encloses, spans, touching

ROOT = Path(__file__).resolve().parents[2]
SCENES = ROOT / "data/scenes.jsonl"
FEATURES = ROOT / "data/features.json"

SPAN_ROWS = 12


def load_scenes(path: Path = SCENES) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def image_b64(scene: dict) -> str:
    """Base64 image for the pixels condition. Accepts raw or feature scenes."""
    rel = scene.get("image_path") or scene["provenance"]["image_path"]
    return base64.b64encode((ROOT / rel).read_bytes()).decode("ascii")


def _pair_block(a: ObjectShape, b: ObjectShape) -> dict:
    """Boundary relations for one ordered pair.

    Enclosure is pre-filtered by extent containment because the hole-filling
    test is the expensive part and cannot succeed if the extents disagree.
    """
    ax1, ay1, ax2, ay2 = a.extent
    bx1, by1, bx2, by2 = b.extent
    extent_contains = bx1 >= ax1 - 1 and by1 >= ay1 - 1 and bx2 <= ax2 + 1 and by2 <= ay2 + 1
    return {
        "touch": touching(a, b),
        "a_encloses_b": bool(extent_contains) and encloses(a, b),
        "box_overlap": boxes_overlap(a.bbox, b.bbox),
    }


def build_scene(scene: dict) -> dict:
    segment_map = decode_segment_map(ROOT / scene["provenance"]["mask_path"])
    shapes = {obj["id"]: ObjectShape(obj, segment_map) for obj in scene["objects"]}
    objects = {
        sid: {
            "id": sid,
            "label": shape.label,
            "bbox": shape.bbox,
            "area": round(shape.area, 1),
            "fill": round(shape.fill, 4),
            "components": shape.components,
            "centroid": [round(v, 1) for v in shape.centroid],
            "extent": [round(v, 1) for v in shape.extent],
            "spans": spans(shape.pixels, SPAN_ROWS) if shape.pixels is not None else [],
        }
        for sid, shape in shapes.items()
    }
    pairs = {}
    for a in shapes:
        for b in shapes:
            if a != b:
                pairs[f"{a}|{b}"] = _pair_block(shapes[a], shapes[b])
    return {
        "scene_id": scene["scene_id"],
        "width": scene["width"],
        "height": scene["height"],
        "image_path": scene["provenance"]["image_path"],
        "objects": objects,
        "pairs": pairs,
        "official_relations": [
            {"subject": r["subject_id"], "predicate": r["predicate"], "object": r["object_id"]}
            for r in scene.get("official_relations", [])
        ],
    }


def build_all(force: bool = False) -> dict:
    if FEATURES.exists() and not force:
        return json.loads(FEATURES.read_text(encoding="utf-8"))
    scenes = [build_scene(scene) for scene in load_scenes()]
    payload = {"span_rows": SPAN_ROWS, "scenes": scenes}
    FEATURES.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def load_features() -> dict:
    return json.loads(FEATURES.read_text(encoding="utf-8"))
