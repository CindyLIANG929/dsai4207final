"""Four serialisations of the same scene.

The controlled variable is the evidence block. Everything else -- scene, object
list, question wording, decoding settings -- is held fixed.

    bbox      id, label, [x1,y1,x2,y2]                lossy but trivially parseable
    mask      id, label, scanline spans (y, x1, x2)   high dimensional, exact extent
    summary   bbox + area, fill, components, centroid  compact derived features
    pixels    the image, plus an id->label legend      no explicit geometry at all
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _legend(scene) -> str:
    return "\n".join(f'- {sid}: {obj["label"]}' for sid, obj in sorted(scene["objects"].items()))


def _canvas(scene) -> str:
    """The frame size is a precondition for every relative measure (10% of height,
    12% of the other's height). Leaving it out made the written definitions
    impossible to apply."""
    return f"CANVAS: {int(scene['width'])} x {int(scene['height'])} (origin top-left, y grows downward)\n"


def render_bbox(scene) -> str:
    lines = [f'{sid}: {obj["label"]}, bbox=[{", ".join(str(int(v)) for v in obj["bbox"])}]'
             for sid, obj in sorted(scene["objects"].items())]
    return _canvas(scene) + "OBJECTS (id: label, bbox=[x1,y1,x2,y2]):\n" + "\n".join(lines)


def render_mask(scene, span_rows: int = 12) -> str:
    blocks = []
    for sid, obj in sorted(scene["objects"].items()):
        rows = obj["spans"][:span_rows]
        spans = "; ".join(f"y={y}: x {x1}-{x2}" for y, x1, x2 in rows)
        extent = ", ".join(str(int(v)) for v in obj["extent"])
        blocks.append(f"{sid}: {obj['label']}, extent=[{extent}]\n  spans: {spans if spans else 'empty'}")
    return _canvas(scene) + (
        f"OBJECTS (id: label, extent = exact outer rectangle of the region, then {span_rows} scanlines; "
        "each line gives the horizontal extent of the region at that y):\n" + "\n".join(blocks)
    )


def render_summary(scene) -> str:
    lines = []
    for sid, obj in sorted(scene["objects"].items()):
        bbox = ", ".join(str(int(v)) for v in obj["bbox"])
        lines.append(
            f'{sid}: {obj["label"]}, bbox=[{bbox}], area={int(obj["area"])}px, '
            f'fill={obj["fill"]:.3f}, components={obj["components"]}, '
            f'centroid=({obj["centroid"][0]:.0f},{obj["centroid"][1]:.0f})'
        )
    return _canvas(scene) + (
        "OBJECTS (id: label, bbox=[x1,y1,x2,y2], area = pixel count, "
        "fill = pixel area / bbox area, components = disconnected pieces, centroid):\n" + "\n".join(lines)
    )


def render_pixels(scene) -> str:
    return (
        f"Canvas: {scene['width']}x{scene['height']} pixels. The image is attached.\n"
        "OBJECTS (id: label):\n" + _legend(scene)
    )


def render_labels(scene) -> str:
    """Labels only: the control for whether predicates are being read off the
    category names rather than off the geometry."""
    return "OBJECTS (id: label):\n" + _legend(scene)


RENDERERS = {
    "bbox": render_bbox,
    "mask": render_mask,
    "summary": render_summary,
    "pixels": render_pixels,
    "labels": render_labels,
}


def render(scene, condition: str) -> str:
    return RENDERERS[condition](scene)


def approx_tokens(text: str) -> int:
    """Cheap estimate used only for reporting; real counts come from the server."""
    return int(len(text) / 3.6)
