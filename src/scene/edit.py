"""Edits on pixel masks: the temporal half of the project.

Canvas2Scene replayed edits on hand-written JSON objects, which is why its state
task saturated at 100%: the answer was already in the input. Here an edit is
applied to the *mask*, and every derived quantity (bbox, area, fill, components,
scanlines) is recomputed from pixels. That makes the temporal questions real:
the model must actually propagate the edit through whichever representation it
was given, and the cost of doing so differs by representation.

Event vocabulary is deliberately small -- move, resize, hide, show, set_layer --
because each one has a different effect on each representation:

    bbox      move: add (dx,dy)         resize: scale w,h        hide: flag
    mask      move: shift every span    resize: rescale spans    hide: flag
    summary   move: shift centroid      resize: area *= s^2      hide: flag
"""

from __future__ import annotations

import json
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image

from .geom import component_count, spans

ROOT = Path(__file__).resolve().parents[2]
SPAN_ROWS = 12


def load_masks(scene: dict) -> dict[str, np.ndarray]:
    """Boolean mask per object id, decoded from the panoptic PNG."""
    rgb = np.asarray(Image.open(ROOT / scene["provenance"]["mask_path"]).convert("RGB"), dtype=np.int64)
    ids = rgb[..., 0] + 256 * rgb[..., 1] + 256 * 256 * rgb[..., 2]
    return {obj["id"]: ids == obj["segment_id"] for obj in scene["objects"]}


def translate(mask: np.ndarray, dx: float, dy: float) -> np.ndarray:
    h, w = mask.shape
    dx, dy = int(round(dx)), int(round(dy))
    out = np.zeros_like(mask)
    ys, ye = max(0, dy), min(h, h + dy)
    xs, xe = max(0, dx), min(w, w + dx)
    if ye > ys and xe > xs:
        out[ys:ye, xs:xe] = mask[ys - dy:ye - dy, xs - dx:xe - dx]
    return out


def rescale(mask: np.ndarray, factor: float) -> np.ndarray:
    """Scale the mask about its centroid, preserving connectivity and area.

    The previous version scattered every source pixel to one target pixel, so
    enlarging by 1.25x left holes everywhere and the area did not grow at all
    (1600 px stayed 1600 px instead of 2500) -- which silently corrupted area,
    fill ratio, component count and therefore the summary input and the temporal
    numbers. Resampling the cropped mask is the correct inverse of that map.
    """
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return mask
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = Image.fromarray((mask[y0:y1, x0:x1] * 255).astype(np.uint8), mode="L")
    nh = max(1, int(round(crop.height * factor)))
    nw = max(1, int(round(crop.width * factor)))
    scaled = np.asarray(crop.resize((nw, nh), Image.NEAREST)) > 127

    cy, cx = ys.mean(), xs.mean()
    top, left = int(round(cy - nh / 2)), int(round(cx - nw / 2))
    h, w = mask.shape
    out = np.zeros_like(mask)
    sy0, sx0 = max(0, -top), max(0, -left)
    dy0, dx0 = max(0, top), max(0, left)
    hh = min(nh - sy0, h - dy0)
    ww = min(nw - sx0, w - dx0)
    if hh > 0 and ww > 0:
        out[dy0:dy0 + hh, dx0:dx0 + ww] = scaled[sy0:sy0 + hh, sx0:sx0 + ww]
    return out


def features(mask: np.ndarray, obj: dict, layer: int = 0, visible: bool = True) -> dict:
    """Everything a representation might serialise, recomputed from pixels."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return {
            "id": obj["id"], "label": obj["label"], "bbox": [0.0, 0.0, 0.0, 0.0],
            "area": 0.0, "fill": 0.0, "components": 0, "centroid": [0.0, 0.0],
            "extent": [0.0, 0.0, 0.0, 0.0], "spans": [], "layer": layer, "visible": visible,
        }
    x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max()) + 1.0, float(ys.max()) + 1.0
    box = max(1e-6, (x2 - x1) * (y2 - y1))
    return {
        "id": obj["id"], "label": obj["label"],
        "bbox": [x1, y1, x2, y2],
        "area": float(mask.sum()),
        "fill": round(float(mask.sum()) / box, 4),
        "components": component_count(mask),
        "centroid": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)],
        "extent": [x1, y1, x2, y2],
        "spans": spans(mask, SPAN_ROWS),
        "layer": layer,
        "visible": visible,
    }


def initial_state(scene: dict) -> dict:
    masks = load_masks(scene)
    objects = {}
    for index, obj in enumerate(scene["objects"]):
        objects[obj["id"]] = features(masks[obj["id"]], obj, layer=index, visible=True)
    return {
        "masks": masks,
        "objects": objects,
        "canvas": [scene["width"], scene["height"]],
        "labels": {obj["id"]: obj["label"] for obj in scene["objects"]},
    }


def apply(state: dict, event: dict) -> dict:
    """Return a new state with one event applied. Masks and features stay in sync."""
    out = {
        "masks": dict(state["masks"]),
        "objects": deepcopy(state["objects"]),
        "canvas": state["canvas"],
        "labels": state["labels"],
    }
    oid = event["object_id"]
    mask = out["masks"][oid]
    action = event["action"]
    if action == "move":
        mask = translate(mask, event["dx"], event["dy"])
    elif action == "resize":
        mask = rescale(mask, event["factor"])
    out["masks"][oid] = mask
    layer = out["objects"][oid]["layer"]
    visible = out["objects"][oid]["visible"]
    if action == "hide":
        visible = False
    elif action == "show":
        visible = True
    elif action == "set_layer":
        layer = int(event["layer"])
    out["objects"][oid] = features(mask, {"id": oid, "label": state["labels"][oid]}, layer, visible)
    return out


def state_at(state: dict, events: list[dict], at_seq: int) -> dict:
    current = state
    for event in sorted(events, key=lambda e: e["seq"]):
        if event["seq"] > at_seq:
            break
        current = apply(current, event)
    return current


def make_events(scene: dict, seed: int, scale: float = 1.0) -> list[dict]:
    """Six seeded edits over three thing objects.

    Randomised per scene (magnitude, direction, order, which object) so the
    benchmark is not one template repeated -- the failure mode of the earlier
    Canvas2Scene benchmark, where all 48 scenes shared a single event script.
    """
    rng = random.Random(f"{seed}:{scene['scene_id']}")
    things = [o["id"] for o in scene["objects"] if o.get("isthing", True)] or [o["id"] for o in scene["objects"]]
    rng.shuffle(things)
    if len(things) < 3:
        return []
    a, b, c = things[:3]
    actions = [
        {"action": "move", "object_id": a, "dx": rng.choice([-1, 1]) * int(rng.randint(18, 46) * scale),
         "dy": rng.choice([-1, 1]) * int(rng.randint(10, 30) * scale)},
        {"action": "resize", "object_id": b, "factor": rng.choice([0.78, 0.85, 1.18, 1.25])},
        {"action": "hide", "object_id": c},
        {"action": "set_layer", "object_id": b, "layer": 999},
        {"action": "move", "object_id": a, "dx": rng.choice([-1, 1]) * int(rng.randint(8, 24) * scale),
         "dy": rng.choice([-1, 1]) * int(rng.randint(6, 18) * scale)},
        {"action": "show", "object_id": c},
    ]
    rng.shuffle(actions)
    # hide must precede show for the same object, otherwise the pair is a no-op
    hide_at = next(i for i, e in enumerate(actions) if e["action"] == "hide")
    show_at = next(i for i, e in enumerate(actions) if e["action"] == "show")
    if show_at < hide_at:
        actions[hide_at], actions[show_at] = actions[show_at], actions[hide_at]
    for index, event in enumerate(actions, 1):
        event["seq"] = index
    # a layer of 999 means "top": resolve it against the object count
    for event in actions:
        if event.get("layer") == 999:
            event["layer"] = len(scene["objects"]) + 1
    return sorted(actions, key=lambda e: e["seq"])


def describe(event: dict) -> str:
    """One line of the edit log, as the model sees it."""
    action = event["action"]
    if action == "move":
        return f'seq {event["seq"]}: move {event["object_id"]} by dx={event["dx"]:+d}, dy={event["dy"]:+d}'
    if action == "resize":
        return f'seq {event["seq"]}: resize {event["object_id"]} by factor {event["factor"]}'
    if action == "set_layer":
        return f'seq {event["seq"]}: set_layer {event["object_id"]} to {event["layer"]}'
    return f'seq {event["seq"]}: {action} {event["object_id"]}'


def log_text(events: list[dict], at_seq: int) -> str:
    return "\n".join(describe(e) for e in sorted(events, key=lambda x: x["seq"]) if e["seq"] <= at_seq)


def render_state(state: dict, condition: str) -> str:
    """Serialise a snapshot with the same four renderers used for static scenes."""
    from . import represent

    scene = {"width": state["canvas"][0], "height": state["canvas"][1], "objects": state["objects"]}
    return represent.render(scene, condition)
