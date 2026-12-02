"""Third method: let the model choose a computation instead of reading geometry.

Canvas2Scene compared rule / direct LLM / rule+LLM. The merged project kept the
first two (the deterministic solver is the `oracle`, the plain model is `model`)
but dropped the hybrid. This module restores it in a form that fits the new
design: the tool catalog is *bounded by the representation*, so the hybrid
inherits exactly the same expressiveness limit as the direct method.

    bbox      has box_gap, box_contains     -> no touch, no fill, no components
    mask      has touch, encloses, comps    -> area only estimated from spans
    summary   has fill, components, area    -> no boundary primitives

The model makes one call and returns `{"tool": ..., "args": {...}}`. The
interpreter then derives the answer with a rule fixed in advance, so the only
thing the model contributes is *routing* -- which is precisely the quantity
Canvas2Scene wanted to measure.
"""

from __future__ import annotations

from .geom import boxes_overlap
from .oracle import _area_from_spans, _gap, _span_gap, replay

TOOLS = {
    "bbox": [
        {"name": "bbox_of", "args": ["id"], "desc": "exact [x1,y1,x2,y2] of one object"},
        {"name": "area_of", "args": ["id"], "desc": "area of one object's bounding rectangle"},
        {"name": "box_gap", "args": ["a", "b"], "desc": "shortest distance between two bounding rectangles"},
        {"name": "compare_area", "args": ["a", "b"], "desc": "which of two objects covers more pixels"},
        {"name": "box_overlap", "args": ["a", "b"], "desc": "do two bounding rectangles intersect"},
        {"name": "box_contains", "args": ["a", "b"], "desc": "is b's rectangle fully inside a's rectangle"},
        {"name": "compare_area", "args": ["a", "b"], "desc": "which of two objects has the larger rectangle area"},
    ],
    "mask": [
        {"name": "bbox_of", "args": ["id"], "desc": "exact outer rectangle of one region"},
        {"name": "area_of", "args": ["id"], "desc": "region area estimated from its scanlines"},
        {"name": "touch", "args": ["a", "b"], "desc": "do two regions come within 3 pixels"},
        {"name": "encloses", "args": ["a", "b"], "desc": "is b's region covered by a's region"},
        {"name": "components_of", "args": ["id"], "desc": "number of disconnected pieces"},
        {"name": "box_overlap", "args": ["a", "b"], "desc": "do the two outer rectangles intersect"},
        {"name": "compare_area", "args": ["a", "b"], "desc": "which of two objects covers more pixels"},
    ],
    "summary": [
        {"name": "bbox_of", "args": ["id"], "desc": "exact [x1,y1,x2,y2] of one object"},
        {"name": "area_of", "args": ["id"], "desc": "pixel area of one object"},
        {"name": "fill_of", "args": ["id"], "desc": "pixel area divided by bounding-box area"},
        {"name": "components_of", "args": ["id"], "desc": "number of disconnected pieces"},
        {"name": "box_overlap", "args": ["a", "b"], "desc": "do two bounding rectangles intersect"},
        {"name": "box_gap", "args": ["a", "b"], "desc": "shortest distance between two bounding rectangles"},
        {"name": "compare_area", "args": ["a", "b"], "desc": "which of two objects covers more pixels"},
    ],
    "pixels": [],
}

CONTACT_TOL = 4.0


def catalog(condition: str) -> list[dict]:
    return TOOLS.get(condition, [])


def _objects(condition: str, scene: dict, item: dict) -> dict:
    """Per-object view at the item's time, carrying only what the condition serialises.

    The gating matters: a mask reader must not be handed the exact pixel area,
    and a bbox reader must not be handed fill or component counts. Otherwise the
    hybrid would be solving a different, easier problem than the direct method.
    """
    objs = {}
    temporal = item.get("task") == "temporal"
    if temporal:
        at = item["at_seq"]
        for oid, obj in scene["objects"].items():
            rep = replay(condition, scene, item["events"], oid, at)
            objs[oid] = {"bbox": rep["bbox"], "extent": rep["bbox"], "spans": rep["spans"],
                         "replay_area": rep["area"], "source": obj, "layer": rep["layer"]}
    else:
        for oid, obj in scene["objects"].items():
            objs[oid] = {"bbox": obj["bbox"], "extent": obj.get("extent", obj["bbox"]),
                         "spans": obj.get("spans", []), "replay_area": None,
                         "source": obj, "layer": obj.get("layer")}
    for obj in objs.values():
        if condition == "bbox":
            box = obj["bbox"]
            obj["area"] = (box[2] - box[0]) * (box[3] - box[1])
            obj["spans"] = []
            obj["fill"] = None
            obj["components"] = None
        elif condition == "mask":
            obj["area"] = None          # only recoverable by integrating the scanlines
            obj["fill"] = None
            obj["components"] = None
        else:  # summary
            obj["area"] = obj["replay_area"] if temporal else obj["source"].get("area")
            obj["fill"] = None if temporal else obj["source"].get("fill")
            obj["components"] = None if temporal else obj["source"].get("components")
            obj["spans"] = []
    return objs


def _call(name: str, args: dict, objs: dict) -> float | bool | list | int | None:
    a = args.get("a") or args.get("id")
    b = args.get("b")
    if name == "bbox_of":
        return objs[a]["bbox"] if a in objs else None
    if name == "area_of":
        if a not in objs:
            return None
        obj = objs[a]
        if obj.get("area") is not None:
            return obj["area"]
        return _area_from_spans({"spans": obj["spans"]})
    if name == "fill_of":
        return objs[a]["fill"] if a in objs else None
    if name == "components_of":
        if a not in objs:
            return None
        if objs[a].get("components") is not None:
            return objs[a]["components"]
        rows = [(int(y), int(x1), int(x2)) for y, x1, x2 in objs[a]["spans"]]
        if not rows:
            return 0
        step = max(1.0, (rows[-1][0] - rows[0][0]) / max(1, len(rows) - 1))
        return 1 + sum(1 for p, c in zip(rows, rows[1:]) if c[0] - p[0] > step * 2.5)
    if name == "compare_area":
        if a not in objs or b not in objs:
            return None
        def _area(obj):
            if obj.get("area") is not None:
                return obj["area"]
            if obj["spans"]:
                return _area_from_spans({"spans": obj["spans"]})
            box = obj["bbox"]
            return (box[2] - box[0]) * (box[3] - box[1])
        return a if _area(objs[a]) >= _area(objs[b]) else b
    if name == "box_gap":
        if a not in objs or b not in objs:
            return None
        return _gap(objs[a]["bbox"], objs[b]["bbox"])
    if name == "box_overlap":
        if a not in objs or b not in objs:
            return None
        return boxes_overlap(objs[a]["bbox"], objs[b]["bbox"])
    if name == "box_contains":
        if a not in objs or b not in objs:
            return None
        ax1, ay1, ax2, ay2 = objs[a]["bbox"]
        bx1, by1, bx2, by2 = objs[b]["bbox"]
        return bx1 >= ax1 - 1 and by1 >= ay1 - 1 and bx2 <= ax2 + 1 and by2 <= ay2 + 1
    if name == "touch":
        if a not in objs or b not in objs:
            return None
        return _span_gap(objs[a]["spans"], objs[b]["spans"]) <= 3
    if name == "encloses":
        if a not in objs or b not in objs:
            return None
        outer, inner = objs[a], objs[b]
        ext, ext_b = outer["extent"], inner["extent"]
        nested = (ext_b[0] >= ext[0] - 1 and ext_b[1] >= ext[1] - 1
                  and ext_b[2] <= ext[2] + 1 and ext_b[3] <= ext[3] + 1)
        if not nested:
            return False
        rows_a = [(int(y), int(x1), int(x2)) for y, x1, x2 in outer["spans"]]
        rows_b = [(int(y), int(x1), int(x2)) for y, x1, x2 in inner["spans"]]
        if not rows_a or not rows_b:
            return False
        step = max(1.0, (rows_a[-1][0] - rows_a[0][0]) / max(1, len(rows_a) - 1))
        return all(any(abs(oy - iy) <= step and ix1 >= ox1 - 2 and ix2 <= ox2 + 2
                       for oy, ox1, ox2 in rows_a) for iy, ix1, ix2 in rows_b)
    return None


def interpret(family: str, tool: str | None, value, item: dict) -> dict | None:
    """Turn a tool result into the answer schema, with rules fixed in advance."""
    if family in {"occlusion"}:
        return {"answer": "unknown"} if not tool else None
    if family in {"bbox_state", "state_at"} and tool == "bbox_of" and isinstance(value, list):
        return {"bbox": [int(round(v)) for v in value]}
    if family == "box_overlap" and tool == "box_overlap" and isinstance(value, bool):
        return {"answer": "yes" if value else "no"}
    if family in {"contact", "contact_at"}:
        if tool == "touch" and isinstance(value, bool):
            return {"answer": "yes" if value else "no"}
        if tool in {"box_gap", "box_overlap"} and value is not None:
            hit = value <= CONTACT_TOL if tool == "box_gap" else bool(value)
            return {"answer": "yes" if hit else "no"}
    if family == "enclosure":
        if tool in {"encloses", "box_contains"} and isinstance(value, bool):
            return {"answer": "yes" if value else "no"}
    if family in {"fill", "fill_at"} and tool in {"fill_of", "area_of"} and value is not None:
        if tool == "fill_of":
            return {"fill_ratio": round(float(value), 4)}
        box = item.get("_box")
        if box:
            box_area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
            return {"fill_ratio": round(min(1.0, float(value) / box_area), 4)}
    if family == "area_compare" and tool == "compare_area" and isinstance(value, str):
        return {"larger": value}
    if family == "components" and tool == "components_of" and value is not None:
        return {"components": int(value)}
    return None


def run(condition: str, item: dict, scene: dict, proposal: dict | None) -> tuple[dict | None, str]:
    """Execute one tool proposal. Returns (answer, routing_status)."""
    if not isinstance(proposal, dict):
        return None, "malformed"
    tool = proposal.get("tool")
    args = proposal.get("args") or {}
    allowed = {t["name"] for t in catalog(condition)}
    if tool in (None, "", "none"):
        answer = interpret(item["family"], None, None, item)
        return answer, "no_tool" if answer else "no_tool_wrong"
    if tool not in allowed:
        return None, "not_available"
    objs = _objects(condition, scene, item)
    if item.get("subject") in objs:
        item = dict(item, _box=objs[item["subject"]]["bbox"])
    value = _call(tool, args, objs)
    answer = interpret(item["family"], tool, value, item)
    if answer is None and item["family"] in {"contact", "contact_at", "enclosure", "box_overlap"}:
        # a real system does not invent an answer when the chosen computation
        # cannot settle the question; it declines. Occlusion is excluded because
        # there no tool exists at all, and guessing a tool there is the error.
        return {"answer": "unknown"}, "fallback_unknown"
    return answer, "ok" if answer is not None else "uninterpretable"
