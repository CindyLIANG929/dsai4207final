"""The representation ceiling: what a perfect reader could get from each condition.

This is the piece that makes the study falsifiable. If a model scores below its
condition's oracle, the loss is a *model* problem (it failed to use available
information). If the oracle itself is below 1.0, the loss is an *expressiveness*
problem (the representation cannot carry the answer). Reporting only model
accuracy merges the two and explains nothing.

Oracles read only what the condition actually serialises. In particular the
mask oracle reads scanlines, never the stored pixel area -- otherwise it would
cheat using data the model never sees. The pixels condition has no oracle: a
perfect perceiver's accuracy is not computable deterministically, so its
expressiveness gap is reported as unavailable rather than guessed.
"""

from __future__ import annotations

from .geom import boxes_overlap

CONTACT_TOL = 4.0
ENCLOSE_COVERAGE = 0.90


def _spans(obj) -> list[tuple[int, int, int]]:
    return [(int(y), int(x1), int(x2)) for y, x1, x2 in obj["spans"]]


def _extent_from_spans(obj) -> tuple[float, float, float, float] | None:
    rows = _spans(obj)
    if not rows:
        return None
    return (min(r[1] for r in rows), rows[0][0], max(r[2] for r in rows) + 1.0, rows[-1][0] + 1.0)


def _area_from_spans(obj) -> float:
    rows = _spans(obj)
    if not rows:
        return 0.0
    step = (rows[-1][0] - rows[0][0]) / max(1, len(rows) - 1)
    step = max(1.0, step)
    return sum((r[2] - r[1] + 1) for r in rows) * step


def _components_from_spans(obj) -> int:
    rows = _spans(obj)
    if not rows:
        return 0
    step = (rows[-1][0] - rows[0][0]) / max(1, len(rows) - 1) if len(rows) > 1 else 1.0
    step = max(1.0, step)
    count = 1
    for prev, cur in zip(rows, rows[1:]):
        if cur[0] - prev[0] > step * 2.5:
            count += 1
    return count


def _gap(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    dx = max(bx1 - ax2, ax1 - bx2, 0.0)
    dy = max(by1 - ay2, ay1 - by2, 0.0)
    return (dx * dx + dy * dy) ** 0.5


def _extent_contains(outer, inner) -> bool:
    return (inner[0] >= outer[0] - 1 and inner[1] >= outer[1] - 1
            and inner[2] <= outer[2] + 1 and inner[3] <= outer[3] + 1)


def _span_gap(a_rows, b_rows) -> float:
    """Minimum distance between the sampled scanline segments."""
    best = float("inf")
    for ay, ax1, ax2 in a_rows:
        for by, bx1, bx2 in b_rows:
            dx = max(0, max(ax1 - bx2, bx1 - ax2))
            dy = abs(ay - by)
            best = min(best, (dx * dx + dy * dy) ** 0.5)
    return best


def _row_step(rows) -> float:
    if len(rows) < 2:
        return 1.0
    return max(1.0, (rows[-1][0] - rows[0][0]) / (len(rows) - 1))


def _span_encloses(outer_rows, inner_rows, tol: float = 2.0) -> bool:
    """True when every inner scanline is covered by an outer scanline at a nearby row.

    The row tolerance scales with the scanline spacing: a 12-row table over a
    300px object samples every ~27px, so a fixed 5px window would reject every
    inner row and make the mask condition look far worse than it is.
    """
    if not outer_rows or not inner_rows:
        return False
    row_tol = _row_step(outer_rows)
    for iy, ix1, ix2 in inner_rows:
        if not any(abs(oy - iy) <= row_tol and ix1 >= ox1 - tol and ix2 <= ox2 + tol
                   for oy, ox1, ox2 in outer_rows):
            return False
    return True


def _row_step(rows) -> float:
    if len(rows) < 2:
        return 1.0
    return max(1.0, (rows[-1][0] - rows[0][0]) / (len(rows) - 1))


def _shift_spans(rows, dx, dy):
    return [(y + dy, x1 + dx, x2 + dx) for y, x1, x2 in rows]


def _scale_spans(rows, factor):
    if not rows:
        return rows
    cy = (rows[0][0] + rows[-1][0]) / 2.0
    cx = (min(r[1] for r in rows) + max(r[2] for r in rows)) / 2.0
    out = []
    for y, x1, x2 in rows:
        out.append((int(round(cy + (y - cy) * factor)),
                    int(round(cx + (x1 - cx) * factor)),
                    int(round(cx + (x2 - cx) * factor))))
    seen, deduped = set(), []
    for row in sorted(out):
        if row[0] not in seen:
            seen.add(row[0])
            deduped.append(row)
    return deduped


def _extent_of_spans(rows):
    if not rows:
        return None
    return (min(r[1] for r in rows), rows[0][0], max(r[2] for r in rows) + 1.0, rows[-1][0] + 1.0)


def replay(condition: str, initial: dict, events: list[dict], object_id: str, at_seq: int):
    """Propagate the edit log through one representation.

    This is what a perfect reader of that representation could do: it never
    reads the pixel truth, only the fields the condition serialises.
    """
    obj = initial["objects"][object_id]
    box = list(obj["bbox"])
    rows = [tuple(r) for r in obj["spans"]]
    area = float(obj["area"])
    layer = obj["layer"]
    visible = obj["visible"]
    centroid = list(obj["centroid"])
    for event in sorted(events, key=lambda e: e["seq"]):
        if event["seq"] > at_seq:
            break
        if event["object_id"] != object_id:
            continue
        action = event["action"]
        if action == "move":
            dx, dy = event["dx"], event["dy"]
            box = [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy]
            rows = _shift_spans(rows, dx, dy)
            centroid = [centroid[0] + dx, centroid[1] + dy]
        elif action == "resize":
            s = float(event["factor"])
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            w, h = (box[2] - box[0]) * s, (box[3] - box[1]) * s
            box = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]
            rows = _scale_spans(rows, s)
            area *= s * s
            centroid = [cx, cy]
        elif action == "hide":
            visible = False
        elif action == "show":
            visible = True
        elif action == "set_layer":
            layer = int(event["layer"])
    return {"bbox": box, "spans": rows, "area": area, "layer": layer, "visible": visible, "centroid": centroid}


def _bool(value: bool) -> dict:
    return {"answer": "yes" if value else "no"}


def temporal_answer(condition: str, item: dict, state: dict) -> dict:
    """Deterministic answer for a temporal item under one condition.

    `state` is the already-built initial state (see edit.initial_state) so the
    caller can cache it once per scene instead of re-decoding masks per item.
    """
    events, at = item["events"], item["at_seq"]
    family = item["family"]

    if family == "layer_changed":
        target = item["subject"]
        return _bool(any(e["action"] == "set_layer" and e["object_id"] == target and e["seq"] <= at
                         for e in events))

    if family == "diff_ids":
        start = item.get("from_seq", 2)
        out = []
        for oid in state["objects"]:
            before = replay(condition, state, events, oid, start)
            after = replay(condition, state, events, oid, at)
            if (before["bbox"] != after["bbox"] or before["visible"] != after["visible"]
                    or before["layer"] != after["layer"]):
                out.append(oid)
        return {"ids": sorted(out)}

    subj = item["subject"]
    rep = replay(condition, state, events, subj, at)
    if family == "state_at":
        return {"bbox": [int(round(v)) for v in rep["bbox"]]}
    if family == "contact_at":
        other = replay(condition, state, events, item["object"], at)
        if condition == "mask":
            return _bool(_span_gap(rep["spans"], other["spans"]) <= CONTACT_TOL)
        return _bool(_gap(rep["bbox"], other["bbox"]) <= CONTACT_TOL)
    if family == "fill_at":
        if condition == "mask":
            box = rep["bbox"]
            box_area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
            return {"fill_ratio": round(min(1.0, _area_from_spans({"spans": rep["spans"]}) / box_area), 4)}
        if condition == "summary":
            box = rep["bbox"]
            box_area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
            return {"fill_ratio": round(min(1.0, rep["area"] / box_area), 4)}
        return {"fill_ratio": 1.0}
    return {"answer": "unknown"}


def answer(condition: str, item: dict, scene: dict) -> dict:
    """Deterministic best-effort answer for `condition`. Returns the answer schema."""
    family = item["family"]
    objects = scene["objects"]
    subj = objects[item["subject"]]
    obj = objects[item["object"]] if item["object"] else None

    if family == "occlusion":
        # No condition carries depth order; the only defensible answer is unknown.
        return {"answer": "unknown"}

    if condition == "bbox":
        a, b = subj["bbox"], obj["bbox"] if obj else None
        if family == "box_overlap":
            return {"answer": "yes" if boxes_overlap(a, b) else "no"}
        if family == "bbox_state":
            return {"bbox": [int(v) for v in a]}
        if family == "area_compare":
            area_a = (a[2] - a[0]) * (a[3] - a[1])
            area_b = (b[2] - b[0]) * (b[3] - b[1])
            return {"larger": item["subject"] if area_a >= area_b else item["object"]}
        if family == "contact":
            return {"answer": "yes" if _gap(a, b) <= CONTACT_TOL else "no"}
        if family == "enclosure":
            return {"answer": "yes" if _extent_contains(a, b) else "no"}
        if family == "fill":
            # A box is fully occupied by definition; the only available estimate.
            return {"fill_ratio": 1.0}
        if family == "components":
            return {"components": 1}
        return {"answer": "unknown"}

    if condition == "mask":
        ext = tuple(subj["extent"])
        ext_b = tuple(obj["extent"]) if obj else None
        rows_a, rows_b = _spans(subj), _spans(obj) if obj else []
        if family == "box_overlap":
            return {"answer": "yes" if boxes_overlap(list(ext), list(ext_b)) else "no"}
        if family == "bbox_state":
            return {"bbox": [int(round(v)) for v in ext]}
        if family == "area_compare":
            return {"larger": item["subject"] if _area_from_spans(subj) >= _area_from_spans(obj) else item["object"]}
        if family == "contact":
            return {"answer": "yes" if _span_gap(rows_a, rows_b) <= CONTACT_TOL else "no"}
        if family == "enclosure":
            nested = (ext_b[0] >= ext[0] - 1 and ext_b[1] >= ext[1] - 1
                      and ext_b[2] <= ext[2] + 1 and ext_b[3] <= ext[3] + 1)
            return {"answer": "yes" if nested and _span_encloses(rows_a, rows_b) else "no"}
        if family == "fill":
            box = subj["bbox"]
            box_area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
            return {"fill_ratio": round(min(1.0, _area_from_spans(subj) / box_area), 4)}
        if family == "components":
            return {"components": _components_from_spans(subj)}
        return {"answer": "unknown"}

    if condition == "summary":
        if family == "box_overlap":
            return {"answer": "yes" if boxes_overlap(subj["bbox"], obj["bbox"]) else "no"}
        if family == "bbox_state":
            return {"bbox": [int(v) for v in subj["bbox"]]}
        if family == "area_compare":
            return {"larger": item["subject"] if subj["area"] >= obj["area"] else item["object"]}
        if family == "fill":
            return {"fill_ratio": subj["fill"]}
        if family == "components":
            return {"components": subj["components"]}
        if family == "contact":
            return {"answer": "yes" if _gap(subj["bbox"], obj["bbox"]) <= CONTACT_TOL else "no"}
        if family == "enclosure":
            return {"answer": "yes" if _extent_contains(obj["bbox"], subj["bbox"]) else "no"}
        return {"answer": "unknown"}

    raise ValueError(f"no oracle for condition {condition!r}")


def has_oracle(condition: str) -> bool:
    return condition in {"bbox", "mask", "summary"}
