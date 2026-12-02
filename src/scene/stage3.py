"""Stage 3: cross-image questions, direct versus tool-assisted.

Stage 1 is single-image: the question is about the scene as serialised, and the
model's prior plus the text is often enough. Stage 3 is cross-image: the answer
only exists after the edit log is applied, so it cannot be read off the evidence
and must be computed.

The same comparison as stage 1 -- direct LLM versus LLM-routing-plus-tool -- but
now the tool performs the replay, which is exactly the part the model cannot do
in its head. Three primitives, all deterministic over the initial state:

    bbox_at(id, seq)      the object's bounding box after seq
    touch_at(a, b, seq)   do the two regions touch after seq
    fill_at(id, seq)      fill ratio of the object after seq
"""

from __future__ import annotations

import json
from pathlib import Path

from .oracle import _gap, _span_gap, replay

ROOT = Path(__file__).resolve().parents[2]

TOOLS = [
    {"name": "bbox_at", "args": ["id", "seq"], "desc": "bounding box of one object after the edits up to seq"},
    {"name": "touch_at", "args": ["a", "b", "seq"], "desc": "do two regions touch after the edits up to seq"},
    {"name": "fill_at", "args": ["id", "seq"], "desc": "fill ratio (area / box area) after the edits up to seq"},
    {"name": "changed_ids", "args": ["from_seq", "to_seq"], "desc": "ids whose box, area or visibility changed between two seq numbers"},
    {"name": "layer_changed", "args": ["id", "seq"], "desc": "did any edit change the stacking layer of one object up to seq"},
]

FAMILY_TOOL = {
    "state_at": "bbox_at",
    "contact_at": "touch_at",
    "fill_at": "fill_at",
    "diff_ids": "changed_ids",
    "layer_changed": "layer_changed",
}


def catalog(condition: str) -> list[dict]:
    return [] if condition == "pixels" else TOOLS


def _replay_all(state: dict, events: list[dict], at: int) -> dict:
    return {oid: replay("bbox", state, events, oid, at) for oid in state["objects"]}


def answer(condition: str, item: dict, state: dict, proposal: dict | None) -> tuple[dict | None, str]:
    """Execute one tool proposal against the replayed state."""
    if not isinstance(proposal, dict):
        return None, "malformed"
    tool = proposal.get("tool")
    args = proposal.get("args") or {}
    allowed = {t["name"] for t in catalog(condition)}
    if tool in (None, "", "none"):
        return ({"answer": "unknown"}, "no_tool") if item["family"] == "layer_changed" else (None, "no_tool_wrong")
    if tool not in allowed:
        return None, "not_available"

    events, at = item["events"], item["at_seq"]
    family = item["family"]

    if tool == "bbox_at":
        oid = args.get("id") or args.get("a")
        if oid not in state["objects"]:
            return None, "bad_args"
        seq = int(args.get("seq", at))
        rep = replay("bbox", state, events, oid, seq)
        if family == "state_at":
            return {"bbox": [int(round(v)) for v in rep["bbox"]]}, "ok"
        return None, "uninterpretable"

    if tool == "touch_at":
        a, b = args.get("a"), args.get("b")
        if a not in state["objects"] or b not in state["objects"]:
            return None, "bad_args"
        seq = int(args.get("seq", at))
        ra = replay("bbox", state, events, a, seq)
        rb = replay("bbox", state, events, b, seq)
        if family == "contact_at":
            hit = _span_gap(ra["spans"], rb["spans"]) <= 3 if condition == "mask" else _gap(ra["bbox"], rb["bbox"]) <= 4
            return {"answer": "yes" if hit else "no"}, "ok"
        return None, "uninterpretable"

    if tool == "fill_at":
        oid = args.get("id")
        if oid not in state["objects"]:
            return None, "bad_args"
        seq = int(args.get("seq", at))
        rep = replay("summary", state, events, oid, seq)
        box = rep["bbox"]
        box_area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
        if family == "fill_at":
            return {"fill_ratio": round(min(1.0, rep["area"] / box_area), 4)}, "ok"
        return None, "uninterpretable"

    if tool == "layer_changed":
        oid = args.get("id")
        seq = int(args.get("seq", at))
        if family != "layer_changed":
            return None, "uninterpretable"
        hit = any(e["action"] == "set_layer" and e["object_id"] == oid and e["seq"] <= seq for e in events)
        return {"answer": "yes" if hit else "no"}, "ok"

    if tool == "changed_ids":
        frm = int(args.get("from_seq", item.get("from_seq", 2)))
        to = int(args.get("to_seq", at))
        out = []
        for oid in state["objects"]:
            before = replay("bbox", state, events, oid, frm)
            after = replay("bbox", state, events, oid, to)
            if (before["bbox"] != after["bbox"] or before["visible"] != after["visible"]
                    or before["layer"] != after["layer"]):
                out.append(oid)
        if family == "diff_ids":
            return {"ids": sorted(out)}, "ok"
        return None, "uninterpretable"

    return None, "uninterpretable"
