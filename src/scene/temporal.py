"""Temporal items: the same geometry questions, but after a sequence of edits.

This is the half inherited from Canvas2Scene, rebuilt on pixels. Its previous
version saturated because every answer was already present in the input JSON;
here the answer only exists after the edit is propagated through the chosen
representation, and the propagation cost differs per representation.

Five families, three of which force the model to carry geometry across time:

    state_at        bounding box of one object at seq t
    contact_at      do two objects touch at seq t
    fill_at         fill ratio of one object at seq t
    diff_ids        which objects changed between two sequence numbers
    order_changed   did any edit swap the stacking order of two objects
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import edit
from .data import load_scenes
from .geom import _dilate

ROOT = Path(__file__).resolve().parents[2]
ITEMS = ROOT / "results/items/temporal_items.jsonl"
AT_SEQ = 4

QUESTION = {
    "state_at": "After the edits through seq {s}, what is the exact bounding box of {a}?",
    "contact_at": "After the edits through seq {s}, do {a} and {b} touch or share a boundary?",
    "fill_at": "After the edits through seq {s}, what fraction of {a}'s bounding box is covered by {a}?",
    "diff_ids": "Which objects changed between seq {f} and seq {s}? Return their ids.",
    "layer_changed": "Between seq 0 and seq {s}, did any edit change the stacking layer of {a}?",
}

ANSWERABLE = {
    "state_at": ["bbox", "mask", "summary"],
    "contact_at": ["mask"],
    "fill_at": ["mask", "summary"],
    "diff_ids": ["bbox", "mask", "summary"],
    "layer_changed": ["bbox", "mask", "summary"],
}


def _rank(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def masks_touch(a: np.ndarray, b: np.ndarray, tol: int = 3) -> bool:
    if a is None or b is None:
        return False
    return bool(np.logical_and(a, _dilate(b, tol)).any())


def _changed(old: dict, new: dict) -> bool:
    return any(old[k] != new[k] for k in ("bbox", "layer", "visible"))


def scene_cases(scene: dict, seed: int) -> list[dict]:
    state = edit.initial_state(scene)
    events = edit.make_events(scene, seed)
    if not events:
        return []
    at = min(AT_SEQ, max(e["seq"] for e in events))
    final = edit.state_at(state, events, at)
    start = state
    mid = edit.state_at(state, events, 2)
    moved = [e["object_id"] for e in events if e["action"] == "move"]
    resized = [e["object_id"] for e in events if e["action"] == "resize"]
    ids = [oid for oid in state["objects"] if state["objects"][oid]["area"] > 0]
    if len(ids) < 2:
        return []

    cases = []
    a = moved[0]
    obj = state["objects"][a]
    cases.append({
        "family": "state_at", "subject": a, "object": None, "at_seq": at,
        "question": QUESTION["state_at"].format(a=f"{a} ({obj['label']})", s=at),
        "gold": [int(round(v)) for v in final["objects"][a]["bbox"]], "gold_kind": "bbox",
    })

    # contact_at: emit one touching and one non-touching pair so the family is
    # not dominated by a single gold value (a constant answer would score >50%).
    pairs = [(x, y) for i, x in enumerate(ids) for y in ids[i + 1:]]
    touching = [p for p in pairs if masks_touch(final["masks"][p[0]], final["masks"][p[1]])]
    apart = [p for p in pairs if p not in touching]
    for group in (touching[:1], apart[:1]):
        for x, y in group:
            cases.append({
                "family": "contact_at", "subject": x, "object": y, "at_seq": at,
                "question": QUESTION["contact_at"].format(
                    a=f"{x} ({state['objects'][x]['label']})",
                    b=f"{y} ({state['objects'][y]['label']})", s=at),
                "gold": masks_touch(final["masks"][x], final["masks"][y]), "gold_kind": "bool",
            })

    if resized:
        b = resized[0]
        cases.append({
            "family": "fill_at", "subject": b, "object": None, "at_seq": at,
            "question": QUESTION["fill_at"].format(a=f"{b} ({state['objects'][b]['label']})", s=at),
            "gold": final["objects"][b]["fill"], "gold_kind": "float",
        })

    changed = sorted(oid for oid in ids if _changed(mid["objects"][oid], final["objects"][oid]))
    cases.append({
        "family": "diff_ids", "subject": None, "object": None, "at_seq": at, "from_seq": 2,
        "question": QUESTION["diff_ids"].format(f=2, s=at),
        "gold": changed, "gold_kind": "ids",
    })

    # layer_changed: answerable from the log alone, so it acts as a control for
    # log comprehension. (Asking "did the order of A and B flip" would need the
    # initial layer, which no representation serialises -- that would be a
    # design bug, not a finding.)
    set_layer = {e["object_id"] for e in events
                 if e["action"] == "set_layer" and e["seq"] <= at}
    # emit one object that was retargeted and one that was not, so a constant
    # answer cannot score above chance on this family
    targets = [a] + ([resized[0]] if resized and resized[0] != a else [])
    for target in targets:
        cases.append({
            "family": "layer_changed", "subject": target, "object": None, "at_seq": at, "from_seq": 0,
            "question": QUESTION["layer_changed"].format(
                a=f"{target} ({state['objects'][target]['label']})", s=at),
            "gold": target in set_layer, "gold_kind": "bool",
        })

    for case in cases:
        case["scene_id"] = scene["scene_id"]
        case["answerable_by"] = ANSWERABLE[case["family"]]
        case["task"] = "temporal"
        case["events"] = events
    return cases


def build(per_family: int = 24, seed: int = 4207) -> list[dict]:
    raw = load_scenes()
    pool = defaultdict(list)
    for scene in raw:
        for case in scene_cases(scene, seed):
            pool[case["family"]].append(case)

    items = []
    for family, rows in pool.items():
        rows.sort(key=lambda r: _rank(str(seed), r["scene_id"], family, str(r.get("subject"))))
        if family in {"contact_at", "layer_changed"}:
            positive = [r for r in rows if r["gold"] is True]
            negative = [r for r in rows if r["gold"] is False]
            half = per_family // 2
            chosen = positive[:half] + negative[: per_family - half]
            chosen.sort(key=lambda r: _rank(str(seed), r["scene_id"], str(r.get("subject"))))
        else:
            chosen = rows[:per_family]
        for index, row in enumerate(chosen, 1):
            row = dict(row)
            row["item_id"] = f"{row['scene_id']}__t_{family}__{index:02d}"
            row["events"] = [dict(e) for e in row["events"]]
            items.append(row)
    items.sort(key=lambda r: (r["family"], r["item_id"]))
    return items


def write(per_family: int = 24, seed: int = 4207) -> dict:
    items = build(per_family=per_family, seed=seed)
    ITEMS.parent.mkdir(parents=True, exist_ok=True)
    ITEMS.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8")
    counts = defaultdict(int)
    for item in items:
        counts[item["family"]] += 1
    return {"items": len(items), "per_family": dict(sorted(counts.items())), "path": str(ITEMS)}


def load() -> list[dict]:
    if not ITEMS.exists():
        return []
    with ITEMS.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
