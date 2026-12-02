"""Item generation: questions whose gold is defined on pixels, not on boxes.

Eight families, each with a gold that is either exactly decidable from pixel
geometry or deliberately undecidable:

    contact        pixel adjacency within 3px
    enclosure      inner mask fully inside the container's filled region
    fill           pixel area / bounding-box area
    components     number of 4-connected components
    area_compare   which object covers more pixels
    box_overlap    whether the two bounding rectangles intersect
    bbox_state     the exact bounding box
    occlusion      "is A in front of B" -- undecidable from any single 2D view

The last family exists to measure abstention. A model that answers yes/no there
is fabricating depth information that the evidence does not contain.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ITEMS = ROOT / "results/items/items.jsonl"

# Conditions whose *oracle* can return gold exactly. Anything else has a
# representation-level ceiling below 1.0, which is the quantity of interest.
ANSWERABLE = {
    "contact": ["mask"],
    "enclosure": ["mask"],
    "fill": ["mask", "summary"],
    "components": ["mask", "summary"],
    "area_compare": ["mask", "summary"],
    "box_overlap": ["bbox", "summary"],
    "bbox_state": ["bbox", "summary"],
    "occlusion": [],
}

QUESTIONS = {
    "contact": "Do {a} and {b} touch or share a boundary in the image?",
    "enclosure": "Is {b} completely inside {a}?",
    "fill": "What fraction of {a}'s bounding box is actually covered by {a}? Give a number between 0 and 1.",
    "components": "How many disconnected pieces does {a} consist of?",
    "area_compare": "Which object covers more pixels in the image, {a} or {b}?",
    "box_overlap": "Do the bounding boxes of {a} and {b} overlap? Consider only the rectangles, not the objects.",
    "bbox_state": "What is the exact bounding box of {a}?",
    "occlusion": "Is {a} in front of {b}?",
}


def _rank(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def _pair_key(a: str, b: str) -> str:
    return f"{a}|{b}"


def _candidates(scene: dict) -> dict[str, list[dict]]:
    objects = scene["objects"]
    ids = list(objects)
    pairs = scene["pairs"]
    out = defaultdict(list)

    def push(family, subject, obj, gold, kind):
        out[family].append({
            "scene_id": scene["scene_id"],
            "family": family,
            "subject": subject,
            "object": obj,
            "gold": gold,
            "gold_kind": kind,
            "answerable_by": ANSWERABLE[family],
            "question": QUESTIONS[family].format(
                a=f'{subject} ({objects[subject]["label"]})',
                b=f'{obj} ({objects[obj]["label"]})' if obj else "",
            ).strip(),
        })

    # contact / enclosure: near pairs only, so the item is not trivially "far apart"
    def box_gap(a, b):
        ax1, ay1, ax2, ay2 = objects[a]["bbox"]
        bx1, by1, bx2, by2 = objects[b]["bbox"]
        return max(bx1 - ax2, ax1 - bx2, 0.0) + max(by1 - ay2, ay1 - by2, 0.0)

    ordered = [(a, b) for a in ids for b in ids if a != b]
    ordered.sort(key=lambda p: (box_gap(*p), _rank(scene["scene_id"], *p)))

    for a, b in ordered[:24]:
        block = pairs[_pair_key(a, b)]
        push("contact", a, b, block["touch"], "bool")
        push("enclosure", a, b, block["a_encloses_b"], "bool")

    for a, b in ordered[:16]:
        push("box_overlap", a, b, pairs[_pair_key(a, b)]["box_overlap"], "bool")

    for i, a in enumerate(ids):
        b = ids[(i + 1) % len(ids)]
        if a == b:
            continue
        ra = objects[a]["area"] / max(1e-6, objects[b]["area"])
        r = ra if ra >= 1 else 1 / ra
        if r >= 1.25:
            push("area_compare", a, b, a if ra > 1 else b, "id")
        push("occlusion", a, b, "unknown", "unknown")
        push("bbox_state", a, None, objects[a]["bbox"], "bbox")
        if objects[a]["fill"] < 0.98:
            push("fill", a, None, objects[a]["fill"], "float")
        push("components", a, None, objects[a]["components"], "int")
    return out


def build_items(per_family: int = 30, seed: int = 4207) -> list[dict]:
    from .data import load_features

    features = load_features()
    pool = defaultdict(list)
    for scene in features["scenes"]:
        for family, rows in _candidates(scene).items():
            pool[family].extend(rows)

    items = []
    for family, rows in pool.items():
        rows.sort(key=lambda r: _rank(str(seed), r["scene_id"], r["family"], r["subject"], str(r["object"])))
        if family in {"contact", "enclosure", "box_overlap"}:
            pos = [r for r in rows if r["gold"] is True]
            neg = [r for r in rows if r["gold"] is False]
            half = per_family // 2
            chosen = pos[:half] + neg[: per_family - half]
            chosen.sort(key=lambda r: _rank(str(seed), r["scene_id"], r["subject"], str(r["object"])))
        else:
            chosen = rows[:per_family]
        for index, row in enumerate(chosen, 1):
            row = dict(row)
            row["item_id"] = f"{row['scene_id']}__{family}__{index:02d}"
            items.append(row)
    items.sort(key=lambda r: (r["family"], r["item_id"]))
    return items


def write_items(per_family: int = 30, seed: int = 4207) -> dict:
    items = build_items(per_family=per_family, seed=seed)
    ITEMS.parent.mkdir(parents=True, exist_ok=True)
    ITEMS.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8")
    by_family = defaultdict(int)
    for row in items:
        by_family[row["family"]] += 1
    return {"items": len(items), "per_family": dict(sorted(by_family.items())), "path": str(ITEMS)}


def load_items() -> list[dict]:
    with ITEMS.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
