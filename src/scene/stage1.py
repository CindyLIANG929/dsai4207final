"""Scene features, the predicate taxonomy, and the legacy family items.

This module started as "stage 1: relation triples on a 400-scene PSG subset",
with a coarse 8-way task and a fine 56-way task. The 56-way task is gone -- it
mixed two axes (where the objects are vs what they are doing) into one number --
and the two relation axes now live in `relation_axes.py`, where each is asked on
its own.

What is still used from here:

    DATASET / build_features   the cached geometry every axis reads
    LAYOUT_OF / COARSE         predicate -> four-class layout, the coarse gold
    SEMANTIC / VERB_FAMILY     the action axis, for the decomposition
    _rank                      deterministic sampling key (sha256, not random.seed)
    build_items                the family-level items behind results/predictions

Everything below `write()` is kept so the earlier 352-item tables can still be
regenerated; nothing in the v2 report reads it.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .data import load_scenes
from .geom import ObjectShape, decode_segment_map

ROOT = Path(__file__).resolve().parents[2]
DATASET = ROOT / "data/psg400"
FEATURES = DATASET / "features.json"

SPATIAL = {"over", "in front of", "beside", "on", "in", "attached to", "hanging from",
           "painted on", "walking on", "running on", "standing on", "lying on", "sitting on",
           "flying over", "touching", "enclosing", "leaning on", "parked on", "driving on"}

COARSE = {
    "over": "above", "flying over": "above",
    "in front of": "front",
    "beside": "beside",
    "on": "on", "standing on": "on", "sitting on": "on", "lying on": "on",
    "walking on": "on", "running on": "on", "parked on": "on", "driving on": "on",
    "painted on": "on", "leaning on": "on", "attached to": "on", "hanging from": "on",
    "in": "in", "enclosing": "in",
    "touching": "touching",
}

# Two orthogonal axes. `COARSE` (below) is the positional axis; `SEMANTIC` is the
# action/posture axis. "sitting on" is (on, sitting): a layout plus a posture, so
# scoring it as one label confuses two different failures.
SEMANTIC = {
    "over": "none", "in front of": "none", "beside": "none", "on": "none",
    "in": "none", "touching": "none",
    "attached to": "attached", "hanging from": "hanging", "painted on": "painted",
    "leaning on": "leaning", "enclosing": "enclosing",
    "standing on": "standing", "sitting on": "sitting", "lying on": "lying",
    "walking on": "walking", "running on": "running", "driving on": "driving",
    "parked on": "parked", "flying over": "flying", "jumping over": "jumping",
    "jumping from": "jumping", "falling off": "falling", "going down": "descending",
    "crossing": "crossing", "on back of": "carrying_back",
    "wearing": "wearing", "holding": "holding", "carrying": "carrying",
    "looking at": "looking", "guiding": "guiding", "kissing": "kissing",
    "eating": "eating", "drinking": "drinking", "feeding": "feeding",
    "biting": "biting", "catching": "catching", "picking": "picking",
    "playing with": "playing", "chasing": "chasing", "climbing": "climbing",
    "cleaning": "cleaning", "playing": "playing", "pushing": "pushing",
    "pulling": "pulling", "opening": "opening", "cooking": "cooking",
    "talking to": "talking", "throwing": "throwing", "slicing": "slicing",
    "driving": "driving", "riding": "riding", "about to hit": "impact",
    "kicking": "kicking", "swinging": "swinging", "entering": "entering",
    "exiting": "exiting",
}

SEMANTIC_CHOICES = sorted({v for v in SEMANTIC.values() if v != "none"})

# Coarse classes that coordinates cannot separate. `on`, `in` and `touching` share
# one geometric signature (centroid inside the other box 0.64 / 0.74 / 0.42, IoU
# 0.15 / 0.17 / 0.18), so a coordinate reader gives all of them to the majority
# class and `in` collapses to 1.5%. Merging them is what the evidence supports.
POSITIONAL_COLLAPSE = {"above": "above", "below": "below", "beside": "beside",
                       "on": "overlap", "in": "overlap", "touching": "overlap",
                       "front": "front", "other": "other"}
# Four classes. Stage 1 never sees `below` because PSG has no `under` predicate,
# but stage 2 derives its gold geometrically and `below` does occur there -- so the
# vocabulary is shared and each stage samples what its own gold contains.
POSITIONAL_CHOICES = ["above", "below", "beside", "overlap"]
UNDECIDABLE = {"front"}          # needs depth, not coordinates

# Annotation predicate -> the four classes a coordinate reader can actually tell
# apart. Everything that means "supported by / inside / in contact with" lands in
# `overlap`, because those three share one geometric signature (see PROTOCOL).
LAYOUT_OF = {}
for _pred, _class in COARSE.items():
    LAYOUT_OF[_pred] = POSITIONAL_COLLAPSE[_class]
LAYOUT_OF.update({"jumping over": "above", "on back of": "overlap"})
EXCLUDED_PREDICATES = {"in front of", "crossing", "going down", "falling off"} | {
    p for p, c in COARSE.items() if c == "other"}

# 47 action labels are PSG's verb list, not a semantics. Collapse to verb families
# so that "driving" and "driving on" are not counted as different answers.
VERB_FAMILY = {
    "sitting": "posture", "standing": "posture", "lying": "posture",
    "walking": "motion", "running": "motion", "driving": "motion", "riding": "motion",
    "flying": "motion", "jumping": "motion", "crossing": "motion", "entering": "motion",
    "exiting": "motion", "descending": "motion", "falling": "motion",
    "holding": "hold", "carrying": "hold", "carrying_back": "hold", "picking": "hold",
    "catching": "hold",
    "attached": "attach", "hanging": "attach", "painted": "attach", "leaning": "attach",
    "enclosing": "attach", "parked": "attach",
    "pushing": "force", "pulling": "force", "throwing": "force", "kicking": "force",
    "swinging": "force", "slicing": "force", "opening": "force", "cleaning": "force",
    "cooking": "force", "impact": "force",
    "looking": "perception",
    "talking": "social", "kissing": "social", "guiding": "social",
    "eating": "consume", "drinking": "consume", "feeding": "consume", "biting": "consume",
    "playing": "play", "chasing": "play", "climbing": "play",
    "wearing": "wear",
}


def collapse_positional(value: str | None) -> str | None:
    if value is None:
        return None
    return POSITIONAL_COLLAPSE.get(value, value)


def collapse_semantic(value: str | None) -> str | None:
    if value is None or value == "none":
        return value
    return VERB_FAMILY.get(value, value)

GENERIC = {"over", "beside", "on", "in", "in front of", "touching", "attached to", "hanging from"}

COARSE_CHOICES = ["above", "below", "beside", "on", "in", "in front of", "touching", "other"]

# The 56 relationship predicates PSG ships with (index 0 is background).
PREDICATES = [
    "over", "in front of", "beside", "on", "in", "attached to", "hanging from", "on back of",
    "falling off", "going down", "painted on", "walking on", "running on", "crossing",
    "standing on", "lying on", "sitting on", "flying over", "jumping over", "jumping from",
    "wearing", "holding", "carrying", "looking at", "guiding", "kissing", "eating", "drinking",
    "feeding", "biting", "catching", "picking", "playing with", "chasing", "climbing",
    "cleaning", "playing", "touching", "pushing", "pulling", "opening", "cooking",
    "talking to", "throwing", "slicing", "driving", "riding", "parked on", "driving on",
    "about to hit", "kicking", "swinging", "entering", "exiting", "enclosing", "leaning on",
]

GENERIC_ANSWER = {"above": "over", "below": "over", "beside": "beside", "on": "on",
                  "in": "in", "front": "in front of", "touching": "touching", "other": "unknown"}


def load_dataset() -> list[dict]:
    """The 400-scene PSG subset used by stages 1 and 2."""
    return load_scenes(DATASET / "scenes.jsonl")


def _rank(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def build_features(force: bool = False) -> dict:
    if FEATURES.exists() and not force:
        return json.loads(FEATURES.read_text(encoding="utf-8"))
    scenes = []
    for scene in load_scenes(DATASET / "scenes.jsonl"):
        seg = decode_segment_map(ROOT / scene["provenance"]["mask_path"])
        objects = {}
        for obj in scene["objects"]:
            shape = ObjectShape(obj, seg)
            objects[obj["id"]] = {
                "id": obj["id"], "label": obj["label"], "bbox": shape.bbox,
                "area": round(shape.area, 1), "fill": round(shape.fill, 4),
                "components": shape.components,
                "centroid": [round(v, 1) for v in shape.centroid],
                "extent": [round(v, 1) for v in shape.extent],
                "spans": shape.span_table(12),
                "isthing": obj.get("isthing", True),
            }
        scenes.append({
            "scene_id": scene["scene_id"], "width": scene["width"], "height": scene["height"],
            "image_path": scene["provenance"]["image_path"],
            "objects": objects, "relations": scene["official_relations"],
        })
    payload = {"scenes": scenes}
    FEATURES.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def _span_gap(a_spans, b_spans) -> float:
    best = float("inf")
    for ay, ax1, ax2 in a_spans:
        for by, bx1, bx2 in b_spans:
            dx = max(0, max(ax1 - bx2, bx1 - ax2))
            dy = abs(ay - by)
            best = min(best, (dx * dx + dy * dy) ** 0.5)
    return best


def rule_coarse(scene: dict, subject: str, obj: str, condition: str = "bbox") -> str:
    """Geometry-only judgement over the four decidable classes.

    Order matters and is fixed a priori:
      overlap  support (subject's bottom on the object's top), or the subject sits
               inside the object, or the boundaries are within 4px. These three
               used to be separate classes; coordinates cannot separate them.
      above    subject clearly higher, with horizontal overlap
      below    the mirror case
      beside   lateral offset
    """
    s = scene["objects"][subject]
    o = scene["objects"][obj]
    sb, ob = s["bbox"], o["bbox"]
    sc, oc = s["centroid"], o["centroid"]
    h_obj = max(1.0, ob[3] - ob[1])
    w_obj = max(1.0, ob[2] - ob[0])
    inter_x = max(0.0, min(sb[2], ob[2]) - max(sb[0], ob[0]))
    inter_y = max(0.0, min(sb[3], ob[3]) - max(sb[1], ob[1]))
    inside = (sc[0] > ob[0] and sc[0] < ob[2] and sc[1] > ob[1] and sc[1] < ob[3])

    if condition == "mask" and s.get("spans") and o.get("spans"):
        gap = _span_gap(s["spans"], o["spans"])
    else:
        gap = max(sb[0] - ob[2], ob[0] - sb[2], sb[1] - ob[3], ob[1] - sb[3], 0.0)

    support = (inter_x > 0.2 * min(sb[2] - sb[0], w_obj)
               and abs(sb[3] - ob[1]) <= 0.12 * h_obj)
    if support or (inside and o["area"] > 1.2 * s["area"]) or gap <= 4.0:
        return "overlap"
    if sc[1] < oc[1] - 0.1 * scene["height"] and inter_x > 0:
        return "above"
    if sc[1] > oc[1] + 0.1 * scene["height"] and inter_x > 0:
        return "below"
    if abs(sc[0] - oc[0]) > 0.05 * scene["width"] and inter_y > 0:
        return "beside"
    return "overlap"


def level(gold: str, pred: str) -> str:
    if pred in (None, "", "unknown", "none"):
        return "unknown"
    if pred == gold:
        return "exact"
    g, p = COARSE.get(gold), COARSE.get(pred)
    if g is not None and p is not None and g == p:
        return "too_specific" if pred not in GENERIC else "too_general"
    return "wrong"


def build_items(per_class: int = 12, per_family: int = 6,
                seed: int = 4207) -> tuple[list[dict], list[dict]]:
    """Balanced positional items (4 classes) and semantic items (10 families).

    The 56-way task is gone: asking for a predicate mixed the two axes, and a
    single number could not say which of them failed. Each axis is now asked on
    its own, with a label set narrow enough for the answer to mean something.
    """
    features = build_features()
    layout_pool, verb_pool = defaultdict(list), defaultdict(list)
    for scene in features["scenes"]:
        for rel in scene["relations"]:
            pred = rel["predicate"]
            layout = LAYOUT_OF.get(pred) if pred not in EXCLUDED_PREDICATES else None
            family = VERB_FAMILY.get(SEMANTIC.get(pred, "none"))
            if layout is None and family is None:
                continue
            base = {
                "scene_id": scene["scene_id"], "subject": rel["subject_id"], "object": rel["object_id"],
                "gold_layout": layout, "predicate": pred,
                "subject_label": scene["objects"][rel["subject_id"]]["label"],
                "object_label": scene["objects"][rel["object_id"]]["label"],
            }
            if layout is not None:
                layout_pool[layout].append(base)
            if family:
                item = dict(base)
                item["gold_semantic"] = family
                verb_pool[family].append(item)

    def take(pool, count, task, question):
        items = []
        for label, rows in sorted(pool.items()):
            rows.sort(key=lambda r: _rank(str(seed), r["scene_id"], r["subject"], r["object"]))
            for index, row in enumerate(rows[:count], 1):
                item = dict(row)
                item["item_id"] = f'{row["scene_id"]}__{task}__{index:02d}'
                item["task"] = task
                item["gold"] = label
                item["question"] = question(row)
                items.append(item)
        return items

    layout_items = take(
        layout_pool, per_class, "layout",
        lambda r: (f'Which describes how {r["subject"]} ({r["subject_label"]}) relates to '
                   f'{r["object"]} ({r["object_label"]})?'))
    semantic_items = take(
        verb_pool, per_family, "semantic",
        lambda r: (f'What is {r["subject"]} ({r["subject_label"]}) doing to or with '
                   f'{r["object"]} ({r["object_label"]})?'))
    return layout_items, semantic_items


def two_axis(rows: list[dict]) -> dict:
    """Score the fine task on the positional and semantic axes separately."""
    latest = {}
    for row in rows:
        if row["task"] != "fine":
            continue
        key = (row["method"], row["condition"], row["item_id"])
        if row.get("error") and key in latest and not latest[key].get("error"):
            continue
        latest[key] = row
    cells = defaultdict(lambda: {"n": 0, "pos": 0, "sem_n": 0, "sem": 0,
                                 "both": 0, "pos_only": 0, "sem_only": 0, "neither": 0})
    for row in latest.values():
        gold, pred = row["gold_fine"], row.get("pred")
        block = cells[(row["method"], row["condition"])]
        block["n"] += 1
        pos_ok = pred is not None and COARSE.get(pred) == COARSE.get(gold)
        block["pos"] += int(pos_ok)
        # the semantic axis only means something where the gold carries an action
        # or posture; otherwise "none" would get a free pass on pure layouts
        if SEMANTIC.get(gold, "none") == "none":
            continue
        sem_ok = pred is not None and SEMANTIC.get(pred, "none") == SEMANTIC.get(gold, "none")
        block["sem_n"] += 1
        block["sem"] += int(sem_ok)
        if pos_ok and sem_ok:
            block["both"] += 1
        elif pos_ok:
            block["pos_only"] += 1
        elif sem_ok:
            block["sem_only"] += 1
        else:
            block["neither"] += 1
    out = {}
    for key, b in cells.items():
        n = max(1, b["n"])
        m = max(1, b["sem_n"])
        out["|".join(key)] = {
            "n": b["n"],
            "positional": round(b["pos"] / n, 4),
            "semantic": round(b["sem"] / m, 4),
            "both": round(b["both"] / m, 4),
            "positional_only": round(b["pos_only"] / m, 4),
            "semantic_only": round(b["sem_only"] / m, 4),
            "neither": round(b["neither"] / m, 4),
            "semantic_items": b["sem_n"],
        }
    return out


def breakdown(rows: list[dict]) -> dict:
    """Split fine-task accuracy into "got the layout" and "named it precisely".

    layout  = predicted coarse class equals the gold coarse class
    precise = exact predicate match, restricted to gold predicates that are
              specific (not one of the generic members like `on` or `beside`)
    joint   = among layout-correct items, how often the predicate was exact
    """
    latest = {}
    for row in rows:
        if row["task"] != "fine":
            continue
        key = (row["method"], row["condition"], row["item_id"])
        if row.get("error") and key in latest and not latest[key].get("error"):
            continue
        latest[key] = row
    cells = defaultdict(lambda: {"n": 0, "layout": 0, "specific_n": 0, "specific_ok": 0,
                                 "joint_n": 0, "joint_ok": 0})
    for row in latest.values():
        pred = row.get("pred")
        gold = row["gold_fine"]
        block = cells[(row["method"], row["condition"])]
        block["n"] += 1
        layout_ok = pred is not None and COARSE.get(pred) == COARSE.get(gold)
        block["layout"] += int(layout_ok)
        if gold not in GENERIC and COARSE.get(gold) is not None:
            block["specific_n"] += 1
            block["specific_ok"] += int(pred == gold)
            if layout_ok:
                block["joint_n"] += 1
                block["joint_ok"] += int(pred == gold)
    out = {}
    for key, b in cells.items():
        out["|".join(key)] = {
            "n": b["n"],
            "layout": round(b["layout"] / b["n"], 4) if b["n"] else None,
            "specific": round(b["specific_ok"] / b["specific_n"], 4) if b["specific_n"] else None,
            "joint": round(b["joint_ok"] / b["joint_n"], 4) if b["joint_n"] else None,
        }
    return out


def summarise(rows: list[dict]) -> dict:
    """Per (method, condition, task): exact rate and the level distribution."""
    # keep the last successful row per (method, condition, task, item)
    latest = {}
    for row in rows:
        key = (row["method"], row["condition"], row["task"], row["item_id"])
        if row.get("error") and key in latest and not latest[key].get("error"):
            continue
        latest[key] = row
    out = defaultdict(lambda: Counter())
    for row in latest.values():
        key = (row["method"], row["condition"], row["task"])
        if row.get("level"):
            level = row["level"]
        elif row.get("pred") in (None, "", "unknown", "none"):
            level = "unknown"
        else:
            level = "exact" if row["correct"] else "wrong"
        out[key][level] += 1
    table = {}
    for key, counts in out.items():
        total = sum(counts.values())
        table["|".join(key)] = {
            "n": total,
            "exact": round(counts["exact"] / total, 4) if total else None,
            "too_general": round(counts["too_general"] / total, 4),
            "too_specific": round(counts["too_specific"] / total, 4),
            "wrong": round(counts["wrong"] / total, 4),
            "unknown": round(counts["unknown"] / total, 4),
        }
    table["_n_rows"] = len(latest)
    return table


def write(per_class: int = 12, per_family: int = 6, seed: int = 4207) -> dict:
    layout_items, semantic_items = build_items(per_class=per_class, per_family=per_family, seed=seed)
    path = ROOT / "results/items/stage1_items.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = layout_items + semantic_items
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return {
        "items": len(rows), "layout": len(layout_items), "semantic": len(semantic_items),
        "layout_by_class": dict(Counter(r["gold"] for r in layout_items)),
        "semantic_by_family": dict(Counter(r["gold"] for r in semantic_items)),
    }

# ---------------------------------------------------------------- decomposition
# A predicate carries two kinds of information: where the two things are
# (layout) and what they are doing (semantics). "sitting on" and "standing on"
# share the layout `on` but differ in semantics, so a method can be right about
# the layout and wrong about the relation. These two rates separate that.

def layout_ok(gold: str, pred: str) -> bool:
    """Same coarse spatial class, regardless of specificity."""
    if pred in (None, "", "unknown", "none"):
        return False
    return COARSE.get(pred) is not None and COARSE.get(pred) == COARSE.get(gold)


def is_specific(pred: str) -> bool:
    """True when the gold predicate says more than the bare layout."""
    return pred not in GENERIC


def decompose(rows: list[dict]) -> dict:
    """Layout accuracy vs exactness, on the same items, plus the conditional."""
    latest = {}
    for row in rows:
        key = (row["method"], row["condition"], row["item_id"])
        if row.get("error") and key in latest and not latest[key].get("error"):
            continue
        latest[key] = row

    buckets = defaultdict(list)
    for row in latest.values():
        buckets[(row["method"], row["condition"])].append(row)

    out = {}
    for (method, condition), group in buckets.items():
        n = len(group)
        layout = sum(1 for r in group if layout_ok(r["gold_fine"], r["pred"]))
        exact = sum(1 for r in group if r["pred"] == r["gold_fine"])
        specific = [r for r in group if is_specific(r["gold_fine"])]
        spec_exact = sum(1 for r in specific if r["pred"] == r["gold_fine"])
        spec_layout = [r for r in specific if layout_ok(r["gold_fine"], r["pred"])]
        out[f"{method}|{condition}"] = {
            "n": n,
            "layout": round(layout / n, 4),
            "exact": round(exact / n, 4),
            "n_specific": len(specific),
            "semantic": round(spec_exact / len(specific), 4) if specific else None,
            "exact_given_layout": round(exact / layout, 4) if layout else None,
            "semantic_given_layout": (round(spec_exact / len(spec_layout), 4) if spec_layout else None),
            "layout_wasted": round(len(spec_layout) / len(specific), 4) if specific else None,
        }
    return out


# ---------------------------------------------------------------- relations
# The unit of evaluation is one annotated relation, asked in PSG's own words and
# scored at three levels. Sampling is balanced over the seven published families
# rather than over the collapsed layout, so no family is under-represented.

def build_relation_items(per_family: int = 8, seed: int = 4207) -> list[dict]:
    from .taxonomy import FAMILY_OF, GROUPS, LAYOUT_OF

    features = build_features()
    pool = defaultdict(list)
    for scene in features["scenes"]:
        for rel in scene["relations"]:
            pred = rel["predicate"]
            fam = FAMILY_OF.get(pred)
            if fam is None:
                continue
            pool[fam].append({
                "scene_id": scene["scene_id"], "subject": rel["subject_id"], "object": rel["object_id"],
                "gold": pred, "gold_family": fam, "gold_layout": LAYOUT_OF.get(pred),
                "subject_label": scene["objects"][rel["subject_id"]]["label"],
                "object_label": scene["objects"][rel["object_id"]]["label"],
            })

    items = []
    for fam in GROUPS:
        rows = sorted(pool.get(fam, []),
                      key=lambda r: _rank(str(seed), r["scene_id"], r["subject"], r["object"]))
        for index, row in enumerate(rows[:per_family], 1):
            item = dict(row)
            item["item_id"] = f'{row["scene_id"]}__rel__{index:02d}'
            item["task"] = "relation"
            item["question"] = (
                f'Which relation holds between {row["subject"]} ({row["subject_label"]}) and '
                f'{row["object"]} ({row["object_label"]})?')
            items.append(item)
    return items


def write_relations(per_family: int = 8, seed: int = 4207) -> dict:
    items = build_relation_items(per_family=per_family, seed=seed)
    path = ROOT / "results/items/stage1_items.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8")
    return {
        "items": len(items),
        "by_family": dict(Counter(i["gold_family"] for i in items)),
        "by_predicate": dict(Counter(i["gold"] for i in items)),
    }
