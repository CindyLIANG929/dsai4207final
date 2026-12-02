"""Stage 2: the same triples, asked after an edit sequence.

Stage 1 asks about the scene as given. Stage 2 gives the *initial* serialisation
plus a log of six edits and asks what the spatial relation is *now*. Nothing
about the question changes except the time it refers to -- so any drop is the
cost of propagation, not of the question.

The gold is measured on the mask at t by the same fixed geometric function used
for the initial state, so "did the relation change" is a property of the edit,
not of an annotator. That keeps the task well posed: PSG's semantic predicates
(`holding`, `riding`) cannot be re-annotated after an edit, so only the layout
axis is in scope here.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from . import edit, stage1
from .data import load_scenes

ROOT = Path(__file__).resolve().parents[2]
ITEMS = ROOT / "results/items/stage2_items.jsonl"
WIDE = ROOT / "results/items/stage2_items_wide.jsonl"
AT_SEQ = 4


def _rank(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def layout_of_boxes(sb, ob) -> str:
    """Four-class layout from two boxes, the same collapse stage 1 scores against.

    Disjoint on the y axis is above/below; anything else that does not intersect
    is beside. This is a definition, not a fit, so the gold of a replayed state is
    recomputed rather than annotated.
    """
    if min(sb[2], ob[2]) > max(sb[0], ob[0]) and min(sb[3], ob[3]) > max(sb[1], ob[1]):
        return "overlap"
    if sb[3] <= ob[1]:
        return "above"
    if ob[3] <= sb[1]:
        return "below"
    return "beside"


def _as_scene(state: dict) -> dict:
    return {"width": state["canvas"][0], "height": state["canvas"][1], "objects": state["objects"]}


def build(per_scene: int = 6, scenes: int = 400, seed: int = 4207, scale: float = 3.0) -> list[dict]:
    """Balanced over (gold layout, changed). Both axes are needed: PSG pairs are
    mostly nested, so an unbalanced sample is 80% `overlap` that never moves, and
    a constant answer scores well. `per_scene` is now the cap per cell."""
    raw = load_scenes(stage1.DATASET / "scenes.jsonl")[:scenes]
    buckets: dict[tuple[str, bool], list[dict]] = defaultdict(list)
    for scene in raw:
        labels = {obj["id"]: obj["label"] for obj in scene["objects"]}
        state = edit.initial_state(scene)
        events = edit.make_events(scene, seed, scale=scale)
        if not events:
            continue
        final = edit.state_at(state, events, AT_SEQ)
        seen_pairs: set[tuple[str, str]] = set()
        for rel in scene.get("official_relations") or scene.get("relations", []):
            if rel["predicate"] not in stage1.COARSE:
                continue
            s, o = rel["subject_id"], rel["object_id"]
            if (s, o) in seen_pairs:
                continue  # several predicates per pair map to one coarse gold
            seen_pairs.add((s, o))
            if s not in final["objects"] or o not in final["objects"]:
                continue
            if s not in state["objects"] or o not in state["objects"]:
                continue
            gold = layout_of_boxes(final["objects"][s]["bbox"], final["objects"][o]["bbox"])
            before = layout_of_boxes(state["objects"][s]["bbox"], state["objects"][o]["bbox"])
            buckets[(gold, gold != before)].append({
                "stage": 2, "task": "dynamic_triple",
                "item_id": f'{scene["scene_id"]}__s2__{s}__{o}',
                "scene_id": scene["scene_id"], "subject": s, "object": o,
                "subject_label": labels[s], "object_label": labels[o],
                "at_seq": AT_SEQ, "events": [dict(e) for e in events],
                "gold": gold, "gold_kind": "coarse", "before": before,
                "changed": gold != before,
                "question": (f"After the edits through seq {AT_SEQ}, what is the spatial relation "
                             f"between {s} ({labels[s]}) and {o} ({labels[o]})?"),
            })
    items = []
    for key in sorted(buckets, key=lambda k: (k[0], k[1])):
        rows = sorted(buckets[key], key=lambda r: _rank(str(seed), r["item_id"]))
        items.extend(rows[:per_scene])
    return items


def write(per_scene: int = 6, scenes: int = 400, seed: int = 4207, force: bool = False) -> dict:
    """Build the item set once. Replaying masks for 400 scenes costs minutes, so
    the result is cached and keyed on the parameters that produced it."""
    key = {"per_scene": per_scene, "scenes": scenes, "seed": seed, "v": 2}
    meta = ITEMS.with_suffix(".meta.json")
    if ITEMS.exists() and meta.exists() and not force:
        try:
            if json.loads(meta.read_text(encoding="utf-8")) == key:
                cached = load()
                return {"items": len(cached), "changed": sum(1 for i in cached if i["changed"]),
                        "unchanged": sum(1 for i in cached if not i["changed"]),
                        "by_gold": dict(Counter(i["gold"] for i in cached)),
                        "path": str(ITEMS), "cached": True}
        except json.JSONDecodeError:
            pass
    items = build(per_scene=per_scene, scenes=scenes, seed=seed)
    # balance the two halves: "always unchanged" would otherwise be a free 70%
    flipped = [i for i in items if i["changed"]]
    steady = [i for i in items if not i["changed"]]
    flipped.sort(key=lambda i: _rank(str(seed), i["item_id"]))
    steady.sort(key=lambda i: _rank(str(seed), i["item_id"]))
    keep = min(len(flipped), len(steady), 24)
    items = flipped[:keep] + steady[:keep]
    items.sort(key=lambda i: i["item_id"])
    ITEMS.parent.mkdir(parents=True, exist_ok=True)
    ITEMS.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8")
    meta.write_text(json.dumps(key), encoding="utf-8")
    return {
        "items": len(items),
        "changed": sum(1 for i in items if i["changed"]),
        "unchanged": sum(1 for i in items if not i["changed"]),
        "by_gold": dict(Counter(i["gold"] for i in items)),
        "path": str(ITEMS),
    }


def build_wide(scenes: int = 400, seed: int = 4207, scale: float = 3.0) -> list[dict]:
    """Use every scene that can produce a changed pair, instead of 24+24.

    A balanced 4-class x changed design is impossible here: across all 400 scenes
    only 9 `overlap` pairs actually change under the edits, so the binding cell is
    `overlap|changed`. What the pool does support is "all changed pairs, plus the
    same number of unchanged ones from other scenes" -- 216 items over ~190 scenes,
    4.5x the 48-item set and about half the confidence interval on each cell.
    """
    pool = build(per_scene=10 ** 6, scenes=scenes, seed=seed, scale=scale)
    cells: dict[tuple[str, bool], list[dict]] = defaultdict(list)
    for item in pool:
        cells[(item["gold"], item["changed"])].append(item)
    for rows in cells.values():
        rows.sort(key=lambda i: _rank(str(seed), i["item_id"]))

    # 每个类别取 min(变化, 未变) 条，保证「变化 vs 未变」在类内比较，
    # 不让 overlap（易）集中在未变、above/below（难）集中在变化
    out = []
    for gold in sorted({k[0] for k in cells}):
        ch = cells.get((gold, True), [])
        st = cells.get((gold, False), [])
        k = min(len(ch), len(st))
        if not k:
            continue
        take_ch = ch[:k]
        out.extend(take_ch)
        used = {i["scene_id"] for i in take_ch}
        # 未变样本优先从没被用过的场景取，取不满就退回到同场景
        st_sorted = ([i for i in st if i["scene_id"] not in used]
                     + [i for i in st if i["scene_id"] in used])
        out.extend(st_sorted[:k])
    out.sort(key=lambda i: i["item_id"])
    return out


def write_wide(scenes: int = 400, seed: int = 4207, force: bool = False) -> dict:
    key = {"wide": True, "scenes": scenes, "seed": seed, "v": 1}
    meta = WIDE.with_suffix(".meta.json")
    if WIDE.exists() and meta.exists() and not force:
        if json.loads(meta.read_text(encoding="utf-8")) == key:
            cached = [json.loads(l) for l in WIDE.open(encoding="utf-8") if l.strip()]
            return {"items": len(cached), "changed": sum(i["changed"] for i in cached),
                    "scenes": len({i["scene_id"] for i in cached}), "path": str(WIDE), "cached": True}
    items = build_wide(scenes=scenes, seed=seed)
    WIDE.parent.mkdir(parents=True, exist_ok=True)
    WIDE.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items), encoding="utf-8")
    meta.write_text(json.dumps(key), encoding="utf-8")
    return {"items": len(items), "changed": sum(i["changed"] for i in items),
            "scenes": len({i["scene_id"] for i in items}), "path": str(WIDE),
            "by_gold": dict(Counter(i["gold"] for i in items))}


def load(path: str | Path | None = None) -> list[dict]:
    p = Path(path) if path else ITEMS
    if not p.exists():
        return []
    return [json.loads(line) for line in p.open(encoding="utf-8") if line.strip()]
