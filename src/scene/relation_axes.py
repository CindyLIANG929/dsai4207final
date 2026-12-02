"""Two relation axes, asked on the same object pairs.

    simple    left / right / above / under / overlap -- five booleans whose gold
              is computed from the two boxes in closed form. There is an oracle:
              a perfect reader scores 100%, so any loss is a reasoning or
              representation failure, never a labelling disagreement.

    specific  one of the PSG predicates, forced choice, no `unknown` escape.
              There is no oracle: the gold is a human annotation, and two
              annotators can disagree on `on` vs `beside`.

Asking both about the same pair is the point. If the simple axis is near 100%
and the specific axis is not, the two failures are different things and a single
"relation accuracy" number was averaging them.

    python scripts/run_relation_axes.py            # all conditions, both tasks
    python scripts/run_relation_axes.py bbox mask  # a subset
    python scripts/run_relation_axes.py labels     # the label-only control

`given` prepends the five oracle booleans to the evidence. On the simple task
that is a copy test (the answer is in the prompt); on the specific task it asks
whether exact geometry lifts predicate naming, i.e. whether the bottleneck was
the comparison or the vocabulary.
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from . import data, represent, stage1
from .llm import OllamaClient

ROOT = Path(__file__).resolve().parents[2]
# a rebuilt pipeline (dedupe + fixed mask scaling) writes to its own folder so old
# and new predictions can never be mixed by accident
OUT = Path(os.environ.get("SCENE_REL_OUT") or ROOT / "results/relations")
if not OUT.is_absolute():
    OUT = ROOT / OUT

SIMPLE = ["left", "right", "above", "under", "overlap"]
# 75 per layout class = 300 pairs (~207 fully posed). At 35 the interval on a 50%
# proportion was +-8 points; at 300 it is about +-5, which is the width needed to
# separate the small effects (img_bbox vs bbox) from noise.
PER_CLASS = 75
# `labels` (the label-only control) is kept in the code but out of the default
# run: it answers "is geometry doing anything at all", which is settled. Add it
# explicitly when that baseline is needed again.
CONDITIONS = ["bbox", "mask", "summary", "given", "img", "img_bbox", "bbox_rel",
              "crop", "bbox_diff", "crop_img", "partial", "overlay"]
CONTROL = ["labels"]

SCHEMA_SIMPLE = {
    "type": "object",
    "properties": {k: {"type": "boolean"} for k in SIMPLE},
    "required": SIMPLE,
}

SYSTEM_SIMPLE = (
    "You answer strict layout questions about two objects in one image. Use only "
    "the evidence given. Answer each question true or false. Return JSON only."
)

SYSTEM_SPECIFIC = (
    "You name the spatial relationship between two objects using the predicate "
    "vocabulary of the PSG dataset. Choose exactly one predicate from the list. "
    "Return JSON only."
)


# ---------------------------------------------------------------- gold


def _centre(bbox):
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def simple_gold(scene: dict, subject: str, obj: str) -> dict[str, bool]:
    sb = scene["objects"][subject]["bbox"]
    ob = scene["objects"][obj]["bbox"]
    sx, sy = _centre(sb)
    ox, oy = _centre(ob)
    ix = min(sb[2], ob[2]) - max(sb[0], ob[0])
    iy = min(sb[3], ob[3]) - max(sb[1], ob[1])
    return {"left": sx < ox, "right": sx > ox, "above": sy < oy, "under": sy > oy,
            "overlap": ix > 0 and iy > 0}


def axes_defined(scene: dict, subject: str, obj: str) -> dict[str, bool]:
    """Which axes are well posed for this pair.

    Two ways the horizontal question stops having an answer:

        identical extents   two `stuff` regions both spanning the canvas, so the
                            same centre x -- 6 of the 56 pairs
        containment         one box inside the other, so "which is left" is a
                            question about nesting, not about order -- 11 pairs

    The vertical axis survives containment: an object inside another still sits
    above or below its centre in a way annotators agree on (81.8% vs 64.4% on
    this sample), so y is only excluded when the extents tie.
    """
    sb = scene["objects"][subject]["bbox"]
    ob = scene["objects"][obj]["bbox"]
    nested = ((sb[0] <= ob[0] and sb[1] <= ob[1] and sb[2] >= ob[2] and sb[3] >= ob[3])
              or (ob[0] <= sb[0] and ob[1] <= sb[1] and ob[2] >= sb[2] and ob[3] >= sb[3]))
    return {"x": (sb[0], sb[2]) != (ob[0], ob[2]) and not nested,
            "y": (sb[1], sb[3]) != (ob[1], ob[3])}


def vocabulary(features: dict) -> list[str]:
    """The predicates this subset actually contains -- an unreachable option is a
    free wrong answer, so the list is data-driven rather than copied from the pdf."""
    return sorted({r["predicate"] for s in features["scenes"] for r in s["relations"]})


def _swapped(item: dict, scene: dict) -> dict:
    """The same pair with A and B exchanged.

    A reader that compares two numbers must give the mirror image: `left` becomes
    `right`, `above` becomes `under`, and `overlap` is unchanged. Asking both
    directions costs one extra call and needs no answer key, so the result is a
    label-free check on whether the model is reading or guessing.
    """
    out = dict(item)
    out["subject"], out["object"] = item["object"], item["subject"]
    out["subject_label"], out["object_label"] = item["object_label"], item["subject_label"]
    out["gold_simple"] = simple_gold(scene, out["subject"], out["object"])
    out["item_id"] = item["item_id"] + "__swap"
    return out


def build_items(per_class: int = PER_CLASS, seed: int = 4207) -> tuple[list[dict], dict]:
    features = stage1.build_features()
    pools = defaultdict(list)
    for scene in features["scenes"]:
        for rel in scene["relations"]:
            cls = stage1.LAYOUT_OF.get(rel["predicate"])
            if cls is None:
                continue
            pools[cls].append((scene, rel))
    items = []
    seen: set[tuple[str, str, str]] = set()
    for cls, rows in sorted(pools.items()):
        rows.sort(key=lambda sr: stage1._rank(str(seed), sr[0]["scene_id"],
                                              sr[1]["subject_id"], sr[1]["object_id"]))
        taken = 0
        for scene, rel in rows:
            if taken >= per_class:
                break
            # PSG annotates several predicates per object pair ("on" and
            # "standing on"). Asking the same picture twice with two different
            # gold answers makes one of them unanswerable, so keep one per pair.
            key = (scene["scene_id"], rel["subject_id"], rel["object_id"])
            if key in seen:
                continue
            seen.add(key)
            taken += 1
            items.append({
                "item_id": f'{scene["scene_id"]}__{cls}__{taken:02d}',
                "scene_id": scene["scene_id"],
                "subject": rel["subject_id"],
                "object": rel["object_id"],
                "subject_label": scene["objects"][rel["subject_id"]]["label"],
                "object_label": scene["objects"][rel["object_id"]]["label"],
                "layout_class": cls,
                "gold_specific": rel["predicate"],
                "gold_simple": simple_gold(scene, rel["subject_id"], rel["object_id"]),
                "defined": axes_defined(scene, rel["subject_id"], rel["object_id"]),
            })
    return items, features


# ---------------------------------------------------------------- prompts


def oracle_block(gold: dict[str, bool]) -> str:
    return ("DERIVED LAYOUT (computed from the two boxes, authoritative -- no need to "
            "recompute it)\n"
            + " ".join(f"{k}={'true' if gold[k] else 'false'}" for k in SIMPLE))


def _union(item_boxes) -> tuple[float, float, float, float]:
    a, b = item_boxes
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def render_crop(scene: dict, item: dict) -> str:
    """Coordinates re-based on the union box of A and B, scaled to 0-100.

    Removes the two cues that have nothing to do with the relation: where the pair
    sits in the photo, and how large the photo is. What survives is the layout the
    question is actually about.
    """
    a = scene["objects"][item["subject"]]["bbox"]
    b = scene["objects"][item["object"]]["bbox"]
    x0, y0, x1, y1 = _union((a, b))
    w = max(1.0, x1 - x0)
    h = max(1.0, y1 - y0)

    def norm(bb):
        return [round((bb[0] - x0) / w * 100), round((bb[1] - y0) / h * 100),
                round((bb[2] - x0) / w * 100), round((bb[3] - y0) / h * 100)]

    # only A and B: other objects would sit far outside the pair frame and quietly
    # reintroduce the global layout the frame was meant to remove
    lines = []
    for oid, mark in ((item["subject"], "A"), (item["object"], "B")):
        obj = scene["objects"][oid]
        bb = norm(obj["bbox"])
        lines.append(f'{oid}: {obj["label"]} ({mark}), bbox=[{bb[0]}, {bb[1]}, {bb[2]}, {bb[3]}]')
    return ("All coordinates are in a 0-100 frame around the union of A and B: the frame is exactly the "
            "box that contains both, A's/B's absolute place in the photo and the photo size are not "
            "visible here.\nOBJECTS (id: label, bbox in the pair frame):\n" + "\n".join(lines))


def render_diff(scene: dict, item: dict) -> str:
    """Boxes plus the four differences, but no verdict.

    Subtraction is the part a calculator does perfectly and a language model does
    badly. Handing over the differences while withholding the comparison separates
    the two: whatever is still lost is judgement, not arithmetic.
    """
    a = scene["objects"][item["subject"]]["bbox"]
    b = scene["objects"][item["object"]]["bbox"]
    base = represent.render(scene, "bbox")
    inter_w = min(a[2], b[2]) - max(a[0], b[0])
    inter_h = min(a[3], b[3]) - max(a[1], b[1])
    dx = (a[0] + a[2]) / 2 - (b[0] + b[2]) / 2
    dy = (a[1] + a[3]) / 2 - (b[1] + b[3]) / 2
    rows = [
        "PAIRWISE DIFFERENCES (computed)",
        f"centre_x(A) - centre_x(B) = {dx:+.1f} px",
        f"centre_y(A) - centre_y(B) = {dy:+.1f} px",
        f"width(A) - width(B) = {(a[2] - a[0]) - (b[2] - b[0]):+.1f} px",
        f"height(A) - height(B) = {(a[3] - a[1]) - (b[3] - b[1]):+.1f} px",
        f"overlap_width = {inter_w:.1f} px, overlap_height = {inter_h:.1f} px",
    ]
    return base + "\n\n" + "\n".join(rows)


def overlay_image(scene: dict, item: dict) -> str:
    """The photo with A and B drawn on it: red for A, teal for B, grey for the rest.

    The most natural thing a person would hand a model -- the boxes are visible, so
    grounding is no longer a guessing game, and the question is only about the
    arrangement. This is the condition the "look at the picture" intuition implies.
    """
    import base64
    import io

    from PIL import Image, ImageDraw, ImageFont

    img = Image.open(ROOT / scene["image_path"]).convert("RGB")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", max(11, img.width // 60))
    except OSError:
        font = ImageFont.load_default()
    for oid, obj in sorted(scene["objects"].items()):
        b = obj["bbox"]
        if oid == item["subject"]:
            color, width, tag = (220, 38, 38), 4, "A"
        elif oid == item["object"]:
            color, width, tag = (13, 148, 136), 4, "B"
        else:
            color, width, tag = (148, 163, 184), 1, ""
        draw.rectangle([b[0], b[1], b[2], b[3]], outline=color, width=width)
        if tag:
            text = f'{tag}:{oid}'
            tx, ty = b[0] + 2, max(0, b[1] - font.size - 3)
            draw.rectangle([tx - 1, ty - 1, tx + 7 * len(text), ty + font.size + 2], fill=color)
            draw.text((tx, ty), text, fill="white", font=font)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def crop_image(scene: dict, item: dict, pad: float = 0.10) -> str:
    """The photo cropped to the union of A and B, base64 for the model."""
    import base64
    import io

    from PIL import Image

    a = scene["objects"][item["subject"]]["bbox"]
    b = scene["objects"][item["object"]]["bbox"]
    x0, y0, x1, y1 = _union((a, b))
    px, py = (x1 - x0) * pad, (y1 - y0) * pad
    img = Image.open(ROOT / scene["image_path"])
    box = (max(0, int(x0 - px)), max(0, int(y0 - py)),
           min(img.width, int(x1 + px)), min(img.height, int(y1 + py)))
    buf = io.BytesIO()
    img.crop(box).save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def render_relative(scene: dict, item: dict) -> str:
    """`bbox` with every coordinate shifted so that B's centre is the origin.

    The absolute position of an object in the frame is a strong cue that has
    nothing to do with the relation: a person on the left half of the photo is
    "left" no matter where the bench is. Shifting the frame removes that cue and
    keeps every difference, so a reader that actually compares cannot do worse.
    """
    sb = scene["objects"][item["object"]]["bbox"]
    cx, cy = _centre(sb)
    lines = []
    for obj in sorted(scene["objects"].values(), key=lambda o: o["id"]):
        b = obj["bbox"]
        lines.append(f'{obj["id"]}: {obj["label"]}, bbox=[{b[0] - cx:.0f}, {b[1] - cy:.0f}, '
                     f'{b[2] - cx:.0f}, {b[3] - cy:.0f}]')
    return ("Coordinates are shifted: B's centre is the origin (0,0), x grows right, y grows down. "
            "Only relative position is preserved; where things sit in the photo is not visible here.\n"
            "OBJECTS (id: label, bbox relative to B's centre):\n" + "\n".join(lines))


def evidence_for(scene: dict, condition: str, item: dict) -> tuple[str, list[str] | None]:
    """Text evidence and, when the condition asks for it, the pixels."""
    if condition == "bbox_rel":
        return render_relative(scene, item), None
    if condition == "crop":
        return render_crop(scene, item), None
    if condition == "bbox_diff":
        return render_diff(scene, item), None
    if condition == "overlay":
        return (f"Canvas: {scene['width']}x{scene['height']}. The photograph is attached with every "
                "object's box drawn: A in red, B in teal, the others in grey. Box outlines are exact.\n"
                "OBJECTS (id: label):\n"
                + "\n".join(f'- {sid}: {obj["label"]}' for sid, obj in sorted(scene["objects"].items()))), \
               [overlay_image(scene, item)]
    if condition == "crop_img":
        return (f"Canvas: {scene['width']}x{scene['height']} pixels. A cropped photograph is attached, "
                "containing only A, B and a small margin.\nOBJECTS (id: label):\n"
                + "\n".join(f'- {sid}: {obj["label"]}' for sid, obj in sorted(scene["objects"].items()))), \
               [crop_image(scene, item)]
    if condition == "partial":
        whole = {"left": None}
        return (represent.render(scene, "bbox")
                + "\n\nONE FACT (computed): the two boxes do overlap = "
                + ("true" if item["gold_simple"]["overlap"] else "false")), None
    if condition == "given":
        return represent.render(scene, "bbox") + "\n\n" + oracle_block(item["gold_simple"]), None
    if condition == "img":
        return "The photograph is attached. No coordinates are provided.", [data.image_b64(scene)]
    if condition == "img_bbox":
        return represent.render(scene, "bbox"), [data.image_b64(scene)]
    if condition == "img_summary":
        return represent.render(scene, "summary"), [data.image_b64(scene)]
    return represent.render(scene, condition), None


def prompt_simple(item: dict, evidence: str, clarify: bool = False) -> str:
    """`clarify` adds the two tie-breaking rules the first version left implicit.

    Both were sources of the copy test's residual errors: a model that sees one
    box inside another reads the inner box as "on the right of" the outer one, and
    a model that sees two boxes with a 13px gap calls them overlapping. Neither is
    wrong as a reading of the picture -- the first prompt simply never said which
    reading was being asked for.
    """
    base = (
        f"A = {item['subject']} ({item['subject_label']})\n"
        f"B = {item['object']} ({item['object_label']})\n\n"
        f"EVIDENCE\n{evidence}\n\n"
        "Five questions about A relative to B. Coordinates are pixels, origin at the "
        "top left, y grows downward. Centre means the centre of the box.\n"
        "- left:    A's centre x is smaller than B's centre x\n"
        "- right:   A's centre x is larger than B's centre x\n"
        "- above:   A's centre y is smaller than B's centre y\n"
        "- under:   A's centre y is larger than B's centre y\n"
        "- overlap: A's box and B's box share at least one pixel\n"
    )
    if clarify:
        base += (
            "\nTwo rules that override intuition:\n"
            "- If one box contains the other, still compare their centres. Containment is "
            "not a direction and does not change the answer.\n"
            "- Boxes that are merely adjacent, with a gap between them, do not overlap, "
            "even when the regions look continuous in the picture.\n"
        )
    return base + '\nReply as {"left": ..., "right": ..., "above": ..., "under": ..., "overlap": ...}'


POS4 = ["left", "right", "above", "under"]
DEFAULT_MODEL = "qwen3.5:9b"

SCHEMA_POS4 = {
    "type": "object",
    "properties": {"direction": {"type": "string", "enum": POS4}},
    "required": ["direction"],
}
SYSTEM_POS4 = (
    "You answer one question about where one object sits relative to another. "
    "Choose exactly one of: " + ", ".join(POS4) + ". Return JSON only."
)


def gold_pos4(scene: dict, subject: str, obj: str) -> str:
    """The dominant direction from A to B.

    One categorical answer instead of five booleans: the comparison is still exact,
    so a rule can be 100% correct by construction, but the model only has to make
    one decision rather than five that can contradict each other.
    """
    sb = scene["objects"][subject]["bbox"]
    ob = scene["objects"][obj]["bbox"]
    dx = (sb[0] + sb[2]) / 2 - (ob[0] + ob[2]) / 2
    dy = (sb[1] + sb[3]) / 2 - (ob[1] + ob[3]) / 2
    if abs(dx) >= abs(dy):
        return "left" if dx < 0 else "right"
    return "above" if dy < 0 else "under"


def prompt_pos4(item: dict, evidence: str) -> str:
    return (
        f"A = {item['subject']} ({item['subject_label']})\n"
        f"B = {item['object']} ({item['object_label']})\n\n"
        f"EVIDENCE\n{evidence}\n\n"
        "Where does A sit relative to B? Use the box centres, comparing x first and "
        "only falling back to y when the vertical offset is larger:\n"
        "- if |centre_x(A) - centre_x(B)| >= |centre_y(A) - centre_y(B)|: answer left or right\n"
        "- otherwise: answer above or under\n"
        "y grows downward, so a smaller y is above.\n"
        'Reply as {"direction": "left" | "right" | "above" | "under"}'
    )


def build_predicate_items(per_predicate: int = 15, min_count: int = 4,
                          seed: int = 4207) -> tuple[list[dict], dict]:
    """Sample the predicate axis by predicate, not by layout class.

    Sampling by layout class produced a set where two predicates covered 95% of the
    items (beside 74, over 69), so "52-way choice" described the output vocabulary
    while the test was effectively binary. Here every predicate with enough examples
    contributes the same number of questions, which is the only way a constant
    answer scores near chance and macro-F1 means anything.
    """
    features = stage1.build_features()
    pools: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    seen: set[tuple[str, str, str]] = set()
    for scene in features["scenes"]:
        for rel in scene["relations"]:
            if rel["predicate"] not in stage1.LAYOUT_OF:
                continue
            key = (scene["scene_id"], rel["subject_id"], rel["object_id"])
            if key in seen:
                continue
            seen.add(key)
            pools[rel["predicate"]].append((scene, rel))

    items = []
    for predicate, rows in sorted(pools.items()):
        if len(rows) < min_count:
            continue
        rows.sort(key=lambda sr: stage1._rank(str(seed), sr[0]["scene_id"],
                                              sr[1]["subject_id"], sr[1]["object_id"]))
        for scene, rel in rows[:per_predicate]:
            items.append({
                # The pair is the key. Numbering inside each predicate group made
                # two different pairs from one scene collide ("psg_X__p13" twice),
                # which silently dropped one of them from every `done` set and
                # double-counted both in R@K. See tests/test_core.py.
                "item_id": f'{scene["scene_id"]}__{rel["subject_id"]}__{rel["object_id"]}',
                "scene_id": scene["scene_id"],
                "subject": rel["subject_id"],
                "object": rel["object_id"],
                "subject_label": scene["objects"][rel["subject_id"]]["label"],
                "object_label": scene["objects"][rel["object_id"]]["label"],
                "layout_class": stage1.LAYOUT_OF[rel["predicate"]],
                "gold_specific": rel["predicate"],
                "gold_simple": simple_gold(scene, rel["subject_id"], rel["object_id"]),
                "defined": axes_defined(scene, rel["subject_id"], rel["object_id"]),
            })
    return items, features


def build_pos4(per_class: int = 40, seed: int = 4207) -> list[dict]:
    """One question per pair, balanced over the four directions."""
    items, features = build_items(per_class=max(per_class * 2, PER_CLASS), seed=seed)
    scenes = {s["scene_id"]: s for s in features["scenes"]}
    buckets: dict[str, list[dict]] = {}
    for item in items:
        flags = item["defined"]
        if not (flags["x"] and flags["y"]):
            continue
        scene = scenes[item["scene_id"]]
        gold = gold_pos4(scene, item["subject"], item["object"])
        buckets.setdefault(gold, []).append({**item, "gold_pos4": gold})
    out = []
    for gold, rows in buckets.items():
        rows.sort(key=lambda r: r["item_id"])
        out.extend(rows[:per_class])
    return sorted(out, key=lambda r: r["item_id"])


def run_pos4(conditions: list[str], per_class: int = 40, model: str = DEFAULT_MODEL) -> dict:
    client = OllamaClient(model=model)
    items = build_pos4(per_class=per_class)
    _, features = build_items(per_class=max(per_class * 2, PER_CLASS))
    scenes = {s["scene_id"]: s for s in features["scenes"]}
    print(f"pos4 items: {len(items)} · " + str(dict(Counter(i["gold_pos4"] for i in items))))
    OUT.mkdir(parents=True, exist_ok=True)
    for condition in conditions:
        path = OUT / f"pos4__{condition}.jsonl"
        done = {json.loads(l)["item_id"] for l in path.open(encoding="utf-8")
                if not json.loads(l).get("error")} if path.exists() else set()
        todo = [i for i in items if i["item_id"] not in done]
        print(f"[pos4/{condition}] {len(todo)} to do")
        with path.open("a", encoding="utf-8") as fh:
            for n, item in enumerate(todo, 1):
                scene = scenes[item["scene_id"]]
                evidence, images = evidence_for(scene, condition, item)
                try:
                    answer, meta = client.generate(SYSTEM_POS4, prompt_pos4(item, evidence),
                                                   SCHEMA_POS4, images=images)
                    row = {"item_id": item["item_id"], "scene_id": item["scene_id"],
                           "condition": condition, "gold": item["gold_pos4"],
                           "pred": answer.get("direction"), "error": None}
                except Exception as exc:  # noqa: BLE001
                    row = {"item_id": item["item_id"], "scene_id": item["scene_id"],
                           "condition": condition, "gold": item["gold_pos4"],
                           "pred": None, "error": str(exc)[:200]}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                if n % 20 == 0:
                    print(f"   {n}/{len(todo)}")
    return summarise_pos4()


def summarise_pos4() -> dict:
    out = {}
    for path in sorted(OUT.glob("pos4__*.jsonl")):
        rows = [json.loads(l) for l in path.open(encoding="utf-8")]
        rows = [r for r in rows if not r.get("error") and r.get("pred")]
        if not rows:
            continue
        condition = path.stem.replace("pos4__", "")
        hit = sum(r["pred"] == r["gold"] for r in rows)
        out[condition] = {"n": len(rows), "accuracy": round(hit / len(rows), 4)}
    if out:
        (OUT / "pos4_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
        print(f"\n{'condition':12s}{'n':>5s}{'acc':>8s}")
        for c, b in out.items():
            print(f"{c:12s}{b['n']:>5d}{b['accuracy'] * 100:>7.1f}")
    return out


def prompt_specific(item: dict, evidence: str, vocab: list[str]) -> str:
    return (
        f"A = {item['subject']} ({item['subject_label']})\n"
        f"B = {item['object']} ({item['object_label']})\n\n"
        f"EVIDENCE\n{evidence}\n\n"
        "Which predicate describes how A relates to B? Choose exactly one from the "
        f"vocabulary below, copying it verbatim.\n\n"
        + ", ".join(vocab)
        + '\n\nReply as {"predicate": "<one of the above>"}'
    )


# ---------------------------------------------------------------- run




def run(conditions: list[str], tasks: tuple[str, ...] = ("simple", "specific"),
        per_class: int = PER_CLASS, seed: int = 4207, model: str = DEFAULT_MODEL,
        clarify: bool = False) -> int:
    # 2048 is enough for the position axis, but the predicate prompt carries the
    # 52-word vocabulary *and* an image; the longest pair needs 2117 tokens and
    # Ollama answers 400 (not a truncated answer) when the window is exceeded.
    # That silently dropped the worst-case item, so the predicate axis runs at
    # 4096. Keeping it an env knob means the number in the report is the number
    # that was actually used.
    num_ctx = int(os.environ.get("SCENE_NUM_CTX", "2048"))
    client = OllamaClient(model=model, num_ctx=num_ctx)
    items, features = build_items(per_class=per_class, seed=seed)
    scenes = {s["scene_id"]: s for s in features["scenes"]}
    vocab = vocabulary(features)
    schema_specific = {
        "type": "object",
        "properties": {"predicate": {"type": "string", "enum": vocab}},
        "required": ["predicate"],
    }
    if os.environ.get("SCENE_SPECIFIC") == "predicate":
        spec_items, _ = build_predicate_items()
        print(f"specific items (predicate-stratified): {len(spec_items)}")
    else:
        spec_items = items
    print(f"items: {len(items)} · vocabulary: {len(vocab)} predicates · num_ctx {num_ctx}")
    print("by class:", dict(Counter(i["layout_class"] for i in items)))

    OUT.mkdir(parents=True, exist_ok=True)
    suffix = "_clar" if clarify else ""
    for task in tasks:
        for condition in conditions:
            key = condition + suffix
            swap = key.endswith("_swap")
            base = key
            if swap:
                base = key[:-5]
            elif base.endswith("_clar"):
                base = base[:-5]  # the prompt flag, not a representation
            path = OUT / f"{task}__{key}.jsonl"
            done = {json.loads(line)["item_id"] for line in path.open(encoding="utf-8")
                    if not json.loads(line).get("error")} if path.exists() else set()
            base_items = spec_items if task == "specific" else items
            probe = [_swapped(i, scenes[i["scene_id"]]) for i in base_items] if swap else base_items
            todo = [i for i in probe if i["item_id"] not in done]
            cap = int(os.environ.get("SCENE_MAX_ITEMS", "0"))
            if cap:
                todo = todo[:cap]
            print(f"[{task}/{condition}] {len(todo)} to do")
            with path.open("a", encoding="utf-8") as fh:
                for n, item in enumerate(todo, 1):
                    scene = scenes[item["scene_id"]]
                    evidence, images = evidence_for(scene, base, item)
                    try:
                        if task == "simple":
                            answer, meta = client.generate(
                                SYSTEM_SIMPLE, prompt_simple(item, evidence, clarify=clarify),
                                SCHEMA_SIMPLE, images=images)
                        else:
                            answer, meta = client.generate(
                                SYSTEM_SPECIFIC, prompt_specific(item, evidence, vocab), schema_specific,
                                images=images)
                        row = {**{k: item[k] for k in ("item_id", "scene_id", "subject", "object",
                                                       "layout_class", "gold_specific", "gold_simple")},
                               "condition": key, "task": task, "pred": answer,
                               "prompt_tokens": meta.get("prompt_tokens"), "error": None}
                    except Exception as exc:  # noqa: BLE001
                        row = {**{k: item[k] for k in ("item_id", "scene_id", "subject", "object",
                                                       "layout_class", "gold_specific", "gold_simple")},
                               "condition": key, "task": task, "pred": None,
                               "error": str(exc)[:200]}
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    if n % 20 == 0:
                        print(f"   {n}/{len(todo)}")

    summarise()
    return 0


def _latest(task: str):
    latest = {}
    for path in sorted(OUT.glob(f"{task}__*.jsonl")):
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            key = (row["condition"], row["item_id"])
            if row.get("error") and key in latest and not latest[key].get("error"):
                continue
            latest[key] = row
    return latest


def summarise() -> dict:
    """Score each field only where its axis is well posed.

    A pair whose two boxes have the same x extent cannot be `left` or `right` of
    itself; those 6 items still count for `above`/`under`/`overlap` and are
    excluded from the x denominators and from `all_five`.
    """
    items, _ = build_items()
    defined = {i["item_id"]: i["defined"] for i in items}
    axis_of = {"left": "x", "right": "x", "above": "y", "under": "y", "overlap": None}

    out = {}
    for row in _latest("simple").values():
        if row["condition"].endswith("_swap"):
            continue  # the swapped probe is scored by scene.selfcheck, not here
        block = out.setdefault(row["condition"], {"n": 0, "fields": Counter(), "denom": Counter(),
                                                  "all": 0, "all_denom": 0, "err": 0})
        block["n"] += 1
        flags = defined.get(row["item_id"], {"x": True, "y": True})
        if row.get("error") or not row.get("pred"):
            block["err"] += 1
            continue
        for field in SIMPLE:
            axis = axis_of[field]
            if axis and not flags[axis]:
                continue
            block["denom"][field] += 1
            block["fields"][field] += int(bool(row["pred"].get(field)) == row["gold_simple"][field])
        if flags["x"] and flags["y"]:
            block["all_denom"] += 1
            block["all"] += int(all(bool(row["pred"].get(f)) == row["gold_simple"][f] for f in SIMPLE))

    simple = {}
    for condition, b in out.items():
        fields = {f: (b["fields"][f] / b["denom"][f] if b["denom"][f] else None) for f in SIMPLE}
        simple[condition] = {
            "n": b["n"], "errors": b["err"],
            **{f: round(v, 4) if v is not None else None for f, v in fields.items()},
            "mean_field": round(sum(v for v in fields.values() if v is not None)
                                / len([v for v in fields.values() if v is not None]), 4),
            "all_five": round(b["all"] / b["all_denom"], 4) if b["all_denom"] else None,
            "n_x": b["denom"]["left"], "n_y": b["denom"]["above"], "n_all": b["all_denom"],
        }

    spec = {}
    for row in _latest("specific").values():
        block = spec.setdefault(row["condition"], {"n": 0, "exact": 0, "layout": 0, "err": 0})
        block["n"] += 1
        if row.get("error") or not row.get("pred"):
            block["err"] += 1
            continue
        pred = row["pred"].get("predicate")
        block["exact"] += int(pred == row["gold_specific"])
        block["layout"] += int(stage1.LAYOUT_OF.get(pred) == row["layout_class"])
    specific = {c: {"n": b["n"], "errors": b["err"], "exact": round(b["exact"] / b["n"], 4),
                    "layout_agrees": round(b["layout"] / b["n"], 4)} for c, b in spec.items()}

    payload = {"simple": simple, "specific": specific}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n{'condition':10s}{'n':>4s}{'nx':>4s}" + "".join(f"{f[:3]:>7s}" for f in SIMPLE)
          + f"{'mean':>7s}{'all5':>7s}")
    for condition, block in simple.items():
        print(f"{condition:10s}{block['n']:>4d}{block['n_x']:>4d}"
              + "".join(f"{(block[f] or 0) * 100:>7.1f}" for f in SIMPLE)
              + f"{block['mean_field'] * 100:>7.1f}{(block['all_five'] or 0) * 100:>7.1f}")
    for condition, block in specific.items():
        print(f"{'specific/' + condition:10s}{block['n']:>4d}  exact {block['exact'] * 100:5.1f}"
              f"  layout-agree {block['layout_agrees'] * 100:5.1f}")
    return payload


if __name__ == "__main__":
    import sys
    args = [a for a in sys.argv[1:] if a in CONDITIONS + CONTROL]
    raise SystemExit(run(args or CONDITIONS))
