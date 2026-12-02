#!/usr/bin/env python3
"""Would retrieval help the predicate axis? Retrieve annotated precedents, not definitions.

Three things people call RAG here, and only the third is untested:

    retrieve definitions      == the `cue` probe, already run: 44.6 vs 43.8, p=0.83
    retrieve candidates       == the `cascade` probe, already run: 36.9, p=0.0096
    retrieve labelled pairs   this script: for each test pair, pull the k most similar
                              annotated pairs *from other scenes* and put them in the
                              prompt as precedents, so the model can see how PSG
                              labels look-alikes (person+bicycle -> riding, etc.)

Leakage control: the item's own scene is excluded, so no gold can come back through
a neighbour. Retrieval is by label pair first, then geometry (normalised centre
offset, area ratio, overlap), which is the only signal available at test time.

    python scripts/probe_rag.py --k 5
    python scripts/probe_rag.py --k 3 --limit 40

Writes results/relations_v2p/probe_rag.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import relation_axes as R  # noqa: E402
from scene.llm import OllamaClient  # noqa: E402
from scene.stats import mcnemar_exact, wilson  # noqa: E402

OUT = ROOT / "results/relations_v2p"
BASE = OUT / "specific__img_bbox.jsonl"

SYSTEM = (
    "You answer one question about the spatial relation of two objects. "
    "Similar labelled pairs from other images are given as precedents, but they are "
    "not this image: decide from the evidence in front of you. Return JSON only."
)


def centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def objs_of(scene: dict) -> dict:
    """features.json stores objects as a dict; raw scenes as a list."""
    o = scene["objects"]
    return o if isinstance(o, dict) else {x["id"]: x for x in o}


def signature(scene: dict, subject: str, obj: str) -> dict:
    objs = objs_of(scene)
    a, b = objs[subject], objs[obj]
    ax, ay = centre(a["bbox"])
    bx, by = centre(b["bbox"])
    area_a = max(1.0, (a["bbox"][2] - a["bbox"][0]) * (a["bbox"][3] - a["bbox"][1]))
    area_b = max(1.0, (b["bbox"][2] - b["bbox"][0]) * (b["bbox"][3] - b["bbox"][1]))
    ix = min(a["bbox"][2], b["bbox"][2]) - max(a["bbox"][0], b["bbox"][0])
    iy = min(a["bbox"][3], b["bbox"][3]) - max(a["bbox"][1], b["bbox"][1])
    return {
        "subj": a["label"], "obj": b["label"],
        "dx": (ax - bx) / scene["width"], "dy": (ay - by) / scene["height"],
        "ratio": math.log(area_a / area_b), "overlap": ix > 0 and iy > 0,
    }


def distance(x: dict, y: dict) -> float:
    return (abs(x["dx"] - y["dx"]) + abs(x["dy"] - y["dy"])
            + 0.25 * abs(x["ratio"] - y["ratio"])
            + (0.0 if x["overlap"] == y["overlap"] else 0.5))


def build_pool(scenes: dict) -> tuple[dict, list]:
    """(subj,obj) -> list of annotated precedents with their geometry."""
    pool = defaultdict(list)
    flat = []
    for sid, scene in scenes.items():
        objs = objs_of(scene)
        for rel in (scene.get("official_relations") or scene.get("relations") or []):
            s = rel.get("subject_id") or rel.get("subject")
            o = rel.get("object_id") or rel.get("object")
            p = rel["predicate"]
            if s not in objs or o not in objs:
                continue
            entry = {"scene": sid, "subject": s, "object": o, "predicate": p,
                     **signature(scene, s, o)}
            pool[(entry["subj"], entry["obj"])].append(entry)
            flat.append(entry)
    return pool, flat


def retrieve(item: dict, scene: dict, pool: dict, flat: list, k: int) -> list[dict]:
    sig = signature(scene, item["subject"], item["object"])
    own_scene = item["scene_id"]

    def clean(rows):
        return [r for r in rows if r["scene"] != own_scene]

    cands = clean(pool.get((sig["subj"], sig["obj"]), []))
    if len(cands) < k:                                  # 放宽到同主体或同客体
        cands = clean([r for r in flat if r["subj"] == sig["subj"] or r["obj"] == sig["obj"]])
    if not cands:
        cands = clean(flat)
    cands = sorted(cands, key=lambda r: distance(sig, r))[:k]
    return cands


def prompt(item: dict, evidence: str, vocab: list[str], examples: list[dict]) -> str:
    lines = []
    for e in examples:
        lines.append(f"- {e['subject']} ({e['subj']}) {e['predicate']} {e['object']} ({e['obj']})")
    block = "\n".join(lines) if lines else "- none"
    return (
        f"A = {item['subject']} ({item['subject_label']})\n"
        f"B = {item['object']} ({item['object_label']})\n\n"
        f"EVIDENCE\n{evidence}\n\n"
        "SIMILAR LABELLED PAIRS IN OTHER IMAGES (subject predicate object)\n"
        f"{block}\n\n"
        "Which predicate describes how A relates to B? Choose exactly one from the "
        "vocabulary, copying it verbatim. These precedents are from other images; if "
        "they disagree with what you see, follow the image.\n\n"
        + ", ".join(vocab)
        + '\n\nReply as {"predicate": "<one of the above>"}'
    )


def load(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        if row.get("error") or row.get("pred") is None:
            continue
        out[row["item_id"]] = row
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    items, feats = R.build_predicate_items()
    scenes = {s["scene_id"]: s for s in feats["scenes"]}
    vocab = R.vocabulary(feats)
    pool, flat = build_pool(scenes)
    client = OllamaClient(model=R.DEFAULT_MODEL, num_ctx=4096)

    path = OUT / "probe_rag.jsonl"
    done = {json.loads(l)["item_id"] for l in path.open(encoding="utf-8")
            if not json.loads(l).get("error")} if path.exists() else set()
    todo = [i for i in items if i["item_id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"[rag k={args.k}] {len(todo)} to do")

    with path.open("a", encoding="utf-8") as fh:
        for n, item in enumerate(todo, 1):
            scene = scenes[item["scene_id"]]
            evidence, images = R.evidence_for(scene, "img_bbox", item)
            ex = retrieve(item, scene, pool, flat, args.k)
            try:
                answer, _ = client.generate(
                    SYSTEM, prompt(item, evidence, vocab, ex),
                    {"type": "object", "properties": {"predicate": {"type": "string", "enum": vocab}},
                     "required": ["predicate"]}, images=images)
                row = {"item_id": item["item_id"], "gold": item["gold_specific"],
                       "pred": answer.get("predicate"), "error": None,
                       "retrieved": [f"{e['subject']} {e['predicate']} {e['object']}" for e in ex]}
            except Exception as exc:  # noqa: BLE001
                row = {"item_id": item["item_id"], "gold": item["gold_specific"],
                       "pred": None, "error": str(exc)[:160], "retrieved": []}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            if n % 25 == 0:
                print(f"   {n}/{len(todo)}")

    base = load(BASE)
    rows = load(path)
    shared = sorted(set(base) & set(rows))
    hit = sum(1 for i in shared if rows[i]["pred"] == rows[i]["gold"])
    only_new = sum(1 for i in shared if rows[i]["pred"] == rows[i]["gold"]
                   and base[i]["pred"]["predicate"] != rows[i]["gold"])
    only_base = sum(1 for i in shared if base[i]["pred"]["predicate"] == rows[i]["gold"]
                    and rows[i]["pred"] != rows[i]["gold"])
    lo, hi = wilson(hit, len(shared))
    print(f"\nrag k={args.k}  n={len(shared)}  {hit / len(shared) * 100:5.1f}%  "
          f"[{lo * 100:.1f},{hi * 100:.1f}]  vs baseline +{only_new}/-{only_base}  "
          f"McNemar p={mcnemar_exact(only_new, only_base):.4f}")
    # 检索到的先例本身有多一致（同一谓词占比）
    agree = []
    for i in shared:
        ps = [r.split()[1] for r in (rows[i].get("retrieved") or []) if len(r.split()) >= 3]
        if ps:
            agree.append(Counter(ps).most_common(1)[0][1] / len(ps))
    if agree:
        print(f"precedent agreement (top label share) mean {sum(agree) / len(agree):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
