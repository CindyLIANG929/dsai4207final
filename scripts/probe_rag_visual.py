#!/usr/bin/env python3
"""Visual RAG: retrieve similar *pairs* from other photos and show them, with labels.

The three earlier text-side fixes all failed (prune candidates 36.9, definitions
44.6, labelled precedents 44.6). This is the one hypothesis they do not cover:
give the model the reference pixels, not just the reference words.

Retrieval uses the CLIP pair-crop embeddings built for the linear probe, so the
index costs nothing extra. The item's own scene is excluded, which is the only
leak that could hand back the gold.

    python scripts/probe_rag_visual.py --k 3
    python scripts/probe_rag_visual.py --k 1 --limit 4

Writes results/relations_v2p/probe_rag_vis_k{k}.jsonl
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from scene import relation_axes as R  # noqa: E402
from scene.data import image_b64  # noqa: E402
from scene.llm import OllamaClient  # noqa: E402
from scene.stats import mcnemar_exact, wilson  # noqa: E402
from probe_clip_linear import build_pairs, pair_crop  # noqa: E402

OUT = ROOT / "results/relations_v2p"
BASE = OUT / "specific__img_bbox.jsonl"
EMB = ROOT / "results/linear_probe/embeddings.npz"

SYSTEM = (
    "You answer one question about the spatial relation of two objects. "
    "Reference crops from other photos are attached after the main photo; they show how "
    "similar pairs are labelled, but the answer must describe the main photo only. "
    "Return JSON only."
)


def b64_crop(scene: dict, subject: str, obj: str, size: int = 256) -> str:
    from PIL import Image
    objs = {o["id"]: o for o in scene["objects"].values()} if isinstance(scene["objects"], dict) else {o["id"]: o for o in scene["objects"]}
    img = Image.open(ROOT / scene["image_path"]).convert("RGB")
    crop = pair_crop(img, objs[subject]["bbox"], objs[obj]["bbox"])
    crop.thumbnail((size, size))
    buf = io.BytesIO()
    crop.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def load_base() -> dict[str, dict]:
    out = {}
    for line in BASE.open(encoding="utf-8"):
        row = json.loads(line)
        if not row.get("error") and row.get("pred"):
            out[row["item_id"]] = row
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--size", type=int, default=256)
    args = ap.parse_args()

    items, feats = R.build_predicate_items()
    scenes = {s["scene_id"]: s for s in feats["scenes"]}
    vocab = R.vocabulary(feats)

    rows, _, _ = build_pairs(items)
    emb = np.load(EMB, allow_pickle=True)["emb"]
    assert len(rows) == len(emb), "embedding cache does not match the pair list"
    index = {r["key"]: i for i, r in enumerate(rows)}

    path = OUT / f"probe_rag_vis_k{args.k}.jsonl"
    done = {json.loads(l)["item_id"] for l in path.open(encoding="utf-8")
            if not json.loads(l).get("error")} if path.exists() else set()
    todo = [i for i in items if i["item_id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    client = OllamaClient(model=R.DEFAULT_MODEL, num_ctx=8192)
    print(f"[visual rag k={args.k}] {len(todo)} to do")

    with path.open("a", encoding="utf-8") as fh:
        for n, item in enumerate(todo, 1):
            scene = scenes[item["scene_id"]]
            key = (item["scene_id"], item["subject"], item["object"])
            q = emb[index[key]]
            sims = emb @ q
            order = np.argsort(-sims)
            picked = []
            for j in order:
                r = rows[int(j)]
                if r["scene"] == item["scene_id"] or r["key"] == key:
                    continue
                picked.append((float(sims[int(j)]), r))
                if len(picked) >= args.k:
                    break

            evidence, main_images = R.evidence_for(scene, "img_bbox", item)
            images = list(main_images or [])
            lines = []
            for rank, (sim, ref) in enumerate(picked, start=2):
                images.append(b64_crop(scenes[ref["scene"]], ref["a"], ref["b"], args.size))
                lines.append(f"- image {rank}: {ref['a']} ({ref['subj_label']}) — "
                             f"label: {ref['label']} — {ref['b']} ({ref['obj_label']})")
            refs = "\n".join(lines) if lines else "- none"

            prompt = (
                f"A = {item['subject']} ({item['subject_label']})\n"
                f"B = {item['object']} ({item['object_label']})\n\n"
                f"EVIDENCE\n{evidence}\n\n"
                "The first attached image is the main photo. The following crops come from "
                "OTHER photos; each is annotated with the PSG label a human gave that pair:\n"
                f"{refs}\n\n"
                "Which predicate describes how A relates to B **in the main photo**? Choose "
                "exactly one from the vocabulary, copying it verbatim. The reference labels "
                "are examples of labelling habits, not answers for this photo.\n\n"
                + ", ".join(vocab)
                + '\n\nReply as {"predicate": "<one of the above>"}'
            )
            try:
                answer, _ = client.generate(
                    SYSTEM, prompt,
                    {"type": "object",
                     "properties": {"predicate": {"type": "string", "enum": vocab}},
                     "required": ["predicate"]},
                    images=images)
                row = {"item_id": item["item_id"], "gold": item["gold_specific"],
                       "pred": answer.get("predicate"), "error": None,
                       "retrieved": [{"label": r["label"], "sim": round(s, 3),
                                      "pair": f'{r["a"]} {r["label"]} {r["b"]}'}
                                     for s, r in picked]}
            except Exception as exc:  # noqa: BLE001
                row = {"item_id": item["item_id"], "gold": item["gold_specific"],
                       "pred": None, "error": str(exc)[:200], "retrieved": []}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            if n % 20 == 0:
                print(f"   {n}/{len(todo)}")

    base = load_base()
    got = {json.loads(l)["item_id"]: json.loads(l) for l in path.open(encoding="utf-8")
           if not json.loads(l).get("error") and json.loads(l).get("pred")}
    shared = sorted(set(base) & set(got))
    hit = sum(1 for i in shared if got[i]["pred"] == got[i]["gold"])
    only_new = sum(1 for i in shared if got[i]["pred"] == got[i]["gold"]
                   and base[i]["pred"]["predicate"] != got[i]["gold"])
    only_base = sum(1 for i in shared if base[i]["pred"]["predicate"] == got[i]["gold"]
                    and got[i]["pred"] != got[i]["gold"])
    lo, hi = wilson(hit, len(shared))
    print(f"\nvisual rag k={args.k}  n={len(shared)}  {hit / len(shared) * 100:5.1f}%  "
          f"[{lo * 100:.1f},{hi * 100:.1f}]  vs baseline +{only_new}/-{only_base}  "
          f"McNemar p={mcnemar_exact(only_new, only_base):.4f}")
    if shared:
        agree = []
        for i in shared:
            labels = [r["label"] for r in got[i]["retrieved"]]
            if labels:
                agree.append(Counter(labels).most_common(1)[0][1] / len(labels))
        if agree:
            print(f"precedent agreement (top label share) mean {sum(agree) / len(agree):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
