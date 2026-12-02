#!/usr/bin/env python3
"""Two cheap fixes for the predicate axis, measured on the same 260 items.

    cascade   two stage: the model's own top-3 (from specific_topk.jsonl) plus
              frequency fillers makes an 8-item shortlist, then one focused
              question over that list. No gold is used, so it is a real pipeline.
    cue       the full 52-word vocabulary plus a one-line discriminative cue per
              predicate ("sitting on: a person resting on a seat"), so the choice
              is about the scene, not about remembering PSG's annotation habits.

Both keep evidence, model, temperature and seed identical to the main run, so the
comparison against `specific__img_bbox.jsonl` is paired.

    python scripts/probe_two_fixes.py                 # both, all 260
    python scripts/probe_two_fixes.py --only cue
    python scripts/probe_two_fixes.py --limit 40      # smoke

Writes results/relations_v2p/probe_fix_<condition>.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import relation_axes as R  # noqa: E402
from scene.llm import OllamaClient  # noqa: E402
from scene.stats import mcnemar_exact, wilson  # noqa: E402

OUT = ROOT / "results/relations_v2p"
BASE = OUT / "specific__img_bbox.jsonl"
TOPK = OUT / "specific_topk.jsonl"

# 判别线索：只描述「看到什么该选它」，不写答案，也不改词表。
CUES = {
    "on": "supported by a surface directly under it",
    "standing on": "a person or animal upright, feet on the surface",
    "sitting on": "a person resting on a seat or surface, torso upright",
    "lying on": "a person or animal horizontal on the surface",
    "walking on": "a person in motion, feet along the surface",
    "running on": "a person moving fast, feet along the surface",
    "parked on": "a vehicle standing still on a surface",
    "driving on": "a vehicle moving along a road",
    "flying over": "an aircraft or bird above the ground",
    "jumping over": "a person or animal in the air above an obstacle",
    "over": "directly above something, usually not touching",
    "in front of": "closer to the camera than the other object",
    "beside": "next to it, at roughly the same depth",
    "in": "inside a container, room or enclosed area",
    "enclosing": "surrounds the other object on most sides",
    "attached to": "physically fixed to the other object",
    "hanging from": "suspended from something above",
    "touching": "in contact, without support or enclosure",
    "leaning on": "resting at an angle against it",
    "riding": "a person on a vehicle or animal",
    "holding": "a person carrying it in the hands",
    "looking at": "a person facing it",
}

SYSTEM = (
    "You answer one question about the spatial relation of two objects. "
    "Choose exactly one predicate. Return JSON only."
)


def rows_of(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        if row.get("error") or not row.get("pred"):
            continue
        out[row["item_id"]] = row
    return out


def shortlist(item_id: str, picks: dict[str, list[str]], order: list[str], k: int = 8) -> list[str]:
    out = list(picks.get(item_id, []))
    for p in order:
        if len(out) >= k:
            break
        if p not in out:
            out.append(p)
    return out[:k]


def head(item: dict, evidence: str) -> str:
    return (
        f"A = {item['subject']} ({item['subject_label']})\n"
        f"B = {item['object']} ({item['object_label']})\n\n"
        f"EVIDENCE\n{evidence}\n\n"
    )


def prompt_cascade(item: dict, evidence: str, cands: list[str]) -> str:
    return (
        head(item, evidence)
        + "Which predicate describes how A relates to B? Choose exactly one from the "
        "candidates, copying it verbatim.\n\nCANDIDATES\n"
        + "\n".join(f"- {c}" for c in cands)
        + '\n\nReply as {"predicate": "<one candidate>"}'
    )


def prompt_cue(item: dict, evidence: str, vocab: list[str]) -> str:
    glossary = "\n".join(f"- {p}: {CUES[p]}" for p in vocab if p in CUES)
    return (
        head(item, evidence)
        + "Which predicate describes how A relates to B? Choose exactly one from the "
        "vocabulary, copying it verbatim.\n\n"
        "VOCABULARY\n" + ", ".join(vocab) + "\n\n"
        "DISCRIMINATIVE CUES\n" + glossary + "\n\n"
        "Use the cue that matches what you actually see. If two fit, prefer the more specific one.\n"
        'Reply as {"predicate": "<one of the vocabulary>"}'
    )


def run_condition(condition: str, items: list[dict], scenes: dict, vocab: list[str],
                  picks: dict[str, list[str]], order: list[str], limit: int | None,
                  shuffle: bool = False) -> None:
    path = OUT / f"probe_fix_{condition}{'_shuf' if shuffle else ''}.jsonl"
    done = {json.loads(l)["item_id"] for l in path.open(encoding="utf-8")
            if not json.loads(l).get("error")} if path.exists() else set()
    todo = [i for i in items if i["item_id"] not in done]
    if limit:
        todo = todo[:limit]
    client = OllamaClient(model=R.DEFAULT_MODEL, num_ctx=4096)
    print(f"[{condition}] {len(todo)} to do")
    with path.open("a", encoding="utf-8") as fh:
        for n, item in enumerate(todo, 1):
            scene = scenes[item["scene_id"]]
            evidence, images = R.evidence_for(scene, "img_bbox", item)
            if condition == "cascade":
                cands = shortlist(item["item_id"], picks, order)
                if shuffle:
                    # position bias is severe (55% pick slot 0), so the order has
                    # to be broken before "choose from 8" measures anything
                    import random
                    random.Random(item["item_id"]).shuffle(cands)
                prompt = prompt_cascade(item, evidence, cands)
                schema = {"type": "object",
                          "properties": {"predicate": {"type": "string", "enum": cands}},
                          "required": ["predicate"]}
                extra = {"candidates": cands}
            else:
                prompt = prompt_cue(item, evidence, vocab)
                schema = {"type": "object",
                          "properties": {"predicate": {"type": "string", "enum": vocab}},
                          "required": ["predicate"]}
                extra = {}
            try:
                answer, _ = client.generate(SYSTEM, prompt, schema, images=images)
                row = {"item_id": item["item_id"], "condition": condition,
                       "gold": item["gold_specific"], "pred": answer.get("predicate"),
                       "error": None, **extra}
            except Exception as exc:  # noqa: BLE001
                row = {"item_id": item["item_id"], "condition": condition,
                       "gold": item["gold_specific"], "pred": None,
                       "error": str(exc)[:160], **extra}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            if n % 25 == 0:
                print(f"   {n}/{len(todo)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["cascade", "cue"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--shuffle", action="store_true")
    args = ap.parse_args()

    items, feats = R.build_predicate_items()
    scenes = {s["scene_id"]: s for s in feats["scenes"]}
    vocab = R.vocabulary(feats)
    base = rows_of(BASE)
    # topk rows carry `picks`, not `pred`; rows_of() filters on pred and would
    # silently return {} here, leaving a frequency-only shortlist (recall 46%)
    picks = {}
    if TOPK.exists():
        for line in TOPK.open(encoding="utf-8"):
            row = json.loads(line)
            if not row.get("error") and row.get("picks"):
                picks[row["item_id"]] = row["picks"]
    order = [p for p, _ in Counter(i["gold_specific"] for i in items).most_common()]

    for cond in ([args.only] if args.only else ["cascade", "cue"]):
        run_condition(cond, items, scenes, vocab, picks, order, args.limit, args.shuffle)

    print()
    for cond in ("cascade", "cue"):
        rows = rows_of(OUT / f"probe_fix_{cond}{'_shuf' if args.shuffle else ''}.jsonl")
        if not rows:
            continue
        shared = sorted(set(rows) & set(base))
        hit = sum(1 for i in shared if rows[i]["pred"] == rows[i]["gold"])
        lo, hi = wilson(hit, len(shared))
        only_new = sum(1 for i in shared if rows[i]["pred"] == rows[i]["gold"]
                       and base[i]["pred"]["predicate"] != rows[i]["gold"])
        only_base = sum(1 for i in shared if base[i]["pred"]["predicate"] == rows[i]["gold"]
                        and rows[i]["pred"] != rows[i]["gold"])
        print(f"{cond:8s} n={len(shared):3d}  {hit / len(shared) * 100:5.1f}%  "
              f"[{lo * 100:.1f},{hi * 100:.1f}]  vs baseline "
              f"{only_new:+d}/-{only_base}  McNemar p={mcnemar_exact(only_new, only_base):.4f}")
        if cond == "cascade":
            in_list = [i for i in shared if rows[i]["gold"] in (rows[i].get("candidates") or [])]
            print(f"         shortlist recall {len(in_list)}/{len(shared)} "
                  f"= {len(in_list) / len(shared) * 100:.1f}%")
            if in_list:
                conv = sum(1 for i in in_list if rows[i]["pred"] == rows[i]["gold"])
                print(f"         picker accuracy when gold is listed: {conv}/{len(in_list)} "
                      f"= {conv / len(in_list) * 100:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
