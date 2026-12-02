#!/usr/bin/env python3
"""Does the official 56-predicate vocabulary help, or is the 3-class prompt the problem?

Same items as stage 1's layout task, same evidence, one difference: the model
chooses from PSG's published taxonomy, grouped into its seven families, instead
of three collapsed classes. Three scores come out of one answer:

    exact      the PSG predicate itself
    category   the published family (positional / object-object / actions / ...)
    layout     the collapsed three-class layout used elsewhere in this project

If `layout` lands near the 3-class number, the vocabulary was never the limit.
If it jumps, the earlier prompt was hiding a capability.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import represent, stage1  # noqa: E402
from scene.llm import OllamaClient, available_models  # noqa: E402

OUT = ROOT / "results/taxonomy"

# PSG's published grouping of its 56 predicates.
GROUPS = {
    "Positional Relations": ["over", "in front of", "beside", "on", "in", "attached to"],
    "Common Object-Object Relations": ["hanging from", "on back of", "falling off", "going down", "painted on"],
    "Common Actions": ["walking on", "running on", "crossing", "standing on", "lying on", "sitting on",
                       "leaning on", "flying over", "jumping over", "jumping from", "wearing", "holding",
                       "carrying", "looking at", "guiding", "kissing", "eating", "drinking", "feeding",
                       "biting", "catching", "picking", "playing with", "chasing", "climbing", "cleaning",
                       "playing", "touching", "pushing", "pulling", "opening"],
    "Human Actions": ["cooking", "talking to", "throwing", "slicing"],
    "Actions in Traffic Scene": ["driving", "riding", "parked on", "driving on"],
    "Actions in Sports Scene": ["about to hit", "kicking", "swinging"],
    "Interaction between Background": ["entering", "exiting", "enclosing"],
}
CATEGORY_OF = {p: g for g, preds in GROUPS.items() for p in preds}
ALL_PREDICATES = list(CATEGORY_OF)

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string", "enum": ALL_PREDICATES}},
          "required": ["answer"]}

SYSTEM = """You answer questions about two objects in an image using only the evidence provided.

Choose exactly one relationship from the published list, copied verbatim.
Do not explain. Return one JSON object."""


def taxonomy_block() -> str:
    lines = []
    for group, preds in GROUPS.items():
        lines.append(f"- {group} ({len(preds)}): " + ", ".join(preds))
    return "RELATIONSHIPS (choose one, verbatim):\n" + "\n".join(lines)


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def main() -> int:
    config = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text(encoding="utf-8"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", default=["bbox"])
    ap.add_argument("--model", default=config["model"]["name"])
    args = ap.parse_args()

    items = [json.loads(line) for line in
             (ROOT / "results/items/stage1_items.jsonl").open(encoding="utf-8") if line.strip()]
    items = [i for i in items if i["task"] == "layout"]
    scenes = {s["scene_id"]: s for s in stage1.build_features()["scenes"]}
    print(f"items: {len(items)}  gold predicates {dict(Counter(i['predicate'] for i in items))}")

    OUT.mkdir(parents=True, exist_ok=True)
    client = OllamaClient(model=args.model, temperature=0.0, seed=config["model"]["seed"],
                          timeout=config["model"]["timeout_seconds"], num_ctx=config["model"]["num_ctx"])
    if args.model not in available_models():
        print("WARNING: model not available")

    for condition in args.conditions:
        path = OUT / f"{condition}.jsonl"
        done = {r["item_id"] for r in load(path) if not r.get("error")}
        todo = [i for i in items if i["item_id"] not in done]
        print(f"[{condition}] {len(todo)}")
        for item in todo:
            evidence = represent.render(scenes[item["scene_id"]], condition)
            prompt = (f"EVIDENCE:\n{evidence}\n\nQUESTION: {item['question']}\n\n"
                      f"{taxonomy_block()}\n\nReturn one JSON object.")
            row = {"condition": condition, "item_id": item["item_id"],
                   "gold_predicate": item["predicate"], "gold_layout": item["gold"]}
            try:
                answer, meta = client.generate(SYSTEM, prompt, SCHEMA)
                pred = str(answer.get("answer", "")).strip().lower()
                row.update(pred=pred, error=None, prompt_tokens=meta.get("prompt_tokens"))
            except Exception as exc:  # noqa: BLE001
                row.update(pred=None, error=str(exc), prompt_tokens=None)
            row["exact"] = row["pred"] == row["gold_predicate"]
            row["category"] = CATEGORY_OF.get(row["pred"]) == CATEGORY_OF.get(row["gold_predicate"])
            row["layout"] = stage1.LAYOUT_OF.get(row["pred"]) == item["gold"]
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\n{'condition':10s}{'n':>5s}{'exact %':>9s}{'category %':>12s}{'layout %':>10s}")
    summary = {}
    for condition in args.conditions:
        rows = [r for r in load(OUT / f"{condition}.jsonl") if not r.get("error")]
        if not rows:
            continue
        block = {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in ("exact", "category", "layout")}
        block["n"] = len(rows)
        summary[condition] = block
        print(f"{condition:10s}{len(rows):>5d}{block['exact'] * 100:>9.1f}"
              f"{block['category'] * 100:>12.1f}{block['layout'] * 100:>10.1f}")
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
