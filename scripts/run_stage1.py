#!/usr/bin/env python3
"""Stage 1: static relations, asked in PSG's own vocabulary.

    python scripts/run_stage1.py
    python scripts/run_stage1.py --conditions bbox mask

One item per annotated relation, sampled balanced over PSG's seven families. The
model picks one of the 56 published predicates; every answer is scored three ways:

    exact    the predicate itself
    family   one of the seven published groups
    layout   the collapsed positional class (above / below / beside / overlap)

Methods:
    rule     gradient boosting over geometry, answered in the same vocabulary
             (it can only emit the generic word for its layout)
    direct   the model reads the evidence
    hint     the model also sees the rule's layout, as a suggestion
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import coord_only, represent, stage1, taxonomy  # noqa: E402
from scene.llm import OllamaClient, available_models  # noqa: E402

OUT = ROOT / "results/stage1"
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string", "enum": taxonomy.PREDICATES}},
          "required": ["answer"]}

SYSTEM = """You answer questions about two objects in an image using only the evidence provided.

Choose exactly one relationship from the published list, copied verbatim.
Answer from the evidence, not from what such a scene usually looks like.
Do not explain. Return one JSON object."""


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def prompt_for(item: dict, evidence: str, hint: str | None = None) -> str:
    tail = taxonomy.template()
    if hint:
        tail += (f"\n\nA geometric check on the same evidence suggests the layout is `{hint}`. "
                 "Use it only as a starting point.")
    return f"EVIDENCE:\n{evidence}\n\nQUESTION: {item['question']}\n\n{tail}\n\nReturn one JSON object."


def score(item: dict, pred: str | None) -> dict:
    pred = (pred or "").strip().lower()
    return {
        "exact": pred == item["gold"],
        "family": taxonomy.family(pred) == item["gold_family"],
        "layout": taxonomy.layout(pred) == item["gold_layout"],
    }


def main() -> int:
    config = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text(encoding="utf-8"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-family", type=int, default=8)
    ap.add_argument("--conditions", nargs="+", default=["bbox", "mask", "summary"])
    ap.add_argument("--methods", nargs="+", default=["rule", "direct", "hint"])
    ap.add_argument("--model", default=config["model"]["name"])
    args = ap.parse_args()

    info = stage1.write_relations(per_family=args.per_family, seed=config["items"]["seed"])
    print("items:", json.dumps(info["by_family"], ensure_ascii=False))
    items = load(ROOT / "results/items/stage1_items.jsonl")
    scenes = {s["scene_id"]: s for s in stage1.build_features()["scenes"]}

    OUT.mkdir(parents=True, exist_ok=True)
    client = None
    if {"direct", "hint"} & set(args.methods):
        client = OllamaClient(model=args.model, temperature=0.0, seed=config["model"]["seed"],
                              timeout=config["model"]["timeout_seconds"], num_ctx=config["model"]["num_ctx"])
        if args.model not in available_models():
            print(f"WARNING: {args.model} not available")

    rule_layouts = coord_only.predict_map()

    for condition in args.conditions:
        for method in args.methods:
            path = OUT / f"relation__{condition}__{method}.jsonl"
            done = {r["item_id"] for r in load(path) if not r.get("error")}
            todo = [i for i in items if i["item_id"] not in done]
            if not todo:
                continue
            print(f"[{condition}/{method}] {len(todo)}")
            for index, item in enumerate(todo, 1):
                scene = scenes[item["scene_id"]]
                evidence = represent.render(scene, condition)
                layout_pred = rule_layouts.get((item["scene_id"], item["subject"], item["object"])) \
                    or stage1.rule_coarse(scene, item["subject"], item["object"], condition)
                row = {"stage": 1, "task": "relation", "method": method, "condition": condition,
                       "item_id": item["item_id"], "scene_id": item["scene_id"],
                       "subject": item["subject"], "object": item["object"],
                       "gold": item["gold"], "gold_family": item["gold_family"],
                       "gold_layout": item["gold_layout"], "rule_layout": layout_pred}

                if method == "rule":
                    row.update(pred=taxonomy.GENERIC.get(layout_pred, "on"), error=None, prompt_tokens=0)
                else:
                    try:
                        answer, meta = client.generate(
                            SYSTEM, prompt_for(item, evidence, layout_pred if method == "hint" else None),
                            SCHEMA)
                        row.update(pred=str(answer.get("answer", "")).strip().lower(), error=None,
                                   prompt_tokens=meta.get("prompt_tokens"))
                    except Exception as exc:  # noqa: BLE001
                        row.update(pred=None, error=str(exc), prompt_tokens=None)

                row.update(score(item, row["pred"]))
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                if index % 20 == 0:
                    print(f"   {index}/{len(todo)}", flush=True)

    print(f"\n{'cell':30s}{'n':>5s}{'exact':>8s}{'family':>9s}{'layout':>9s}")
    summary = {}
    for path in sorted(OUT.glob("relation__*.jsonl")):
        rows = [r for r in load(path) if not r.get("error")]
        if not rows:
            continue
        key = path.stem.replace("relation__", "")
        block = {level: round(sum(r[level] for r in rows) / len(rows), 4)
                 for level in ("exact", "family", "layout")}
        block["n"] = len(rows)
        summary[key] = block
        print(f"{key:30s}{len(rows):>5d}{block['exact'] * 100:>8.1f}{block['family'] * 100:>9.1f}"
              f"{block['layout'] * 100:>9.1f}")
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
