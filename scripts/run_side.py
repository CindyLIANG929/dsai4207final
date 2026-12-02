#!/usr/bin/env python3
"""Is left/right worth adding to the positional taxonomy?

Left/right is a pure comparison of x-centroids: a coordinate reader does it
perfectly. The question is whether it *discriminates* -- if the model already
gets it from the text, and the label-only control is at chance, then adding it
just pads every score with a task nobody fails.

Four conditions on the same items:
    bbox / mask / summary   coordinates present
    labels                  no coordinates at all -- must be chance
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

OUT = ROOT / "results/side"
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string", "enum": ["left", "right"]}},
          "required": ["answer"]}
SYSTEM = """You answer one question about two objects using only the evidence given.
Return exactly "left" or "right" depending on which side the first object is on.
Return one JSON object."""


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def build(count: int = 40) -> list[dict]:
    items = []
    for scene in stage1.build_features()["scenes"]:
        for rel in scene["relations"]:
            s, o = scene["objects"][rel["subject_id"]], scene["objects"][rel["object_id"]]
            dx = s["centroid"][0] - o["centroid"][0]
            if abs(dx) < 0.15 * scene["width"]:
                continue          # only pairs that are clearly on one side
            items.append({
                "task": "side", "item_id": f"{scene['scene_id']}__side__{rel['subject_id']}__{rel['object_id']}",
                "scene_id": scene["scene_id"], "subject": rel["subject_id"], "object": rel["object_id"],
                "gold": "left" if dx < 0 else "right",
                "question": (f"Is {rel['subject_id']} ({s['label']}) to the left of "
                             f"{rel['object_id']} ({o['label']}), or to its right?"),
            })
            if len(items) >= count * 4:
                break
        if len(items) >= count * 4:
            break
    items.sort(key=lambda i: i["item_id"])
    # balanced halves so a constant answer scores 50%
    left = [i for i in items if i["gold"] == "left"][:count]
    right = [i for i in items if i["gold"] == "right"][: min(count, len(items) - len(left))]
    keep = min(len(left), len(right))
    return sorted(left[:keep] + right[:keep], key=lambda i: i["item_id"])


def main() -> int:
    config = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text(encoding="utf-8"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--conditions", nargs="+", default=["bbox", "mask", "summary", "labels"])
    ap.add_argument("--model", default=config["model"]["name"])
    args = ap.parse_args()

    items = build(args.count)
    by_scene = {s["scene_id"]: s for s in stage1.build_features()["scenes"]}
    print(f"side items: {len(items)}  gold {dict(Counter(i['gold'] for i in items))}")
    OUT.mkdir(parents=True, exist_ok=True)
    client = OllamaClient(model=args.model, temperature=0.0, seed=config["model"]["seed"],
                          timeout=config["model"]["timeout_seconds"], num_ctx=config["model"]["num_ctx"])
    if args.model not in available_models():
        print("WARNING: model not available")

    for condition in args.conditions:
        path = OUT / f"{condition}.jsonl"
        done = {r["item_id"] for r in load(path) if not r.get("error")}
        todo = [i for i in items if i["item_id"] not in done]
        if not todo:
            continue
        print(f"[{condition}] {len(todo)}")
        for index, item in enumerate(todo, 1):
            scene = by_scene[item["scene_id"]]
            evidence = represent.render(scene, condition)
            row = {"condition": condition, "item_id": item["item_id"], "gold": item["gold"]}
            if condition == "rule":
                row["pred"] = None
            try:
                answer, meta = client.generate(
                    SYSTEM, f"EVIDENCE:\n{evidence}\n\nQUESTION: {item['question']}\n\n"
                            'Return {"answer": "left"} or {"answer": "right"}.', SCHEMA)
                pred = str(answer.get("answer", "")).strip().lower()
                row.update(pred=pred, error=None, prompt_tokens=meta.get("prompt_tokens"),
                           latency_seconds=meta.get("latency_seconds"))
            except Exception as exc:  # noqa: BLE001
                row.update(pred=None, error=str(exc), prompt_tokens=None, latency_seconds=None)
            row["correct"] = row.get("pred") == item["gold"]
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    # the rule is exact by construction, so it needs no calls
    rule_path = OUT / "rule.jsonl"
    with rule_path.open("w", encoding="utf-8") as handle:
        for item in items:
            s = by_scene[item["scene_id"]]["objects"][item["subject"]]
            o = by_scene[item["scene_id"]]["objects"][item["object"]]
            pred = "left" if s["centroid"][0] < o["centroid"][0] else "right"
            handle.write(json.dumps({"condition": "rule", "item_id": item["item_id"], "gold": item["gold"],
                                     "pred": pred, "correct": pred == item["gold"], "error": None},
                                    ensure_ascii=False) + "\n")

    summary = {}
    print(f"\n{'condition':10s}{'n':>5s}{'accuracy':>10s}")
    for condition in args.conditions + ["rule"]:
        rows = [r for r in load(OUT / f"{condition}.jsonl") if not r.get("error")]
        if not rows:
            continue
        acc = sum(r["correct"] for r in rows) / len(rows)
        summary[condition] = {"n": len(rows), "accuracy": round(acc, 4)}
        print(f"{condition:10s}{len(rows):>5d}{acc * 100:>10.1f}")
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
