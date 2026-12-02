#!/usr/bin/env python3
"""Run the third method: LLM routing + deterministic execution.

    python scripts/run_tool.py --conditions bbox mask summary --limit 6

Writes rows with mode="tool", so `metrics.methods` can put rule / direct / hybrid
side by side. Routing is scored separately: an item where the model picked a
tool the representation does not offer is a routing failure, not a model error.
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

from scene import data, edit, items, metrics, prompts, represent, temporal, tools  # noqa: E402
from scene.llm import OllamaClient, available_models  # noqa: E402

PRED = ROOT / "results/predictions"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    config = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text(encoding="utf-8"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", default=["bbox", "mask", "summary"])
    ap.add_argument("--tasks", nargs="+", default=["static"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--model", default=config["model"]["name"])
    args = ap.parse_args()

    features = {s["scene_id"]: s for s in data.load_features()["scenes"]}
    raw = {s["scene_id"]: s for s in data.load_scenes()}
    state_cache: dict[str, dict] = {}

    rows = []
    if "static" in args.tasks:
        for item in items.load_items():
            item["task"] = "static"
            rows.append(item)
    if "temporal" in args.tasks:
        rows.extend(temporal.load())
    if args.limit:
        kept, seen = [], {}
        for item in rows:
            key = (item["task"], item["family"])
            seen[key] = seen.get(key, 0) + 1
            if seen[key] <= args.limit:
                kept.append(item)
        rows = kept
    print(f"items: {len(rows)}  conditions: {args.conditions}")

    client = OllamaClient(model=args.model, temperature=0.0, seed=config["model"]["seed"],
                          timeout=config["model"]["timeout_seconds"], num_ctx=config["model"]["num_ctx"])
    if args.model not in available_models():
        print(f"WARNING: {args.model} not found")

    for condition in args.conditions:
        allowed = tools.catalog(condition)
        if not allowed:
            print(f"[{condition}] no tools available; hybrid == direct, skipped")
            continue
        path = PRED / f"{condition}__tool.jsonl"
        done = {r["item_id"] for r in read_jsonl(path) if not r.get("error")}
        todo = [item for item in rows if item["item_id"] not in done]
        print(f"[{condition}] tool items to run: {len(todo)} (catalog size {len(allowed)})")
        status_counts = Counter()
        for index, item in enumerate(todo, 1):
            if item.get("task") == "temporal":
                sid = item["scene_id"]
                if sid not in state_cache:
                    state_cache[sid] = edit.initial_state(raw[sid])
                state = state_cache[sid]
                view = {"width": state["canvas"][0], "height": state["canvas"][1], "objects": state["objects"]}
                scene_for_tools = state
                log = edit.log_text(item["events"], item["at_seq"])
            else:
                view = features[item["scene_id"]]
                scene_for_tools = view
                log = None
            evidence = represent.render(view, condition)
            row = {"condition": condition, "mode": "tool", "task": item["task"],
                   "item_id": item["item_id"], "scene_id": item["scene_id"], "family": item["family"],
                   "question": item["question"], "gold": item["gold"], "gold_kind": item["gold_kind"]}
            try:
                proposal, meta = client.generate(prompts.TOOL_SYSTEM,
                                                 prompts.build_tool(view, item, evidence, condition, allowed, log),
                                                 "tool_call")
                answer, status = tools.run(condition, item, scene_for_tools, proposal)
                row.update(proposal=proposal, routing=status, answer=answer, error=None,
                           prompt_tokens=meta.get("prompt_tokens"), latency_seconds=meta.get("latency_seconds"))
            except Exception as exc:  # noqa: BLE001
                row.update(proposal=None, routing="exception", answer=None, error=str(exc),
                           prompt_tokens=None, latency_seconds=None)
            result = metrics.score(item, row.get("answer"), row.get("error"))
            row.update(value=result["value"], correct=result["correct"], parse_error=result["parse_error"])
            append(path, row)
            status_counts[row["routing"]] += 1
            if index % 10 == 0 or index == len(todo):
                print(f"  [{condition}] {index}/{len(todo)} routing={dict(status_counts)}", flush=True)

    print("\nrouting summary")
    for condition in args.conditions:
        path = PRED / f"{condition}__tool.jsonl"
        rows_c = read_jsonl(path)
        if rows_c:
            print(f"  {condition}: {dict(Counter(r.get('routing') for r in rows_c))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
