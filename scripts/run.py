"""Run the experiment: deterministic oracle + model, static and temporal.

    python scripts/run.py --limit 4                     # smoke
    python scripts/run.py --tasks static temporal       # full

Static items ask about the scene as given. Temporal items ask after an edit
sequence: the evidence is the *initial* state in the chosen representation plus
the log, so the model must propagate the edits itself. Every result is appended
immediately, so a run resumes without losing work.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import data, edit, items, metrics, oracle, prompts, represent, temporal  # noqa: E402
from scene.llm import FAMILY_SCHEMA, OllamaClient, available_models  # noqa: E402

CONFIG = ROOT / "configs/experiment.yaml"
PRED = ROOT / "results/predictions"
METRICS = ROOT / "results/metrics/metrics.json"


def load_config() -> dict:
    return yaml.safe_load(CONFIG.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def existing(path: Path) -> set[str]:
    """Item ids with a successful row. Failed rows are retried on resume."""
    return {row["item_id"] for row in read_jsonl(path) if not row.get("error")}


def dedupe(rows: list[dict]) -> list[dict]:
    latest = {}
    for row in rows:
        latest[(row["condition"], row["mode"], row["item_id"])] = row
    return list(latest.values())


def append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    config = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", default=config["conditions"])
    ap.add_argument("--tasks", nargs="+", default=["static", "temporal"])
    ap.add_argument("--limit", type=int, default=0, help="max items per (task, family)")
    ap.add_argument("--per-family", type=int, default=config["items"]["per_family"])
    ap.add_argument("--temporal-per-family", type=int, default=config["items"].get("temporal_per_family", 24))
    ap.add_argument("--model", default=config["model"]["name"])
    ap.add_argument("--oracle-only", action="store_true")
    ap.add_argument("--rebuild-items", action="store_true")
    args = ap.parse_args()

    data.build_all()
    features = {scene["scene_id"]: scene for scene in data.load_features()["scenes"]}
    raw_scenes = {scene["scene_id"]: scene for scene in data.load_scenes()}
    state_cache: dict[str, dict] = {}

    if args.rebuild_items or not items.ITEMS.exists():
        print(f"static items: {items.write_items(per_family=args.per_family, seed=config['items']['seed'])}")
    if args.rebuild_items or not temporal.ITEMS.exists():
        print(f"temporal items: {temporal.write(per_family=args.temporal_per_family, seed=config['items']['seed'])}")

    item_rows = []
    if "static" in args.tasks:
        for row in items.load_items():
            row["task"] = "static"
            item_rows.append(row)
    if "temporal" in args.tasks:
        item_rows.extend(temporal.load())
    if args.limit:
        kept, seen = [], {}
        for row in item_rows:
            key = (row["task"], row["family"])
            seen[key] = seen.get(key, 0) + 1
            if seen[key] <= args.limit:
                kept.append(row)
        item_rows = kept
    print(f"items: {len(item_rows)}  conditions: {args.conditions}")

    def initial_state(scene_id: str) -> dict:
        if scene_id not in state_cache:
            state_cache[scene_id] = edit.initial_state(raw_scenes[scene_id])
        return state_cache[scene_id]

    def evidence_for(item: dict, condition: str):
        """(prompt_scene, evidence, log, oracle_input) for one item."""
        scene_id = item["scene_id"]
        if item.get("task") != "temporal":
            scene = features[scene_id]
            view = {"width": scene["width"], "height": scene["height"], "objects": scene["objects"]}
            return view, represent.render(scene, condition), None, scene
        state = initial_state(scene_id)
        view = {"width": state["canvas"][0], "height": state["canvas"][1], "objects": state["objects"]}
        return view, represent.render(view, condition), edit.log_text(item["events"], item["at_seq"]), state

    PRED.mkdir(parents=True, exist_ok=True)

    # 1. deterministic ceiling
    for condition in args.conditions:
        if not oracle.has_oracle(condition):
            print(f"[{condition}] no oracle (perception condition)")
            continue
        path = PRED / f"{condition}__oracle.jsonl"
        done = existing(path)
        todo = [item for item in item_rows if item["item_id"] not in done]
        for item in todo:
            _, _, _, oracle_input = evidence_for(item, condition)
            answer = (oracle.temporal_answer(condition, item, oracle_input)
                      if item.get("task") == "temporal" else oracle.answer(condition, item, oracle_input))
            result = metrics.score(item, answer)
            append(path, {
                "condition": condition, "mode": "oracle", "task": item.get("task", "static"),
                "item_id": item["item_id"], "scene_id": item["scene_id"], "family": item["family"],
                "gold": item["gold"], "gold_kind": item["gold_kind"], "answer": answer,
                "value": result["value"], "correct": result["correct"],
                "parse_error": result["parse_error"], "prompt_tokens": 0, "latency_seconds": 0.0,
            })
        print(f"[{condition}] oracle rows written: {len(todo)}")

    # 2. model pass
    if not args.oracle_only:
        client = OllamaClient(model=args.model, temperature=config["model"]["temperature"],
                              seed=config["model"]["seed"], timeout=config["model"]["timeout_seconds"],
                              num_ctx=config["model"]["num_ctx"], think=config["model"].get("think", False))
        if args.model not in available_models():
            print(f"WARNING: {args.model} not found. available={available_models()}")
        for condition in args.conditions:
            path = PRED / f"{condition}.jsonl"
            done = existing(path)
            todo = [item for item in item_rows if item["item_id"] not in done]
            print(f"[{condition}] model items to run: {len(todo)}")
            for index, item in enumerate(todo, 1):
                view, evidence, log, _ = evidence_for(item, condition)
                images = [data.image_b64(features[item["scene_id"]])] if condition == "pixels" else None
                row = {"condition": condition, "mode": "model", "task": item.get("task", "static"),
                       "item_id": item["item_id"], "scene_id": item["scene_id"], "family": item["family"],
                       "question": item["question"], "gold": item["gold"], "gold_kind": item["gold_kind"],
                       "answerable_by": item["answerable_by"],
                       "approx_prompt_tokens": represent.approx_tokens(evidence)}
                try:
                    answer, meta = client.generate(
                        prompts.SYSTEM, prompts.build(view, item, evidence, condition, log=log),
                        FAMILY_SCHEMA[item["family"]], images=images)
                    row.update(answer=answer, error=None,
                               prompt_tokens=meta.get("prompt_tokens"),
                               latency_seconds=meta.get("latency_seconds"))
                except Exception as exc:  # noqa: BLE001
                    row.update(answer=None, error=str(exc), prompt_tokens=None, latency_seconds=None)
                result = metrics.score(item, row.get("answer"), row.get("error"))
                row.update(value=result["value"], correct=result["correct"], parse_error=result["parse_error"])
                append(path, row)
                if index % 10 == 0 or index == len(todo):
                    print(f"  [{condition}] {index}/{len(todo)} last_correct={row['correct']}", flush=True)

    # 3. aggregate
    keep = {item["item_id"] for item in item_rows}
    rows = []
    for condition in args.conditions:
        rows.extend(r for r in read_jsonl(PRED / f"{condition}.jsonl") if r["item_id"] in keep)
        rows.extend(r for r in read_jsonl(PRED / f"{condition}__oracle.jsonl") if r["item_id"] in keep)
        rows.extend(r for r in read_jsonl(PRED / f"{condition}__tool.jsonl") if r["item_id"] in keep)
    rows = dedupe(rows)
    summary = metrics.aggregate(rows, args.conditions)
    summary["common_subset"] = metrics.common_subset(rows, args.conditions)
    summary["by_task"] = metrics.by_task(rows, args.conditions)
    summary["methods"] = metrics.methods(rows, args.conditions)
    summary["model"] = args.model
    summary["items"] = len(item_rows)
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    METRICS.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== condition summary ===")
    print(f"{'condition':9s} {'static':>8s} {'temporal':>9s} {'all':>7s}")
    for condition, block in summary["cells"].items():
        st = summary["by_task"]["static"]["cells"].get(condition, {}).get("overall_accuracy")
        tp = summary["by_task"]["temporal"]["cells"].get(condition, {}).get("overall_accuracy")
        print(f"{condition:9s} {str(st):>8s} {str(tp):>9s} {str(block['overall_accuracy']):>7s}")
    print(f"wrote {METRICS.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
