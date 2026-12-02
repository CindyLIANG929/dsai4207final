#!/usr/bin/env python3
"""Stage 3: cross-image questions, direct versus tool-assisted.

    python scripts/run_stage3.py --per-family 8

Reuses the `direct` rows already collected by the main experiment (same items,
same evidence) and only collects the tool-assisted side, so the two columns are
directly comparable and no call is spent twice.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import data, edit, metrics, represent, stage3, temporal  # noqa: E402
from scene.llm import OllamaClient, available_models  # noqa: E402

OUT = ROOT / "results/stage3"
PRED = ROOT / "results/predictions"

SYSTEM = """You do not compute the answer. You choose one tool that determines it, and you pass its arguments.

The evidence is the state at seq 0. The edit log has not been applied. Any question about a later
state must go through a tool that replays the log.

Return one JSON object: {"tool": "<name>", "args": {...}}. If no tool can determine the answer,
return {"tool": "none"}."""

PROPOSAL_SCHEMA = {"type": "object", "properties": {"tool": {"type": "string"},
                                                    "args": {"type": "object"}},
                   "required": ["tool"]}


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def prompt(item: dict, evidence: str, log: str, tools: list[dict]) -> str:
    listing = "\n".join(f'- {t["name"]}({", ".join(t["args"])}): {t["desc"]}' for t in tools) or "(none)"
    return "\n".join([
        f"EVIDENCE (state at seq 0):\n{evidence}",
        "",
        "EDIT LOG (not applied yet):",
        log,
        "",
        f"QUESTION: {item['question']}",
        "",
        "AVAILABLE TOOLS:",
        listing,
        "",
        'Return {"tool": "<name>", "args": {...}} or {"tool": "none"}.',
    ])


def main() -> int:
    config = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text(encoding="utf-8"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-family", type=int, default=8)
    ap.add_argument("--conditions", nargs="+", default=["bbox", "mask", "summary"])
    ap.add_argument("--model", default=config["model"]["name"])
    args = ap.parse_args()

    items = temporal.load()
    chosen, seen = [], Counter()
    for item in items:
        if seen[item["family"]] < args.per_family:
            seen[item["family"]] += 1
            chosen.append(item)
    print(f"stage 3 items: {len(chosen)} {dict(seen)}")

    raw = {s["scene_id"]: s for s in data.load_scenes()}
    OUT.mkdir(parents=True, exist_ok=True)
    client = OllamaClient(model=args.model, temperature=0.0, seed=config["model"]["seed"],
                          timeout=config["model"]["timeout_seconds"], num_ctx=config["model"]["num_ctx"])
    if args.model not in available_models():
        print("WARNING: model not available")

    state_cache: dict[str, dict] = {}

    def state_of(scene_id: str) -> dict:
        if scene_id not in state_cache:
            state_cache[scene_id] = edit.initial_state(raw[scene_id])
        return state_cache[scene_id]

    for condition in args.conditions:
        tools = stage3.catalog(condition)
        if not tools:
            print(f"[{condition}] no tools; stage 3 is not defined for perception-only input")
            continue
        path = OUT / f"{condition}__hybrid.jsonl"
        done = {r["item_id"] for r in load(path) if not r.get("error")}
        todo = [i for i in chosen if i["item_id"] not in done]
        print(f"[{condition}] hybrid items to run: {len(todo)}")
        for index, item in enumerate(todo, 1):
            state = state_of(item["scene_id"])
            view = {"width": state["canvas"][0], "height": state["canvas"][1], "objects": state["objects"]}
            evidence = represent.render(view, condition)
            log = edit.log_text(item["events"], item["at_seq"])
            row = {"stage": 3, "condition": condition, "method": "hybrid", "task": "cross_image",
                   "item_id": item["item_id"], "scene_id": item["scene_id"], "family": item["family"],
                   "question": item["question"], "gold": item["gold"], "gold_kind": item["gold_kind"]}
            try:
                proposal, meta = client.generate(SYSTEM, prompt(item, evidence, log, tools), PROPOSAL_SCHEMA)
                ans, status = stage3.answer(condition, item, state, proposal)
                row.update(proposal=proposal, routing=status, answer=ans, error=None,
                           prompt_tokens=meta.get("prompt_tokens"), latency_seconds=meta.get("latency_seconds"))
            except Exception as exc:  # noqa: BLE001
                row.update(proposal=None, routing="exception", answer=None, error=str(exc),
                           prompt_tokens=None, latency_seconds=None)
            result = metrics.score(item, row.get("answer"), row.get("error"))
            row.update(value=result["value"], correct=result["correct"], parse_error=result["parse_error"])
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            if index % 10 == 0:
                print(f"   {index}/{len(todo)}", flush=True)

    # aggregate: direct rows are read from the main experiment, same item ids
    summary = {}
    for condition in args.conditions:
        if not stage3.catalog(condition):
            continue
        ids = {i["item_id"] for i in chosen}
        direct = [r for r in load(PRED / f"{condition}.jsonl") if r["item_id"] in ids and r.get("task") == "temporal"]
        hybrid = load(OUT / f"{condition}__hybrid.jsonl")
        by_family = defaultdict(lambda: {"direct": [], "hybrid": []})
        for row in direct:
            by_family[row["family"]]["direct"].append(row["correct"])
        for row in hybrid:
            if not row.get("error"):
                by_family[row["family"]]["hybrid"].append(row["correct"])
        table = {}
        for family, block in by_family.items():
            table[family] = {
                "n": len(block["direct"]),
                "direct": round(sum(block["direct"]) / len(block["direct"]), 4) if block["direct"] else None,
                "hybrid": round(sum(block["hybrid"]) / len(block["hybrid"]), 4) if block["hybrid"] else None,
            }
        summary[condition] = table

    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{'condition':10s}{'family':16s}{'n':>5s}{'direct':>9s}{'hybrid':>9s}")
    for condition, table in summary.items():
        for family, block in sorted(table.items()):
            d = "—" if block["direct"] is None else f"{block['direct'] * 100:.1f}"
            h = "—" if block["hybrid"] is None else f"{block['hybrid'] * 100:.1f}"
            print(f"{condition:10s}{family:16s}{block['n']:>5d}{d:>9s}{h:>9s}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
