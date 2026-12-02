#!/usr/bin/env python3
"""Stage 2: the relation after an edit log, asked in PSG's vocabulary.

    python scripts/run_stage2.py --regime final
    python scripts/run_stage2.py --regime traj --conditions bbox mask

How the history is handed over:
    log      state at seq 0 + the log        the model must simulate the edits
    traj     every frame with its operation   the model reads a trajectory
    final    only the state at seq t          the model reads the answer off a frame
    initial  the state at seq 0               the baseline for change detection

Two numbers come out:
    layout at t   against the geometric label, same vocabulary as stage 1
    detected      whether the model's answer moved when the relation moved, which
                  needs no agreed definition at all -- only the initial run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import edit, represent, stage1, stage2, taxonomy  # noqa: E402
from scene.llm import OllamaClient, available_models  # noqa: E402
from scene.oracle import replay  # noqa: E402

OUT = ROOT / "results/stage2"
SCHEMA = {"type": "object", "properties": {"answer": {"type": "string", "enum": taxonomy.PREDICATES}},
          "required": ["answer"]}

SYSTEM = """You answer questions about two objects in an image using only the evidence provided.

Choose exactly one relationship from the published list, copied verbatim.
The evidence may include earlier frames and the operations between them.
Do not explain. Return one JSON object."""


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def replay_scene(state: dict, events: list[dict], at: int) -> dict:
    objects = {}
    for oid, obj in state["objects"].items():
        rep = replay("bbox", state, events, oid, at)
        box = rep["bbox"]
        objects[oid] = {"id": oid, "label": obj["label"], "bbox": box, "extent": box,
                        "area": max(1.0, (box[2] - box[0]) * (box[3] - box[1])),
                        "fill": None, "components": None, "spans": rep["spans"],
                        "centroid": rep["centroid"], "layer": rep["layer"]}
    return {"width": state["canvas"][0], "height": state["canvas"][1], "objects": objects}


def main() -> int:
    config = yaml.safe_load((ROOT / "configs/experiment.yaml").read_text(encoding="utf-8"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", default=["bbox", "mask"])
    ap.add_argument("--methods", nargs="+", default=["rule", "direct"])
    ap.add_argument("--scenes", type=int, default=60)
    ap.add_argument("--regime", default="final", choices=["log", "traj", "final", "initial"])
    ap.add_argument("--model", default=config["model"]["name"])
    args = ap.parse_args()

    info = stage2.write(per_scene=1, scenes=args.scenes, seed=config["items"]["seed"])
    print("stage 2 items:", json.dumps({k: v for k, v in info.items() if k != "path"}, ensure_ascii=False))
    items = stage2.load()
    raw = {s["scene_id"]: s for s in stage1.load_dataset()}
    states: dict[str, dict] = {}

    OUT.mkdir(parents=True, exist_ok=True)
    client = None
    if "direct" in args.methods:
        client = OllamaClient(model=args.model, temperature=0.0, seed=config["model"]["seed"],
                              timeout=config["model"]["timeout_seconds"], num_ctx=config["model"]["num_ctx"])
        if args.model not in available_models():
            print("WARNING: model not available")

    for condition in args.conditions:
        for method in args.methods:
            path = OUT / f"{condition}__{method}__{args.regime}.jsonl"
            done = {r["item_id"] for r in load(path) if not r.get("error")}
            todo = [i for i in items if i["item_id"] not in done]
            if not todo:
                continue
            print(f"[{condition}/{method}/{args.regime}] {len(todo)}")
            for index, item in enumerate(todo, 1):
                sid = item["scene_id"]
                if sid not in states:
                    states[sid] = edit.initial_state(raw[sid])
                state = states[sid]
                view = {"width": state["canvas"][0], "height": state["canvas"][1], "objects": state["objects"]}
                at = item["at_seq"]

                if args.regime == "traj":
                    parts = []
                    for seq in range(at + 1):
                        snap = edit.state_at(state, item["events"], seq)
                        frame = {"width": snap["canvas"][0], "height": snap["canvas"][1],
                                 "objects": snap["objects"]}
                        parts.append(f"--- SEQ {seq} ---\n" + represent.render(frame, condition))
                        ops = [e for e in item["events"] if e["seq"] == seq]
                        if ops:
                            parts.append("OPERATION: " + ", ".join(edit.describe(e) for e in ops))
                    head = "The evidence is a sequence of canvas states; each operation is shown between frames."
                    body = "\n\n".join(parts)
                elif args.regime == "final":
                    snap = edit.state_at(state, item["events"], at)
                    frame = {"width": snap["canvas"][0], "height": snap["canvas"][1], "objects": snap["objects"]}
                    head = "The evidence is the canvas after the edits were applied."
                    body = represent.render(frame, condition) + "\n\nOPERATIONS APPLIED:\n" + \
                        edit.log_text(item["events"], at)
                elif args.regime == "initial":
                    head = "The evidence is the canvas at the start, before any edit."
                    body = represent.render(view, condition)
                else:
                    head = "The evidence is the state at seq 0. The edit log has NOT been applied."
                    body = represent.render(view, condition) + "\n\nEDIT LOG (not applied yet):\n" + \
                        edit.log_text(item["events"], at)

                rule_layout = stage1.rule_coarse(replay_scene(state, item["events"], at),
                                                 item["subject"], item["object"], condition)
                row = {"stage": 2, "task": "relation_at_t", "method": method, "condition": condition,
                       "regime": args.regime, "item_id": item["item_id"], "scene_id": sid,
                       "subject": item["subject"], "object": item["object"],
                       "gold_layout": item["gold"], "gold_changed": item["changed"],
                       "rule_layout": rule_layout}

                if method == "rule":
                    row.update(pred=taxonomy.GENERIC.get(rule_layout, "on"), error=None, prompt_tokens=0)
                else:
                    question = (f"After the edits through seq {at}, which relation holds between "
                                f"{item['subject']} and {item['object']}?")
                    prompt = (f"{head}\n\n{body}\n\nQUESTION: {question}\n\n"
                              f"{taxonomy.template()}\n\nReturn one JSON object.")
                    try:
                        answer, meta = client.generate(SYSTEM, prompt, SCHEMA)
                        row.update(pred=str(answer.get("answer", "")).strip().lower(), error=None,
                                   prompt_tokens=meta.get("prompt_tokens"))
                    except Exception as exc:  # noqa: BLE001
                        row.update(pred=None, error=str(exc), prompt_tokens=None)

                row["layout_correct"] = taxonomy.layout(row["pred"]) == item["gold"]
                with path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                if index % 20 == 0:
                    print(f"   {index}/{len(todo)}", flush=True)

    # summary: layout accuracy, plus change detection against the initial run
    base_path = OUT / f"{args.conditions[0]}__direct__initial.jsonl"
    base = {r["item_id"]: r for r in load(base_path)} if base_path.exists() else {}
    print(f"\n{'cell':28s}{'n':>4s}{'layout':>8s}{'detected':>10s}")
    summary = {}
    for path in sorted(OUT.glob(f"*__{args.regime}.jsonl")):
        rows = [r for r in load(path) if not r.get("error")]
        if not rows:
            continue
        layout = sum(r["layout_correct"] for r in rows) / len(rows)
        detected = None
        if base and args.regime != "initial":
            pairs = [(r, base.get(r["item_id"])) for r in rows]
            pairs = [(a, b) for a, b in pairs if b]
            if pairs:
                hit = sum((taxonomy.layout(a["pred"]) != taxonomy.layout(b["pred"])) == a["gold_changed"]
                          for a, b in pairs)
                detected = hit / len(pairs)
        key = path.stem.replace(f"__{args.regime}", "")
        summary[key] = {"n": len(rows), "layout": round(layout, 4),
                        "detected": None if detected is None else round(detected, 4)}
        print(f"{key:28s}{len(rows):>4d}{layout * 100:>8.1f}"
              f"{('—' if detected is None else f'{detected * 100:.1f}'):>10s}")
    (OUT / f"summary__{args.regime}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
