#!/usr/bin/env python3
"""Temporal axis, explicit recomputation (the "chain-of-thought" arm).

The zero-shot traj run answers in one step: initial state + log -> relation. It
scores 25.5% on changed items, and 48% of its answers are the pre-edit label. The
open question is whether that is a capacity limit or a prompting limit: nobody
ever asked the model to *apply* the edits before answering.

This probe splits the call in two:

  1. apply the log, report the final boxes of A and B (its own numbers)
  2. answer the relation using those boxes, in the same format as the `final` arm

Step 1 is scored against the true replayed boxes (centre error, IoU), so we can
tell "cannot replay" from "can replay but does not use it".

    python scripts/probe_temporal_cot.py --limit 3     # smoke
    python scripts/probe_temporal_cot.py               # 204 items

Writes results/stages_v3/cot__bbox.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import data, edit, pipeline, stage1, stage2  # noqa: E402
from scene.llm import OllamaClient  # noqa: E402
from scene.stats import wilson  # noqa: E402

OUT = ROOT / "results/stages_v3"
ITEMS = Path(os.environ.get("SCENE_STG_ITEMS", ROOT / "results/items/stage2_items_wide.jsonl"))
AT = 4

STATE_SCHEMA = {
    "type": "object",
    "properties": {
        "A": {"type": "object", "properties": {k: {"type": "number"} for k in ("x1", "y1", "x2", "y2")},
              "required": ["x1", "y1", "x2", "y2"]},
        "B": {"type": "object", "properties": {k: {"type": "number"} for k in ("x1", "y1", "x2", "y2")},
              "required": ["x1", "y1", "x2", "y2"]},
    },
    "required": ["A", "B"],
}


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--model", default="qwen3.5:9b")
    args = ap.parse_args()

    client = OllamaClient(model=args.model, num_ctx=int(os.environ.get("SCENE_NUM_CTX", "4096")))
    items = stage2.load(ITEMS)
    raw = {s["scene_id"]: s for s in data.load_scenes(stage1.DATASET / "scenes.jsonl")[:400]}

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "cot__bbox.jsonl"
    done = {json.loads(l)["item_id"] for l in path.open(encoding="utf-8") if l.strip()} if path.exists() else set()
    todo = [i for i in items if i["item_id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[cot] {len(todo)} to do")

    t0 = time.time()
    with path.open("a", encoding="utf-8") as fh:
        for n, item in enumerate(todo, 1):
            scene = raw[item["scene_id"]]
            state0 = edit.initial_state(scene)
            final = edit.state_at(state0, item["events"], item["at_seq"])
            a, b = item["subject"], item["object"]
            gold_a = final["objects"][a]["bbox"]
            gold_b = final["objects"][b]["bbox"]

            ev, _ = pipeline.evidence(scene, item, "bbox", "traj")
            ask = (
                f"{ev}\n\nApply every edit in order, through seq {item['at_seq']}. "
                f"Report the final bounding box of A = {a} and B = {b} in pixels "
                "(x1, y1, x2, y2; origin top-left).\n"
                'Reply as {"A": {"x1": .., "y1": .., "x2": .., "y2": ..}, '
                '"B": {"x1": .., "y1": .., "x2": .., "y2": ..}}'
            )
            row = {"item_id": item["item_id"], "gold": item["gold"], "before": item["before"]}
            try:
                ans1, _ = client.generate("You follow edit logs exactly.", ask, STATE_SCHEMA)
                pa = [float(ans1["A"][k]) for k in ("x1", "y1", "x2", "y2")]
                pb = [float(ans1["B"][k]) for k in ("x1", "y1", "x2", "y2")]
                row["pred_a"], row["pred_b"] = pa, pb
                row["iou_a"] = round(iou(pa, gold_a), 3)
                row["iou_b"] = round(iou(pb, gold_b), 3)
                row["err_a"] = round(((pa[0] + pa[2]) - (gold_a[0] + gold_a[2])) / 2, 1)
                row["err_b"] = round(((pb[0] + pb[2]) - (gold_b[0] + gold_b[2])) / 2, 1)

                # 第二步：用模型自己算的 A/B 框替换 final 状态里的 A/B，其余物体保持真值
                patched = dict(final)
                patched["objects"] = {}
                for oid, obj in final["objects"].items():
                    obj2 = dict(obj)
                    if oid == a:
                        obj2["bbox"] = pa
                    if oid == b:
                        obj2["bbox"] = pb
                    patched["objects"][oid] = obj2
                from scene import represent
                ev2 = represent.render(stage2._as_scene(patched), "bbox")
                ans2, _ = client.generate("You answer spatial questions.", pipeline.prompt(item, ev2),
                                          {"type": "object", "properties": {"relation": {"type": "string", "enum": pipeline.LAYOUT_CHOICES}}, "required": ["relation"]})
                row["pred_relation"] = ans2.get("relation")
                row["error"] = None
            except Exception as exc:  # noqa: BLE001
                row["error"] = str(exc)[:200]
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            if n % 20 == 0:
                print(f"   {n}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)

    rows = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    ok = [r for r in rows if not r.get("error")]
    ch = [r for r in ok if r["gold"] != r["before"]]
    hit = sum(1 for r in ch if r.get("pred_relation") == r["gold"])
    lo, hi = wilson(hit, len(ch)) if ch else (0, 0)
    parsed = sum(1 for r in ok if "iou_a" in r)
    print(f"\ncot: n={len(rows)} parsed_state={parsed} changed={len(ch)} "
          f"acc={hit / max(1, len(ch)) * 100:.1f}% [{lo * 100:.1f},{hi * 100:.1f}]")
    if parsed:
        import statistics as st
        print("  IoU A median %.2f, B median %.2f" % (
            st.median([r["iou_a"] for r in ok if "iou_a" in r]),
            st.median([r["iou_b"] for r in ok if "iou_b" in r])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
