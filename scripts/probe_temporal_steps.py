#!/usr/bin/env python3
"""Capacity probe: does replay quality degrade with the number of edits?

The 4-way relation accuracy is too coarse for this: at seq 1 only 23 items change,
so "same items, more edits" would be a 21-item panel. Instead we measure the thing
that actually degrades — the coordinates the model reports after applying k edits.

Same 102 items (changed at seq 4), three prefixes of the same log (k = 1, 2, 4).
If the boxes stay accurate at k=1 and fall apart at k=4, the limit is working
memory. If they are already wrong at k=1, it is not about tracking a sequence.

    python scripts/probe_temporal_steps.py --limit 6      # smoke
    python scripts/probe_temporal_steps.py                # 306 calls, ~12 min

Writes results/stages_v3/steps__bbox.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import data, edit, represent, stage1, stage2  # noqa: E402
from scene.llm import OllamaClient  # noqa: E402

OUT = ROOT / "results/stages_v3"
ITEMS = ROOT / "results/items/stage2_items_wide.jsonl"
SCHEMA = {
    "type": "object",
    "properties": {
        "A": {"type": "object", "properties": {k: {"type": "number"} for k in ("x1", "y1", "x2", "y2")}, "required": ["x1", "y1", "x2", "y2"]},
        "B": {"type": "object", "properties": {k: {"type": "number"} for k in ("x1", "y1", "x2", "y2")}, "required": ["x1", "y1", "x2", "y2"]},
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
    args = ap.parse_args()
    client = OllamaClient(model="qwen3.5:9b", num_ctx=4096)
    items = [i for i in stage2.load(ITEMS) if i["changed"]]
    if args.limit:
        items = items[: args.limit]
    raw = {s["scene_id"]: s for s in data.load_scenes(stage1.DATASET / "scenes.jsonl")[:400]}

    path = OUT / "steps__bbox.jsonl"
    done = {(json.loads(l)["item_id"], json.loads(l)["k"]) for l in path.open(encoding="utf-8") if l.strip()} if path.exists() else set()
    print(f"[steps] {len(items)} items × 3 prefixes; {len(done)} rows already done")

    t0 = time.time()
    with path.open("a", encoding="utf-8") as fh:
        for n, item in enumerate(items, 1):
            scene = raw[item["scene_id"]]
            st0 = edit.initial_state(scene)
            a, b = item["subject"], item["object"]
            for k in (1, 2, 4):
                if (item["item_id"], k) in done:
                    continue
                ev = [e for e in item["events"] if e["seq"] <= k]
                fin = edit.state_at(st0, ev, k)
                body = represent.render(stage2._as_scene(st0), "bbox")
                log = edit.log_text(ev, k)
                ask = (f"{body}\n\nEDITS (applied in order, through seq {k})\n{log}\n\n"
                       f"Apply every edit in order. Report the final bounding box of A = {a} and B = {b} "
                       "in pixels (x1, y1, x2, y2; origin top-left).\n"
                       'Reply as {"A": {"x1": .., "y1": .., "x2": .., "y2": ..}, '
                       '"B": {"x1": .., "y1": .., "x2": .., "y2": ..}}')
                row = {"item_id": item["item_id"], "k": k}
                try:
                    ans, _ = client.generate("You follow edit logs exactly.", ask, SCHEMA)
                    pa = [float(ans["A"][c]) for c in ("x1", "y1", "x2", "y2")]
                    pb = [float(ans["B"][c]) for c in ("x1", "y1", "x2", "y2")]
                    ga = fin["objects"][a]["bbox"]
                    gb = fin["objects"][b]["bbox"]
                    row.update(iou_a=round(iou(pa, ga), 3), iou_b=round(iou(pb, gb), 3),
                               err_a=round(abs((pa[0] + pa[2] - ga[0] - ga[2]) / 2), 1),
                               err_b=round(abs((pb[0] + pb[2] - gb[0] - gb[2]) / 2), 1),
                               error=None)
                except Exception as exc:  # noqa: BLE001
                    row["error"] = str(exc)[:160]
                fh.write(json.dumps(row) + "\n")
                fh.flush()
            if n % 10 == 0:
                print(f"   {n}/{len(items)}  {time.time() - t0:.0f}s", flush=True)

    rows = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    print(f"\n{'k':>2s} {'n':>4s} {'IoU_A med':>10s} {'exact':>7s} {'err_A med':>10s}")
    for k in (1, 2, 4):
        g = [r for r in rows if r["k"] == k and not r.get("error")]
        if not g:
            continue
        print(f"{k:>2d} {len(g):>4d} {st.median([r['iou_a'] for r in g]):>10.2f} "
              f"{sum(1 for r in g if r['iou_a'] > 0.999) / len(g) * 100:>6.0f}% "
              f"{st.median([r['err_a'] for r in g]):>9.0f}px")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
