#!/usr/bin/env python3
"""Head-to-head between two local models on the same items.

The question is not "which model is better" -- it is "what does a smaller model
cost, and does the representation effect survive". So this runs the two conditions
that carry the argument (`bbox`, `bbox_diff`), on the same slice, and reports both
accuracy and seconds per call.

    python scripts/probe_model.py qwen3.5:4b 40
    python scripts/probe_model.py qwen3.5:9b 40     # baseline for the same slice
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import relation_axes as R  # noqa: E402
from scene.llm import OllamaClient  # noqa: E402

OUT = ROOT / "results/relations"
SCHEMA = {
    "type": "object",
    "properties": {f: {"type": "boolean"} for f in R.SIMPLE},
    "required": list(R.SIMPLE),
}


def main() -> int:
    model = sys.argv[1] if len(sys.argv) > 1 else "qwen3.5:4b"
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    tag = model.replace(":", "_").replace(".", "")
    items, feats = R.build_items()
    scenes = {s["scene_id"]: s for s in feats["scenes"]}
    slice_ = items[:limit]
    client = OllamaClient(model=model)

    summary = {}
    for condition in ("bbox", "bbox_diff"):
        path = OUT / f"modelprobe__{tag}__{condition}.jsonl"
        done = {json.loads(l)["item_id"] for l in path.open(encoding="utf-8")} if path.exists() else set()
        todo = [i for i in slice_ if i["item_id"] not in done]
        print(f"[{model} / {condition}] {len(todo)} to do")
        with path.open("a", encoding="utf-8") as fh:
            for item in todo:
                scene = scenes[item["scene_id"]]
                evidence, images = R.evidence_for(scene, condition, item)
                started = time.time()
                try:
                    answer, _ = client.generate(R.SYSTEM_SIMPLE, R.prompt_simple(item, evidence), SCHEMA,
                                                images=images)
                    row = {"item_id": item["item_id"], "condition": condition, "model": model,
                           "pred": answer, "gold_simple": item["gold_simple"],
                           "seconds": round(time.time() - started, 2), "error": None}
                except Exception as exc:  # noqa: BLE001
                    row = {"item_id": item["item_id"], "condition": condition, "model": model,
                           "pred": None, "gold_simple": item["gold_simple"],
                           "seconds": round(time.time() - started, 2), "error": str(exc)[:160]}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()

        rows = [json.loads(l) for l in path.open(encoding="utf-8")]
        rows = [r for r in rows if not r.get("error") and r.get("pred")]
        if not rows:
            continue
        joint = sum(1 for r in rows
                    if all(bool(r["pred"][f]) == r["gold_simple"][f] for f in R.SIMPLE)) / len(rows)
        fields = {f: sum(1 for r in rows if bool(r["pred"][f]) == r["gold_simple"][f]) / len(rows)
                  for f in R.SIMPLE}
        summary[condition] = {
            "n": len(rows), "joint": round(joint, 4),
            "fields": {k: round(v, 4) for k, v in fields.items()},
            "seconds": round(sum(r["seconds"] for r in rows) / len(rows), 2),
        }

    print(f"\n{model} · {limit} items")
    for condition, block in summary.items():
        print(f"  {condition:10s} n={block['n']:3d}  联合 {block['joint'] * 100:5.1f}%  "
              f"x {block['fields']['left'] * 100:5.1f}%  {block['seconds']:5.2f}s/题")
    (OUT / f"modelprobe__{tag}__summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
