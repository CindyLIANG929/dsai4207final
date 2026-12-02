#!/usr/bin/env python3
"""Can the model subtract two numbers at all?

This probe exists because the report claims pre-computing `dx` lifts the joint
score from 14.9% to 69.2%, and the obvious objection is "an LLM can subtract, so
the gain must be something else". Two presentations, same arithmetic:

    bare      "250.0 - 389.5 = ?"
    labelled  "centre_x(A) = 250.0, centre_x(B) = 389.5. What is A - B?"

If bare is near perfect and labelled is not, the failure is in binding numbers to
objects, not in arithmetic. If both fail, the claim stands.

    python scripts/probe_arith.py            # 80 pairs, both presentations
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import relation_axes as R  # noqa: E402
from scene.llm import OllamaClient  # noqa: E402

OUT = ROOT / "results/relations/probe_arith.jsonl"
SCHEMA = {
    "type": "object",
    "properties": {"difference": {"type": "number"}},
    "required": ["difference"],
}
SYSTEM_SUB = ("You compute one subtraction. Return the result as a JSON number, "
              "rounded to one decimal place. No explanation.")


def main() -> int:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    items, feats = R.build_items()
    scenes = {s["scene_id"]: s for s in feats["scenes"]}
    client = OllamaClient(model=R.DEFAULT_MODEL)

    todo = []
    for item in items:
        scene = scenes[item["scene_id"]]
        a = scene["objects"][item["subject"]]["bbox"]
        b = scene["objects"][item["object"]]["bbox"]
        ax, ay = round((a[0] + a[2]) / 2, 1), round((a[1] + a[3]) / 2, 1)
        bx, by = round((b[0] + b[2]) / 2, 1), round((b[1] + b[3]) / 2, 1)
        todo.append((item["item_id"], ax, bx, ay, by))
    todo = todo[:limit]

    for style in ("bare", "labelled"):
        path = OUT.with_name(f"probe_arith_{style}.jsonl")
        done = {json.loads(l)["item_id"] for l in path.open(encoding="utf-8")} if path.exists() else set()
        rows = [t for t in todo if t[0] not in done]
        print(f"[{style}] {len(rows)} to do")
        with path.open("a", encoding="utf-8") as fh:
            for n, (item_id, ax, bx, ay, by) in enumerate(rows, 1):
                if style == "bare":
                    prompt = f"{ax} - {bx} = ?"
                else:
                    prompt = (f"Object A has centre_x = {ax}. Object B has centre_x = {bx}. "
                              "What is centre_x(A) - centre_x(B)?")
                try:
                    answer, _ = client.generate(SYSTEM_SUB, prompt, SCHEMA)
                    pred = float(answer["difference"])
                    gold = round(ax - bx, 1)
                    row = {"item_id": item_id, "style": style, "a": ax, "b": bx,
                           "pred": pred, "gold": gold, "error": None}
                except Exception as exc:  # noqa: BLE001
                    row = {"item_id": item_id, "style": style, "a": ax, "b": bx,
                           "pred": None, "gold": round(ax - bx, 1), "error": str(exc)[:160]}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                if n % 20 == 0:
                    print(f"   {n}/{len(rows)}")

    print()
    for style in ("bare", "labelled"):
        path = OUT.with_name(f"probe_arith_{style}.jsonl")
        rows = [json.loads(l) for l in path.open(encoding="utf-8")]
        rows = [r for r in rows if not r.get("error") and r.get("pred") is not None]
        if not rows:
            continue
        exact = sum(1 for r in rows if abs(r["pred"] - r["gold"]) <= 0.11) / len(rows)
        close = sum(1 for r in rows if abs(r["pred"] - r["gold"]) <= 1.5) / len(rows)
        sign = sum(1 for r in rows if (r["pred"] < 0) == (r["gold"] < 0)) / len(rows)
        print(f"{style:10s} n={len(rows):3d}  精确 {exact * 100:5.1f}%  容差1.5px {close * 100:5.1f}%  "
              f"符号正确 {sign * 100:5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
