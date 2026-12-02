#!/usr/bin/env python3
"""Why does the model answer without comparing?

Two hypotheses, both cheap to test on the same items:

    think   it is not allowed to work through the problem (the client runs with
            thinking disabled), so the answer is one forward pass
    cot     it never lays the numbers out, so "compare" has nothing to act on;
            asking for the centres first shows whether it even binds the right boxes

    python scripts/probe_compare.py 12      # 3 per layout class (default)
    python scripts/probe_compare.py 12 --cot-only

On this machine (8 GB) a thinking item can take minutes, so the default run is an
overnight job; `--cot-only` is the cheap half and runs in seconds.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import relation_axes as R  # noqa: E402
from scene.llm import OllamaClient  # noqa: E402

OUT = ROOT / "results/relations"
PLAIN = {
    "type": "object",
    "properties": {f: {"type": "boolean"} for f in R.SIMPLE},
    "required": list(R.SIMPLE),
}
COT = {
    "type": "object",
    "properties": {
        "centre_x_A": {"type": "number"}, "centre_x_B": {"type": "number"},
        **{f: {"type": "boolean"} for f in R.SIMPLE},
    },
    "required": ["centre_x_A", "centre_x_B", *R.SIMPLE],
}
COT_SYSTEM = (
    "Report the two centre x values you read from the evidence, then answer the five "
    "questions. Take the numbers from the boxes of A and B only. Return JSON only."
)
SYSTEM = R.SYSTEM_SIMPLE


def stratified(items: list[dict], limit: int) -> list[dict]:
    """Take `limit` items spread over the four layout classes, not the first N.

    `items[:limit]` was a silent selection bias: build_items emits one class at a
    time, so the 12-item thinking probe was 12 x `above` and its 12/12 said
    nothing about the other three classes. Round-robin keeps the same budget and
    covers every class the item set contains.
    """
    from collections import defaultdict

    pools: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        pools[item["layout_class"]].append(item)
    for rows in pools.values():
        rows.sort(key=lambda i: i["item_id"])
    out: list[dict] = []
    while len(out) < limit and any(pools.values()):
        for cls in sorted(pools):
            if pools[cls] and len(out) < limit:
                out.append(pools[cls].pop(0))
    return out


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    limit = int(args[0]) if args else 12
    items, feats = R.build_items()
    scenes = {s["scene_id"]: s for s in feats["scenes"]}
    todo = stratified(items, limit)
    print("layout classes: " + str(sorted({i["layout_class"] for i in todo})))

    modes = ("cot",) if "--cot-only" in sys.argv else ("think", "cot")
    for mode in modes:
        path = OUT / f"probe_compare_{mode}.jsonl"
        done = {json.loads(l)["item_id"] for l in path.open(encoding="utf-8")
                if not json.loads(l).get("error")} if path.exists() else set()
        rows = [i for i in todo if i["item_id"] not in done]
        client = OllamaClient(model=R.DEFAULT_MODEL, think=(mode == "think"),
                              num_ctx=4096, timeout=300 if mode == "think" else 60)
        print(f"[{mode}] {len(rows)} to do")
        with path.open("a", encoding="utf-8") as fh:
            for n, item in enumerate(rows, 1):
                scene = scenes[item["scene_id"]]
                evidence, images = R.evidence_for(scene, "bbox", item)
                prompt = R.prompt_simple(item, evidence)
                try:
                    answer, _ = client.generate(
                        COT_SYSTEM if mode == "cot" else SYSTEM, prompt,
                        COT if mode == "cot" else PLAIN, images=images)
                    a = scene["objects"][item["subject"]]["bbox"]
                    gold_cx = round((a[0] + a[2]) / 2, 1)
                    row = {"item_id": item["item_id"], "mode": mode,
                           "pred": answer, "gold_simple": item["gold_simple"],
                           "gold_cx_A": gold_cx, "error": None}
                except Exception as exc:  # noqa: BLE001
                    row = {"item_id": item["item_id"], "mode": mode, "pred": None,
                           "gold_simple": item["gold_simple"], "error": str(exc)[:160]}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                if n % 10 == 0:
                    print(f"   {n}/{len(rows)}")

    print()
    modes = ("cot",) if "--cot-only" in sys.argv else ("think", "cot")
    for mode in modes:
        path = OUT / f"probe_compare_{mode}.jsonl"
        rows = [json.loads(l) for l in path.open(encoding="utf-8")]
        rows = [r for r in rows if not r.get("error") and r.get("pred")]
        if not rows:
            continue
        joint = sum(1 for r in rows
                    if all(bool(r["pred"].get(f)) == r["gold_simple"][f] for f in R.SIMPLE)) / len(rows)
        xf = sum(1 for r in rows if bool(r["pred"].get("left")) == r["gold_simple"]["left"]) / len(rows)
        line = f"{mode:6s} n={len(rows):3d}  五字段联合 {joint * 100:5.1f}%  x 字段 {xf * 100:5.1f}%"
        if mode == "cot":
            bound = [r for r in rows if "centre_x_A" in r["pred"]]
            if bound:
                ok = sum(1 for r in bound if abs(float(r["pred"]["centre_x_A"]) - r["gold_cx_A"]) <= 1.0)
                line += f"  | 报出的 A 中心正确 {ok / len(bound) * 100:5.1f}%"
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
