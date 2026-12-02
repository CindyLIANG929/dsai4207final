#!/usr/bin/env python3
"""Does thinking help where there is no oracle?

The positional axis already has an exact rule, so paying 24x latency for the model
to reason about it buys nothing. The predicate axis (52-way) has no rule -- that is
the only place thinking could be worth its cost. This compares think on/off on the
same items and the best representation (img_bbox).

    python scripts/probe_think_specific.py 30
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import relation_axes as R  # noqa: E402
from scene.llm import OllamaClient  # noqa: E402

OUT = ROOT / "results/relations"


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    limit = int(args[0]) if args and args[0].isdigit() else 30
    condition = "img_bbox"
    for a in sys.argv[1:]:
        if a.startswith("--condition="):
            condition = a.split("=", 1)[1]
    items, feats = R.build_items()
    scenes = {s["scene_id"]: s for s in feats["scenes"]}
    vocab = R.vocabulary(feats)
    schema = {"type": "object",
              "properties": {"predicate": {"type": "string", "enum": vocab}},
              "required": ["predicate"]}
    if "--spread" in sys.argv:
        # the first N items are all one layout class with an almost constant label,
        # so any accuracy there measures the prior, not the reading. Take one item
        # per distinct gold predicate instead.
        skip = set(filter(None, os.environ.get("SKIP_IDS", "").split(",")))
        seen, slice_ = set(), []
        for item in items:
            if item["item_id"] in skip:
                continue
            if item["gold_specific"] in seen:
                continue
            seen.add(item["gold_specific"])
            slice_.append(item)
            if len(slice_) >= limit:
                break
    else:
        slice_ = items[:limit]
    suffix = "_spread" if "--spread" in sys.argv else ""
    path = OUT / f"probe_think_specific__{condition}{suffix}.jsonl"
    done = {json.loads(l)["item_id"] for l in path.open(encoding="utf-8")} if path.exists() else set()
    todo = [i for i in slice_ if i["item_id"] not in done]
    # thinking traces do not fit in the 2048 window used for the main runs; 4096 is the
    # largest that still keeps all layers on an 8 GB card. The 60 s default is too short
    # for a long trace, so this probe gets its own budget.
    client = OllamaClient(model=R.DEFAULT_MODEL, think=True, num_ctx=8192, timeout=900)
    print(f"[think/specific] {len(todo)} to do · vocab {len(vocab)}")

    with path.open("a", encoding="utf-8") as fh:
        for n, item in enumerate(todo, 1):
            scene = scenes[item["scene_id"]]
            evidence, images = R.evidence_for(scene, condition, item)
            started = time.time()
            try:
                answer, meta = client.generate(
                    R.SYSTEM_SPECIFIC,
                    R.prompt_specific(item, evidence, vocab)
                    + "\n\nThink briefly (at most four short sentences), then answer.",
                    schema, images=images)
                pred = answer.get("predicate")
                row = {"item_id": item["item_id"], "pred": answer.get("predicate"),
                       "gold": item["gold_specific"], "seconds": round(time.time() - started, 1),
                       "tokens": meta.get("completion_tokens"),
                       "raw_tail": str(answer.get("text") or "")[-120:], "error": None}
            except Exception as exc:  # noqa: BLE001
                row = {"item_id": item["item_id"], "pred": None, "gold": item["gold_specific"],
                       "seconds": round(time.time() - started, 1), "tokens": None,
                       "error": str(exc)[:160]}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            if n % 5 == 0:
                print(f"   {n}/{len(todo)}  {row['seconds']}s")

    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    rows = [r for r in rows if not r.get("error") and r.get("pred")]
    if not rows:
        print("no rows")
        return 1
    acc = sum(r["pred"] == r["gold"] for r in rows) / len(rows)
    tok = [r["tokens"] for r in rows if r.get("tokens")]
    print(f"\nthink=True  n={len(rows)}  精确 {acc * 100:.1f}%  "
          f"{sum(r['seconds'] for r in rows) / len(rows):.1f}s/题"
          + (f"  {sum(tok) // len(tok)} tokens/题" if tok else ""))

    # the same items, thinking off
    base = {json.loads(l)["item_id"]: json.loads(l)
            for l in (OUT / f"specific__{condition}.jsonl").open(encoding="utf-8")
            if not json.loads(l).get("error")}
    shared = [r["item_id"] for r in rows if r["item_id"] in base]
    if shared:
        off = sum(base[i]["pred"]["predicate"] == base[i]["gold_specific"] for i in shared) / len(shared)
        print(f"think=False n={len(shared)}  精确 {off * 100:.1f}%  (同一批题)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
