#!/usr/bin/env python3
"""The 52-way answer for the ten items the 8-way probe uses.

Without this, "52 options vs 8 options" compares two different item sets: the
52-way number came from all 260 predicate items and the 8-way number from ten.
Same ten questions, same evidence, only the candidate list differs.

    python scripts/probe_choice_52.py            # 10 items, bbox and img_bbox
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import relation_axes as R  # noqa: E402
from scene.llm import OllamaClient  # noqa: E402

OUT = ROOT / "results/relations"


def slice10(items: list[dict], limit: int = 10) -> list[dict]:
    """The same one-item-per-predicate slice probe_think_choice uses."""
    seen, out = set(), []
    for item in items:
        if item["gold_specific"] in seen:
            continue
        seen.add(item["gold_specific"])
        out.append(item)
        if len(out) >= limit:
            break
    return out


def main() -> int:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else 10
    items, feats = R.build_items()
    scenes = {s["scene_id"]: s for s in feats["scenes"]}
    vocab = R.vocabulary(feats)
    todo = slice10(items, limit)
    schema = {"type": "object",
              "properties": {"predicate": {"type": "string", "enum": vocab}},
              "required": ["predicate"]}
    client = OllamaClient(model=R.DEFAULT_MODEL,
                          num_ctx=int(os.environ.get("SCENE_NUM_CTX", "4096")))

    for condition in ("bbox", "img_bbox"):
        path = OUT / f"probe_choice_52_{condition}.jsonl"
        done = {json.loads(l)["item_id"] for l in path.open(encoding="utf-8")
                if not json.loads(l).get("error")} if path.exists() else set()
        rows = [i for i in todo if i["item_id"] not in done]
        print(f"[52-way/{condition}] {len(rows)} to do")
        with path.open("a", encoding="utf-8") as fh:
            for item in rows:
                scene = scenes[item["scene_id"]]
                evidence, images = R.evidence_for(scene, condition, item)
                try:
                    answer, _ = client.generate(
                        R.SYSTEM_SPECIFIC, R.prompt_specific(item, evidence, vocab), schema,
                        images=images)
                    row = {"item_id": item["item_id"], "condition": condition,
                           "gold": item["gold_specific"],
                           "pred": answer.get("predicate"), "error": None}
                except Exception as exc:  # noqa: BLE001
                    row = {"item_id": item["item_id"], "condition": condition,
                           "gold": item["gold_specific"], "pred": None, "error": str(exc)[:160]}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()

        rows = [json.loads(l) for l in path.open(encoding="utf-8")]
        rows = [r for r in rows if not r.get("error") and r.get("pred")]
        if rows:
            hit = sum(1 for r in rows if r["pred"] == r["gold"])
            print(f"  52-way {condition}: {hit}/{len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
