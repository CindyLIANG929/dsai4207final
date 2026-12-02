#!/usr/bin/env python3
"""R@K for the predicate axis, the metric PSG papers actually report.

PSG's relation task is scored as triplet recall: a prediction counts if the
(subject, predicate, object) triplet appears in the annotations, and results are
given as R@20 / R@50 / R@100 because the predictor emits a ranked list. A zero-shot
JSON answer gives us one label, so the comparable version is to ask for the top three
and report R@1 / R@2 / R@3 against the annotated set.

    python scripts/probe_topk.py            # img_bbox, 260 items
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

OUT = ROOT / "results/relations_v2p"


def main() -> int:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    condition = "img_bbox"
    items, feats = R.build_predicate_items()
    scenes = {s["scene_id"]: s for s in feats["scenes"]}
    vocab = R.vocabulary(feats)
    path = OUT / "specific_topk.jsonl"
    done = {json.loads(l)["item_id"] for l in path.open(encoding="utf-8")
            if not json.loads(l).get("error")} if path.exists() else set()
    todo = [i for i in items if i["item_id"] not in done]
    if limit:
        todo = todo[:limit]

    schema = {
        "type": "object",
        "properties": {"predicates": {"type": "array", "minItems": 3, "maxItems": 3,
                                      "items": {"type": "string", "enum": vocab}}},
        "required": ["predicates"],
    }
    system = ("Rank the three most likely spatial predicates, most likely first. "
              "Return exactly three, no duplicates.")
    # same window as the predicate axis: the vocabulary + image prompt exceeds 2048
    client = OllamaClient(model=R.DEFAULT_MODEL,
                          num_ctx=int(os.environ.get("SCENE_NUM_CTX", "4096")))
    print(f"[top3/{condition}] {len(todo)} to do")

    with path.open("a", encoding="utf-8") as fh:
        for n, item in enumerate(todo, 1):
            scene = scenes[item["scene_id"]]
            evidence, images = R.evidence_for(scene, condition, item)
            # keep the vocabulary: string-splitting the prompt once dropped the whole
            # candidate list and the R@K numbers collapsed to the model's prior
            base = R.prompt_specific(item, evidence, vocab).replace(
                'Reply as {"predicate": "<one of the above>"}',
                "Rank the three most likely from the list above, most likely first.")
            prompt = base
            started = time.time()
            try:
                answer, meta = client.generate(system, prompt, schema, images=images)
                picks = [p for p in answer.get("predicates", []) if p in vocab]
                row = {"item_id": item["item_id"], "picks": picks, "gold": item["gold_specific"],
                       "seconds": round(time.time() - started, 1), "error": None}
            except Exception as exc:  # noqa: BLE001
                row = {"item_id": item["item_id"], "picks": [], "gold": item["gold_specific"],
                       "seconds": round(time.time() - started, 1), "error": str(exc)[:150]}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            if n % 20 == 0:
                print(f"   {n}/{len(todo)}")

    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    rows = [r for r in rows if not r.get("error") and r.get("picks")]
    if rows:
        for k in (1, 2, 3):
            hit = sum(1 for r in rows if r["gold"] in r["picks"][:k])
            print(f"R@{k}: {hit / len(rows) * 100:.1f}%  (n={len(rows)})")
        hit1 = sum(1 for r in rows if r["picks"][0] == r["gold"])
        print(f"R@1 exact: {hit1 / len(rows) * 100:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
