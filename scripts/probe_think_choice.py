#!/usr/bin/env python3
"""Thinking mode on predicate selection, as an 8-way choice.

The 52-way version does not fit an 8 GB card: the trace alone runs 3000+ tokens, so
either the context truncates (empty answer) or it spills to CPU (minutes per item).
Narrowing the options to eight keeps the trace short enough to fit while still
measuring discrimination -- and a constant answer now scores 12.5%, not 50%.

    python scripts/probe_think_choice.py 10
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import relation_axes as R  # noqa: E402
from scene.llm import OllamaClient  # noqa: E402

OUT = ROOT / "results/relations"
LETTERS = "ABCDEFGH"
SYSTEM = (
    "You pick one spatial predicate from a short list. Think briefly, then answer with "
    "the single letter of your choice."
)


def main() -> int:
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    think = "--think" in sys.argv
    tag = "think" if think else "nothink"
    path = OUT / f"probe_choice_{tag}.jsonl"

    items, feats = R.build_items()
    scenes = {s["scene_id"]: s for s in feats["scenes"]}
    vocab = R.vocabulary(feats)

    # one item per gold predicate, same slice as the earlier probe
    seen, slice_ = set(), []
    for item in items:
        if item["gold_specific"] in seen:
            continue
        seen.add(item["gold_specific"])
        slice_.append(item)
        if len(slice_) >= limit:
            break

    done = {json.loads(l)["item_id"] for l in path.open(encoding="utf-8")
            if not json.loads(l).get("error")} if path.exists() else set()
    todo = [i for i in slice_ if i["item_id"] not in done]
    client = OllamaClient(model=R.DEFAULT_MODEL, think=think, num_ctx=4096, timeout=600)
    print(f"[{tag}] {len(todo)} to do")

    with path.open("a", encoding="utf-8") as fh:
        for item in todo:
            scene = scenes[item["scene_id"]]
            gold = item["gold_specific"]
            rng = random.Random(hash(item["item_id"]) & 0xFFFF)
            distractors = [v for v in vocab if v != gold]
            rng.shuffle(distractors)
            options = distractors[:7] + [gold]
            rng.shuffle(options)
            listing = "\n".join(f"{LETTERS[i]}. {opt}" for i, opt in enumerate(options))
            evidence, images = R.evidence_for(scene, "bbox", item)
            prompt = (
                f"A = {item['subject']} ({item['subject_label']})\n"
                f"B = {item['object']} ({item['object_label']})\n\n"
                f"EVIDENCE\n{evidence}\n\n"
                f"Which spatial predicate holds for this pair?\n{listing}\n\n"
                "Answer with one letter."
            )
            started = time.time()
            try:
                answer, meta = client.generate(SYSTEM, prompt, None, images=images)
                text = str(answer.get("text") or "")
                match = re.search(r"\b([A-H])\b", text.strip().splitlines()[-1] if text.strip() else "", re.I) \
                        or re.search(r"\b([A-H])\b", text, re.I)
                pick = options[LETTERS.index(match.group(1).upper())] if match else None
                row = {"item_id": item["item_id"], "gold": gold, "pick": pick, "options": options,
                       "seconds": round(time.time() - started, 1),
                       "tokens": meta.get("completion_tokens"),
                       "tail": text.strip()[-80:], "error": None}
            except Exception as exc:  # noqa: BLE001
                row = {"item_id": item["item_id"], "gold": gold, "pick": None, "options": options,
                       "seconds": round(time.time() - started, 1), "tokens": None,
                       "tail": "", "error": str(exc)[:150]}
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"   {row['item_id'][:22]} {row['pick']} vs {gold} · {row['seconds']}s")

    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    rows = [r for r in rows if not r.get("error") and r.get("pick")]
    if rows:
        acc = sum(r["pick"] == r["gold"] for r in rows) / len(rows)
        tok = [r["tokens"] for r in rows if r.get("tokens")]
        print(f"\n{tag}: n={len(rows)}  8-way acc {acc * 100:.1f}%  "
              f"{sum(r['seconds'] for r in rows) / len(rows):.0f}s/题"
              + (f"  {sum(tok) // len(tok)} tok/题" if tok else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
