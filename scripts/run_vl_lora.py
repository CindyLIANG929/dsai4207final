#!/usr/bin/env python3
"""Evaluate Qwen2.5-VL-3B on the 260 test pairs, with or without the LoRA adapter.

R2 = no adapter, R3 = lora_out/predicate_lora. Same items, same evidence, same
prompt template as the 9B runs, so the three rows are paired.

    python scripts/run_vl_lora.py --tag r2_zeroshot
    python scripts/run_vl_lora.py --tag r3_lora --adapter lora_out/predicate_lora

Writes results/lora/<tag>.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from scene import relation_axes as R  # noqa: E402
from vl_common import load_model, load_processor, parse_predicate, evidence_ab  # noqa: E402

OUT = ROOT / "results/lora"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--adapter")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    items, feats = R.build_predicate_items()
    scenes = {s["scene_id"]: s for s in feats["scenes"]}
    vocab = R.vocabulary(feats)

    processor = load_processor()
    model = load_model(adapter=args.adapter)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{args.tag}.jsonl"

    done = {json.loads(l)["item_id"] for l in path.open(encoding="utf-8")
            if not json.loads(l).get("error")} if path.exists() else set()
    todo = [i for i in items if i["item_id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[{args.tag}] {len(todo)} to do")

    t0 = time.time()
    with path.open("a", encoding="utf-8") as fh, torch.no_grad():
        for n, item in enumerate(todo, 1):
            scene = scenes[item["scene_id"]]
            evidence = evidence_ab(scene, item)
            prompt = R.prompt_specific(item, evidence, vocab)
            from vl_common import messages, open_image
            text = processor.apply_chat_template(messages(prompt, None), tokenize=False,
                                                 add_generation_prompt=True)
            inputs = processor(text=[text], images=[open_image(scene["image_path"])],
                               return_tensors="pt").to("cuda")
            out = model.generate(**inputs, max_new_tokens=24, do_sample=False)
            gen = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                         skip_special_tokens=True)[0]
            pred = parse_predicate(gen, vocab)
            fh.write(json.dumps({"item_id": item["item_id"], "gold": item["gold_specific"],
                                 "pred": pred, "raw": gen[:120],
                                 "error": None if pred else "no valid label"},
                                ensure_ascii=False) + "\n")
            fh.flush()
            if n % 20 == 0:
                print(f"   {n}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)

    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    ok = [r for r in rows if r["pred"]]
    hit = sum(1 for r in ok if r["pred"] == r["gold"])
    print(f"\n{args.tag}: n={len(rows)} parsed={len(ok)} "
          f"acc={hit / max(1, len(rows)) * 100:.1f}% (on parsed {hit / max(1, len(ok)) * 100:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
