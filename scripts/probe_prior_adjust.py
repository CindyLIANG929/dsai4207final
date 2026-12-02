#!/usr/bin/env python3
"""Prior (logit) adjustment on the existing LoRA adapter — no retraining.

The adapter is evaluated by generation, which hides the scores. To ask "how much
of the tail collapse is frequency bias", we need P(label | item) for every label,
then subtract a fraction of the training prior before taking the argmax:

    score_i = log P(label_i | prompt) - alpha * log prior_i

alpha = 0 is the unadjusted ranking; alpha = 1 is full logit adjustment
(Menon et al. 2021). Priors come from the 974 training pairs, i.e. the natural
distribution the adapter actually saw.

Scoring reuses the prompt's KV cache and feeds only the label tokens, so each item
costs one multimodal forward plus a handful of single-token steps.

    python scripts/probe_prior_adjust.py --limit 5
    python scripts/probe_prior_adjust.py

Writes results/lora/prior_scores.jsonl (per item: all 52 scores + gold).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from scene import relation_axes as R  # noqa: E402
from vl_common import load_model, load_processor, messages, open_image, evidence_ab  # noqa: E402

OUT = ROOT / "results/lora"


def label_tokens(tok, text: str) -> list[int]:
    return tok(text, add_special_tokens=False)["input_ids"]


@torch.no_grad()
def score_item(model, proc, text: str, image, labels: list[str], tok) -> list[float]:
    prefix = text + '{"predicate": "'
    inputs = proc(text=[prefix], images=[image], return_tensors="pt").to("cuda")
    out = model(**inputs, use_cache=True)
    past = out.past_key_values
    mask = inputs["attention_mask"]
    plen = mask.shape[1]
    first_logits = out.logits[0, -1]
    logprobs = torch.log_softmax(first_logits.float(), dim=-1)

    toks = [label_tokens(tok, lab) for lab in labels]
    scores: list[float] = []
    for ids in toks:
        if not ids:
            scores.append(-1e9)
            continue
        total = float(logprobs[ids[0]])
        cur, m = past, mask
        for j, tid in enumerate(ids[1:], start=1):
            cp = torch.tensor([plen + j - 1], device="cuda")
            m = torch.cat([m, torch.ones((1, 1), dtype=m.dtype, device="cuda")], dim=1)
            step = model(input_ids=torch.tensor([[tid]], device="cuda"),
                         past_key_values=cur, attention_mask=m,
                         cache_position=cp, position_ids=cp.view(1, 1))
            cur = step.past_key_values
            total += float(torch.log_softmax(step.logits[0, -1].float(), dim=-1)[tid])
        scores.append(total)
    return scores


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()

    items, feats = R.build_predicate_items()
    scenes = {s["scene_id"]: s for s in feats["scenes"]}
    vocab = R.vocabulary(feats)

    proc = load_processor()
    model = load_model(adapter=str(ROOT / "lora_out/predicate_lora"))
    tok = proc.tokenizer
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "prior_scores.jsonl"
    done = {json.loads(l)["item_id"] for l in path.open(encoding="utf-8") if l.strip()} if path.exists() else set()
    todo = [i for i in items if i["item_id"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"[prior] {len(todo)} to do, {len(vocab)} labels")

    t0 = time.time()
    with path.open("a", encoding="utf-8") as fh, torch.no_grad():
        for n, item in enumerate(todo, 1):
            scene = scenes[item["scene_id"]]
            evidence = evidence_ab(scene, item)
            prompt = R.prompt_specific(item, evidence, vocab)
            text = proc.apply_chat_template(messages(prompt, None), tokenize=False,
                                            add_generation_prompt=True)
            scores = score_item(model, proc, text, open_image(scene["image_path"]), vocab, tok)
            fh.write(json.dumps({"item_id": item["item_id"], "gold": item["gold_specific"],
                                 "scores": [round(s, 4) for s in scores],
                                 "ntok": [len(label_tokens(tok, w)) for w in vocab]}) + "\n")
            fh.flush()
            if n % 20 == 0:
                print(f"   {n}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)

    rows = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    counts = Counter(json.loads(l)["gold"] for l in (ROOT / "data/lora/train.jsonl").open(encoding="utf-8"))
    total = sum(counts.values())
    import math
    prior = [math.log(max(counts.get(w, 0), 0.5) / total) for w in vocab]

    print(f"\n{'norm':>6s} {'alpha':>5s} {'acc':>7s} {'tail(<=8)':>10s} {'head':>7s}")
    for norm in ("mean", "sum"):
      for alpha in (0.0, 0.5, 1.0):
        hit = tail_hit = tail_n = head_hit = head_n = 0
        for r in rows:
            denom = r["ntok"] if norm == "mean" else [1] * len(r["scores"])
            adj = [s / d - alpha * p for s, d, p in zip(r["scores"], denom, prior)]
            pred = vocab[max(range(len(adj)), key=lambda i: adj[i])]
            ok = pred == r["gold"]
            hit += ok
            if counts.get(r["gold"], 0) <= 8:
                tail_n += 1
                tail_hit += ok
            else:
                head_n += 1
                head_hit += ok
        print(f"{norm:>6s} {alpha:>5.1f} {hit / len(rows) * 100:>6.1f}% "
              f"{tail_hit / max(1, tail_n) * 100:>9.1f}% {head_hit / max(1, head_n) * 100:>6.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
