#!/usr/bin/env python3
"""LoRA fine-tuning for the predicate axis on Qwen2.5-VL-3B (condition R3).

4-bit base + LoRA on the language layers, vision tower frozen: on an 8 GB laptop
GPU this is the only configuration that fits, and it is also the one that isolates
"adapt the decision, keep the perception".

Data: data/lora/train.jsonl (925 pairs, scenes disjoint from the 260 test items)
      data/lora/dev.jsonl  (100 pairs, for early stopping)

    python scripts/train_vl_lora.py --epochs 3
    python scripts/train_vl_lora.py --smoke 20     # 5 minutes, checks the pipeline

Writes lora_out/predicate_lora/ and lora_out/train_log.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from vl_common import load_model, load_processor, messages, open_image  # noqa: E402

DATA = ROOT / "data/lora"
OUT = ROOT / "lora_out"  # 可被 --data-dir / --out 覆盖


def encode(processor, prompt: str, image, target: str | None):
    """Tokenise prompt(+target) and mask the prompt tokens out of the loss."""
    text_full = processor.apply_chat_template(messages(prompt, target), tokenize=False)
    full = processor(text=[text_full], images=[image], return_tensors="pt")
    labels = full["input_ids"].clone()
    if target is None:
        labels[:] = -100
        return full, labels
    text_prompt = processor.apply_chat_template(messages(prompt, None), tokenize=False,
                                                add_generation_prompt=True)
    prompt_len = processor(text=[text_prompt], images=[image], return_tensors="pt")["input_ids"].shape[1]
    labels[:, :prompt_len] = -100
    return full, labels


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--data-dir", default="data/lora")
    ap.add_argument("--out", default="lora_out")
    ap.add_argument("--max-tokens", type=int, default=700,
                    help="8GB 卡上 >700 token 的样本会溢出到共享内存（慢 10 倍且 OOM）")
    args = ap.parse_args()
    global DATA, OUT
    DATA = ROOT / args.data_dir
    OUT = ROOT / args.out

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    processor = load_processor()
    model = load_model()
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    for p in model.parameters():
        p.requires_grad = False
    cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    model.enable_input_require_grads()

    train = [json.loads(l) for l in (DATA / "train.jsonl").open(encoding="utf-8")]
    dev = [json.loads(l) for l in (DATA / "dev.jsonl").open(encoding="utf-8")]
    def tok_len(r) -> int:
        inputs, _ = encode(processor, r["prompt"], open_image(r["image"]), r["target"])
        return inputs["input_ids"].shape[1]

    before = len(train)
    train = [r for r in train if tok_len(r) <= args.max_tokens]
    dev = [r for r in dev if tok_len(r) <= args.max_tokens]
    print(f"kept {len(train)}/{before} train pairs under {args.max_tokens} tokens; dev {len(dev)}")
    if args.smoke:
        train = train[: args.smoke]
        dev = dev[: max(8, args.smoke // 2)]

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    steps_per_epoch = max(1, len(train) // args.accum)
    total = int(steps_per_epoch * args.epochs)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=max(1, total), pct_start=0.1)

    from scene import relation_axes as R
    from vl_common import parse_predicate

    _, feats = R.build_items()
    vocab = R.vocabulary(feats)

    def evaluate(rows) -> float:
        model.eval()
        hit = 0
        with torch.no_grad():
            for r in rows:
                inputs, _ = encode(processor, r["prompt"], open_image(r["image"]), None)
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
                out = model.generate(**inputs, max_new_tokens=16, do_sample=False)
                text = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                              skip_special_tokens=True)[0]
                hit += int(parse_predicate(text, vocab) == r["gold"])
        model.train()
        return hit / max(1, len(rows))

    OUT.mkdir(exist_ok=True)
    best, log = -1.0, []
    t0 = time.time()
    model.train()
    step = 0
    opt.zero_grad()
    n_epochs = max(1, round(args.epochs))
    for epoch in range(n_epochs):
        for i, r in enumerate(train):
            inputs, labels = encode(processor, r["prompt"], open_image(r["image"]), r["target"])
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
            out = model(**inputs, labels=labels.to("cuda"))
            (out.loss / args.accum).backward()
            if (i + 1) % args.accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); sched.step(); opt.zero_grad()
                step += 1
                if step % 10 == 0:
                    torch.cuda.empty_cache()
                if step % 5 == 0:
                    print(f"  step {step}/{total}  loss {out.loss.item():.3f}  "
                          f"{time.time() - t0:.0f}s", flush=True)
        if args.smoke:
            break
        acc = evaluate(dev)
        log.append({"epoch": epoch + 1, "dev_acc": acc, "step": step})
        print(f"epoch {epoch + 1}: dev {acc * 100:.1f}%  ({time.time() - t0:.0f}s)")
        if acc > best:
            best = acc
            model.save_pretrained(OUT / "predicate_lora")
            processor.save_pretrained(OUT / "predicate_lora")
            print("  saved")

    if args.smoke or not log:
        model.save_pretrained(OUT / "predicate_lora_smoke")
        processor.save_pretrained(OUT / "predicate_lora_smoke")
    (OUT / "train_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s; best dev {best * 100:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
