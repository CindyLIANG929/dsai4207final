#!/usr/bin/env python3
"""Shared plumbing for the Qwen2.5-VL-3B LoRA arm (conditions R2 / R3).

Kept in one place so the zero-shot run (R2) and the fine-tuned run (R3) see
byte-identical prompts, processor settings and decoding.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# 本地离线时把 VL_MODEL_PATH 指到权重目录；默认用 HF 仓库名（首次自动下载）
MODEL = os.environ.get("VL_MODEL_PATH", "Qwen/Qwen2.5-VL-3B-Instruct")
SYSTEM = (
    "You answer one question about the spatial relation of two objects. "
    "Choose exactly one predicate from the vocabulary. Return JSON only."
)
MAX_PIXELS = 336 * 336


def load_processor():
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(MODEL, max_pixels=MAX_PIXELS)


def load_model(adapter: str | None = None, quant: bool = True):
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration

    kwargs = {"torch_dtype": torch.bfloat16, "device_map": {"": 0}}
    if quant:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL, **kwargs)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model


def messages(prompt: str, target: str | None) -> list[dict]:
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]},
    ]
    if target is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": target}]})
    return msgs


def open_image(path: str):
    from PIL import Image
    return Image.open(ROOT / path).convert("RGB")


def parse_predicate(text: str, vocab: list[str]) -> str | None:
    """JSON 优先；若整段恰好是一个合法标签，也接受。

    Ollama 那几条用的是语法约束解码，3B 这里是自由生成，不能要求同样的 JSON 合规率；
    判据统一成「有没有给出一个在词表里的谓词」，给不出才算错。
    """
    text = (text or "").strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and isinstance(obj.get("predicate"), str):
            val = obj["predicate"].strip()
            return val if val in vocab else None
    except json.JSONDecodeError:
        pass
    clean = text.strip().strip('"').strip()
    return clean if clean in vocab else None


def evidence_ab(scene: dict, item: dict) -> str:
    """紧凑证据：画布 + 只给 A、B 两个框。

    8GB 卡上把整场景十几个物体都写进提示词，序列会到 1,300+ token，
    训练时溢出到共享内存（慢 10 倍且 OOM）。这个变体让 3B 这条线能跑完，
    代价是与 9B 的 `img_bbox`（全物体）不是同一输入，报告里要写清楚。
    """
    objs = scene["objects"]
    a = objs[item["subject"]]
    b = objs[item["object"]]
    def box(o):
        x1, y1, x2, y2 = o["bbox"]
        return f"[{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]"
    return (f"CANVAS: {scene['width']} x {scene['height']} (origin top-left, y grows downward)\n"
            f"A = {item['subject']} ({item['subject_label']}), bbox={box(a)}\n"
            f"B = {item['object']} ({item['object_label']}), bbox={box(b)}")
