# LoRA 臂的逐题记录

3B 视觉模型（Qwen2.5-VL-3B）在谓词轴上的两组预测，以及过程文件。**只有 `r2_ab` 与 `r3_lora`
进入报告**，其余是试跑记录，保留是为了说明取舍过程。

| 文件 | 是什么 | 用在哪 |
|---|---|---|
| `r2_ab.jsonl` | 3B 零样本，紧凑证据（只给 A/B 两框），448/336 之外的最终配置 | 报告 R2，22.3% |
| `r3_lora.jsonl` | 3B + LoRA（974 对、1 epoch、r=16），同一输入 | 报告 R3，29.6% |
| `train_log.json` | 训练步数、最终 loss、修复生成前缀后的 dev 复评（52.9%） | 报告「小样本微调」 |
| `adapter_config.json` | LoRA 配置（适配器本体 149MB 未随包，`train_vl_lora.py` 可复现） | 复现用 |
| `r2_zeroshot.jsonl` | 早期试跑：全物体列表 + 448px（15.0%，解析率 67%） | 仅记录 |
| `r2_336.jsonl` | 早期试跑：全物体列表 + 336px（15.8%） | 仅记录 |

复现（需要 torch+transformers+peft+bitsandbytes；权重目录用环境变量指过去，脚本里没有硬编码路径）：

```bash
export VL_MODEL_PATH=D:/models/Qwen2.5-VL-3B   # 或留空让它从 HF 下载

python scripts/build_lora_data.py
python scripts/run_vl_lora.py --tag r2_ab
python scripts/train_vl_lora.py --epochs 3        # 8GB 上每 epoch 约 20 分钟
python scripts/run_vl_lora.py --tag r3_lora --adapter lora_out/predicate_lora
python scripts/compare_lora.py
```
