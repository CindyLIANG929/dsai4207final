# 结果目录

最终报告只读三处：`relations_v2`（位置轴）、`relations_v2p`（谓词轴）、`stages_v2`（时序轴）。
其余目录是早期阶段或探针，保留为了可追溯，**不要和 v2 的数字混排**。

| 目录 | 内容 | 谁在用 |
|---|---|---|
| `FINAL_REPORT_V2.md` / `.html` | 最终报告（由 `scripts/make_report_v2.py` 生成） | 交付物 |
| `relations_v2/` | 位置轴 300 对 × 4 条件（`simple__*.jsonl`）、`summary.json` | 报告轴一 |
| `relations_v2p/` | 谓词轴 260 对 × 2 条件（`specific__*.jsonl`）、`specific_topk.jsonl`（R@K）、`relaxed_score.json` | 报告轴二 |
| `stages_v3/` | 时序 204 题 × 8 单元、`s2_summary.json`（**当前主表**） | 报告轴三 |
| `stages_v2/` | 旧的 48 题平衡样本（保留作对照，不进主表） | 历史 |
| `items/` | 题集：`stage1_items.jsonl`、`stage2_items.jsonl`、`items.jsonl` 等 | 各阶段入口 |
| `linear_probe/` | 冻结 CLIP 特征 + 几何 + 类别的线性读出（`report.json`、缓存 `embeddings.npz`） | 报告「线性探针」一节 |
| `lora/` | 3B LoRA 臂：R2/R3 逐题预测、训练日志、适配器配置（本体 149MB 未随包） | 报告「小样本微调」一节 |
| `figures/` | `v2_*.png` 三张图 | 报告 |
| `relations/` | v1 关系轴（56 对）+ 小样本探针：`probe_choice_*`、`probe_arith_*`、`modelprobe_*`、`pos4__*` | 探针与历史 |
| `predictions/` | v1 主实验（352 题 × `bbox`/`mask`/`summary`/`pixels`） | 历史 |
| `metrics/`、`analysis/` | v1 汇总与二阶分析 | 历史 |
| `stages/`、`stage1/`、`stage2/`、`stage3/` | v1 三阶段 | 历史 |
| `side/`、`taxonomy/`、`annotation/` | 左右辅助、谓词分层、人工对照样本 | 历史 |

## 文件格式

每个 `.jsonl` 一行一题，字段最少包含：

```json
{"item_id": "psg_1159699__shelf_1__person_2", "scene_id": "psg_1159699",
 "subject": "shelf_1", "object": "person_2",
 "gold_specific": "over", "pred": {"predicate": "on"}, "error": null}
```

`item_id` 是断点续跑的键，必须唯一。谓词轴曾用 `{scene}__p{index}`（谓词组内编号），
同一场景的两对物体因此撞 id，260 题只落了 258 条——现在改成 `{scene}__{subject}__{object}`，
`tests/test_pipeline.py::test_predicate_items_have_unique_ids` 会盯着这件事。

`error` 非空表示这一次没有答案：读结果时一律 `if row["error"] or not row["pred"]: continue`，
并确认剩下的条数等于题集条数（`scripts/audit_numbers.py` 会检查）。
