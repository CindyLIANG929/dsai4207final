# 归档：被 v2 取代的报告

这里的文件**不是当前结论**。保留它们只是为了说明结论是怎么一步步改过来的，
以及旧版错在哪里。当前报告在 [`results/FINAL_REPORT_V2.md`](../../results/FINAL_REPORT_V2.md)。

| 文件 | 阶段 | 为什么被取代 |
|---|---|---|
| `FINAL_REPORT_v1.md` / `.html` | 140 道关系题 + 48 道时序题 | 谓词轴写成「52 分类、机会 1.9%」，而测试集只覆盖 14 类、多数类占 25%；同一 pair 存在两个金标准；mask 放大有 bug；时序题 48 行只有 47 个唯一 id |
| `relations_axes_report_v1.md` / `.html` | 56 对样本 | 同上，且样本只有 56 对，置信区间宽到无法区分 `bbox` 与 `img_bbox` |
| `relations_report_v1.md` / `.html` | 352 题的表示对比（stage 1 家族题） | 与关系轴不是同一批题，数字不能和 v2 混排 |
| `stages_report_v1.md` / `.html` | 时序 stage 2 首版 | 题集有重复 id，mask 缩放未修 |

重跑旧报告不会覆盖当前结果：`scripts/make_relations_report.py` 现在写到本目录，
`scripts/make_final_report.py` 与 `scripts/make_stages_report.py` 只读
`results/relations`、`results/stages` 这两个 v1 目录。
