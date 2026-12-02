# 文档索引

当前结论只有一份：[`results/FINAL_REPORT_V2.md`](../results/FINAL_REPORT_V2.md)（HTML 同名）。
本目录其余文件按写作阶段分类，**旧阶段的数字不要和新报告混排**。

## 描述当前实验

| 文件 | 内容 | 时效 |
|---|---|---|
| [`DATASET.md`](DATASET.md) | 两套子集（400 / 40 场景）、目录结构、字段、许可 | 当前 |
| [`DATASET_zh.md`](DATASET_zh.md) | 上面那份的详细版：命名陷阱、规模、关键事实、复现命令 | 当前 |

## 设计过程（数字属于当时的小样本）

| 文件 | 内容 | 样本 |
|---|---|---|
| [`DECISIONS.md`](DECISIONS.md) | 每个被否决的设计各附一个能推翻它的数字：五布尔 vs 三值、澄清规则、`mask` 扫描线密度…… | 80 对 |
| [`PROTOCOL_zh.md`](PROTOCOL_zh.md) | stage 1 家族题的实验协议：四种表示、金标准定义、容差 | 352 题 |
| [`READING_RESULTS_zh.md`](READING_RESULTS_zh.md) | 怎么读 stage 1 的结果表（每族 n、两个 gap 的含义） | 352 题 |
| [`WHY_ACCURACY_DROPPED_zh.md`](WHY_ACCURACY_DROPPED_zh.md) | 扩样本后准确率反而下降的原因排查 | 40 → 80 对 |
| [`MERGE_zh.md`](MERGE_zh.md) | 为什么把 Canvas2Scene 的事件层并进来：状态饱和、事件写死、像素真值缺失 | 无数字 |

## 归档

[`archive/`](archive/README.md) 是被 v2 取代的四份报告，附「为什么被取代」。
其中 `FINAL_REPORT_v1` 的「52 分类、机会 1.9%」是 v2 主要修正的错误。

## 一句话版本

- 位置轴：300 对，`bbox` 14.9% → `bbox_diff` 69.2% → `given` 83.7%（全定义 208 对）
- 谓词轴：260 对，20 个谓词、常数基线 5.8%，`bbox` 31.9% → `img_bbox` 43.8%
- 时序轴：204 题（102 变化 + 102 未变），`bbox` 初始 46.6% → 加日志 44.6% → 给状态 56.4%；`summary` 给状态 58.8%；变化题宏 25.1 → 26.5 → 53.3
