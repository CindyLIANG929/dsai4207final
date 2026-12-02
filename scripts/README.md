# 脚本索引

三层：**主链路**（v2 报告的全部数字都由这一层产生）、**探针与口径**（主链路之外的
补充检验）、**历史脚本**（早期 stage 1/2 探索，保留只为复现当时的表和图）。

所有入口都在仓库根目录运行，`src/` 通过 `PYTHONPATH` 或 `pyproject.toml` 的
`pythonpath` 注入，不需要手动设环境变量。模型调用默认连本机 Ollama 的
`qwen3.5:9b`（`http://127.0.0.1:11434`）。

## 主链路

| 脚本 | 作用 | 产出 |
|---|---|---|
| `expand_psg.py` | 从 HuggingFace 镜像的 parquet 逐字节解出 400 场景 | `data/psg400/` |
| `run_relation_axes.py` | 位置轴（300 对）+ 谓词轴（260 对） | `results/relations_v2*` |
| `run_stages.py` | 时序轴 stage 2（48 题 × 3 regime），stage 3 路由 | `results/stages_v2` |
| `compare_conditions.py` | 配对 bootstrap + 精确 McNemar + Holm | `paired.json` |
| `make_figures_v2.py` | 三段分解、单字段 vs 联合、谓词轴、时序轴 | `results/figures/v2_*.png` |
| `make_report_v2.py` | 重新生成最终报告（.md + .html） | `results/FINAL_REPORT_V2.*` |
| `audit_numbers.py` | 独立重算报告里的每个数字 + 检查题集/结果的不变量 | 终端输出，失败时退出码非零 |

谓词轴要加 `SCENE_SPECIFIC=predicate`（按谓词分层）和 `SCENE_NUM_CTX=4096`
（52 词表 + 原图会超过 2048 窗口，超窗时 Ollama 直接返回 400）。
完整命令见报告末尾的「复现」段。

## 探针与口径

| 脚本 | 问题 | 报告里对应的结论 |
|---|---|---|
| `probe_arith.py` | 它会减法吗 | 纯减法 60/60 全对，失败不在算术 |
| `probe_compare.py` | 开思考 / 先报中心点有没有用 | 12 题四类分层，开思考无收益 |
| `probe_think_choice.py` | 候选缩到 8 个 | 同批 10 题 7/10 |
| `probe_choice_52.py` | 同一批 10 题的 52 选 1（对照） | 5/10，与 8 选 1 才能直接比 |
| `probe_topk.py` | PSG 式 R@K | R@1 37.3 / R@2 52.3 / R@3 62.3 |
| `probe_two_fixes.py` | 候选裁剪 / 判别线索两个干预 | 都没提升：裁剪 36.9（−6.9 点）、线索 44.6（p=0.83） |
| `probe_rag.py` | 检索其他场景的标注先例（RAG） | 44.6（p=0.87）；只在高一致性子集 +2.8 点 |
| `probe_clip_linear.py` | 冻结 CLIP 特征上的线性读出（需 torch + open_clip） | 5 折按场景 41.4%、macro-F1 0.255；LLM 43.8 / 0.307 |
| `probe_rag_visual.py` | 视觉 RAG：检索相似 pair 的 crop + 标签一起附图 | k=3 40.0、k=1 38.8，都低于基线 |
| `score_relaxed.py` | 多标签口径 | strict / any-of / set-F1 / mR |
| `probe_model.py` | 4b 与 9b 的差 | 表示效应是否随模型规模消失 |
| `probe_rule.py` | 规则弱还是标注不可恢复 | 几何规则的天花板 |
| `run_pos4.py` | 四方向单选 | 位置轴的另一种问法 |
| `run_side.py` | 左右辅助实验 | `docs/` 里的方向性证据 |
| `run_selfcheck.py` | A/B 对调是否镜像 | 85/98 两向同答 |
| `run_taxonomy.py` | 谓词分层与粗类 | 位置/语义两轴的划分依据 |

## 历史脚本

`run.py`、`run_all.py`、`run_stage1.py`、`run_stage2.py`、`run_stage3.py`、
`run_tool.py`、`compute_hybrid.py`、`analyze.py`、`rescore_collapsed.py`、
`make_report.py`、`make_final_report.py`、`make_relations_report.py`、
`make_stages_report.py`、`make_stage1_report.py`、`make_figures.py`、
`make_case_figure.py`、`make_all_boxes_figure.py`、`make_contact_sheet.py`、
`export_annotation.py`、`vrd_check.py`。

这些脚本读 `results/predictions`、`results/relations`、`results/stages`（v1 目录），
写出的报告一律落在 `docs/archive/`，不会覆盖 `results/FINAL_REPORT_V2.*`。
它们的问题记录在 [`docs/archive/README.md`](../docs/archive/README.md)。
