# 数据卡

## 来源

| 项 | 值 |
|---|---|
| 数据集 | PSG — Panoptic Scene Graph Generation |
| 论文 | Yang et al., ECCV 2022, https://arxiv.org/abs/2207.11247 |
| 官方代码 | https://github.com/Jingkang50/OpenPSG |
| 本地镜像 | HuggingFace `wliafe/PSG` |
| 使用 split | `validation`（**= 官方 test split**） |

### 一个必须写清楚的命名陷阱

镜像把官方 **test** split 命名为 `validation`。README 原文：

> `validation` 对应完整 PSG 发布版中的官方 test split。完整发布版带有 test ground truth……

所以本项目写「PSG test split（镜像中名为 validation）」是准确的；写成「验证集」会让人
误以为用了官方 1,000 张 val。另注意官方竞赛版的 `psg_val_test.json` 里 test 的 GT 是被抹掉的
（1,177 张无 GT），与镜像这一份（2,186 张带 GT）不是同一个发布物。

## 规模

项目里有两套子集，**主实验用 `psg400`**，40 场景那一套是第一阶段留下的，只用于复现旧结果。

| 项 | `data/psg400`（主） | `data/`（40 场景，遗留） |
|---|---|---|
| 全量 test split | 2,186 张 / 24,910 segment / 13,705 关系 | 同左 |
| 本项目选取 | 400 张场景（18.3%，按 parquet 顺序取前 400，**非随机**） | 40 张场景（1.8%） |
| 对象 | 5,152 个 | 442 个 |
| 官方关系 | 2,645 条（空间 2,192 / 动作 453） | 262 条 |
| 图像尺寸 | 不固定，长边多为 640 | 640×480 |

> 「按 parquet 顺序取前 400」不是随机抽样，报告里也不能写成随机子集。这个口径在
> `docs/DATASET.md` 和最终报告的开头都注明了。

## 每个场景包含什么

- `objects[]`：`id`、`label`、`bbox`（`[x1,y1,x2,y2]`）、`segment_id`、`mask_area`、`isthing`
- `official_relations[]`：`subject_id / predicate / object_id`（56 谓词）
- `provenance`：原始 `image_path`、`mask_path`、源数据集 ID
- `data/masks/*.png`：panoptic 分割，RGB 三通道编码 `R + 256G + 65536B`，0 为背景

## 关键事实（在 40 场景子集上实测，影响实验设计）

1. **panoptic mask 逐像素互斥**：5,038 个有序对象对中，像素交叠 0 对。
   因此「mask 之间的 IoU」「mask 包含」在对象间恒为 0，关系必须用边界距离、
   包围（孔洞填充）、范围序来计算。
2. **bbox 就是 mask 的外接矩形**：442/442 对象完全一致（最大偏差 0px）。
   bbox 是 mask 的有损投影，不是独立信息源。400 场景集沿用同一构造
   （`geom.ObjectShape` 同时给出 bbox 与 extent，两者在 PSG 上相等）。
3. **bbox 面积是 mask 面积的 2.00 倍**：每个框平均一半是空背景。
4. **56 个谓词里只有 6 个是位置类**（over / in front of / beside / on / in / attached to），
   其余是动作（holding、driving on），任何几何都推不出来。这 6 个里 `in front of`
   在单帧 2D 证据下不可判定，占本数据位置类金标准的 19%（26/136）。

## 许可与限制

- 底层图像来自 COCO，版权归原权利人；PSG 标注用于研究用途。
- 关系标注是稀疏模板标注，不覆盖所有几何上成立的谓词；因此本项目**不用官方关系算准确率**，
  只用它做一致性参考。
- 类别与谓词呈长尾分布。
- 细长结构（杆、线、天线）的分割标注本身有噪声，会影响 `fill` 与 `contact` 的金标准。

## 复现

主实验的 400 场景集直接从 HuggingFace 镜像的 parquet 解出，不经过旧项目：

```bash
# 需要 pyarrow；默认读 data/raw/psg_hf/validation-00000-of-00001.parquet
python scripts/expand_psg.py --scenes 400 --name psg400
```

40 场景遗留集来自同项目的早期版本，只在需要复现旧数字时才重建：

```bash
python scripts/import_psg.py --source <含 data/processed/scenes.jsonl 的项目根目录>
```

`expand_psg.py` 逐字节复制内嵌的 JPEG/PNG，不重新编码；`import_psg.py` 会复制 40 张图与
40 张 mask，重写路径，并写出 `data/manifest.json`（含源文件 SHA-256、场景/对象/关系计数）。
