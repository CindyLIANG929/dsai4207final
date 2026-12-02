# 数据集

两套，用途不同。**stage 1 和 stage 2 都用 `data/psg400`**，`data/scenes.jsonl` 是早期 40 场景的遗留集，只在旧脚本里还有引用。

| 目录 | 场景 | 物体 | 关系 | 谓词 | 谁在用 |
|---|---:|---:|---:|---:|---|
| `data/psg400/` | 400 | 5,152 | 2,645 | 52 | stage 1 / stage 2 / stage 3 |
| `data/scenes.jsonl`（+ `images/` `masks/`） | 40 | 442 | 262 | 34 | 旧脚本，保留只为复现历史结果 |

## 目录结构

```
data/
  psg400/
    scenes.jsonl          每行一个场景
    images/               400 张 JPEG
    masks/                400 张 PNG 分割图（每个物体一个 id）
    features.json         几何缓存（bbox / area / fill / components / centroid / spans）
    manifest.json         来源清单
  scenes.jsonl            40 场景遗留集
  images/ masks/          对应的图像与掩码
```

## scenes.jsonl 的字段

```json
{
  "scene_id": "psg_1159699",
  "width": 640, "height": 480,
  "objects": [
    {"id": "person_1", "label": "person", "bbox": [x1, y1, x2, y2],
     "isthing": true}
  ],
  "official_relations": [
    {"subject_id": "person_1", "predicate": "sitting on", "object_id": "bench_1"}
  ],
  "provenance": {
    "image_path": "data/psg400/images/1159699.jpg",
    "mask_path":  "data/psg400/masks/1159699.png"
  }
}
```

`bbox` 是 `[x1, y1, x2, y2]`，图像坐标系，原点左上，y 向下。`features.json` 里额外有 `area`（像素数）、`fill`（像素数 / bbox 面积）、`components`（连通块数）、`centroid`、`extent`、`spans`（扫描线，用于 `mask` 表示）。

## 为什么有两个集

`psg400` 是 PSG validation 按 parquet 顺序的**前 400 个场景**（不是随机抽样），用来做关系预测（stage 1）。40 场景集是项目第一阶段的数据，规模只够做几何谓词的消融（contact / fill / enclosure 那批），不够支撑 52 谓词的分布。两者场景不重叠，**不要把两边的数字放在同一张表里比**。

## 重新生成

```bash
# 400 场景主集：直接从镜像的 parquet 解出（需要 pyarrow）
python scripts/expand_psg.py --scenes 400 --name psg400

# 40 场景遗留集：从早期项目的 data/processed/scenes.jsonl 导入
python scripts/import_psg.py --source /path/to/sibling/project
```

`expand_psg.py` 从 Hugging Face 镜像 `wliafe/PSG` 读 parquet（验证集即官方测试集），
逐字节复制内嵌的图像与 mask；`import_psg.py` 只负责把早期项目的产物搬进来，需要显式给路径。

## 来源与许可

- 关系谓词与场景图标注来自 **PSG**（Yang et al., ECCV 2022），56 个谓词，基于 COCO 全景分割。
- 图像来自 COCO，**版权归原始拍摄者**，遵循 COCO 的图像使用条款；本项目只做研究用途分发，不再分发原图以外的任何衍生品。
- 本仓库里的 `masks/` 是 PSG 全景分割标注的重编码，不是重新标注。
- 引用：

```bibtex
@inproceedings{yang2022psg,
  title={Panoptic Scene Graph Generation},
  author={Yang, Jingkang and Ang, Yi Zhe and Guo, Zujin and Zhou, Kaiyang and Zhang, Wayne and Liu, Ziwei},
  booktitle={ECCV}, year={2022}
}
```

## 已知问题

- 52 个谓词里，出现少于 10 次的长尾占一半；单格样本 56 条时，这些类别的准确率基本是噪声。
- `in front of` 需要深度信息，无法从二维框判定，在 stage 1 里被排除在位置轴之外，但仍保留在具体轴的词表里（占样本 14 条，属于结构性失分）。
- 标注本身有歧义：`on` / `sitting on` / `standing on` 的边界不清晰，PSG 论文也把这条列为数据噪声来源。
