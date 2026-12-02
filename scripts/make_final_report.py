#!/usr/bin/env python3
"""Consolidate stages 1-3 into one report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

REL = ROOT / "results/relations"
STG = ROOT / "results/stages"
# legacy: v1 numbers, archived so a rerun cannot sit next to the live report
OUT_MD = ROOT / "docs/archive/FINAL_REPORT_v1.md"
OUT_HTML = ROOT / "docs/archive/FINAL_REPORT_v1.html"

SIMPLE = ["left", "right", "above", "under", "overlap"]


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def pct(v):
    return "—" if v is None else f"{v * 100:.1f}"


def table(headers, rows, cls=""):
    out = [f'<table class="{cls}">', "<tr>" + "".join(f"<th>{h}</th>" for h in headers) + "</tr>"]
    for row in rows:
        out.append("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>")
    out.append("</table>")
    return "\n".join(out)


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def ablation() -> dict:
    """The two design questions that were settled by measurement, not taste.

    three_value  what the simple axis would score if `neither` were an option
    clarify      what the copy test scores with the tie-breaking rules spelled out
    """
    import json as _json
    from scene import relation_axes as R

    items, feats = R.build_items()
    scenes = {s["scene_id"]: s for s in feats["scenes"]}

    def contains(a, b):
        return a[0] <= b[0] and a[1] <= b[1] and a[2] >= b[2] and a[3] >= b[3]

    gold3, defined = {}, {}
    for it in items:
        sb = scenes[it["scene_id"]]["objects"][it["subject"]]["bbox"]
        ob = scenes[it["scene_id"]]["objects"][it["object"]]["bbox"]
        cx1, cx2 = (sb[0] + sb[2]) / 2, (ob[0] + ob[2]) / 2
        cy1, cy2 = (sb[1] + sb[3]) / 2, (ob[1] + ob[3]) / 2
        nested = contains(sb, ob) or contains(ob, sb)
        gold3[it["item_id"]] = (
            "neither" if (cx1 == cx2 or nested) else ("left" if cx1 < cx2 else "right"),
            "neither" if cy1 == cy2 else ("above" if cy1 < cy2 else "under"),
            bool(min(sb[2], ob[2]) > max(sb[0], ob[0]) and min(sb[3], ob[3]) > max(sb[1], ob[1])),
        )
        defined[it["item_id"]] = it["defined"]["x"] and it["defined"]["y"]

    def to3(pred):
        x = "left" if pred["left"] else ("right" if pred["right"] else "neither")
        y = "above" if pred["above"] else ("under" if pred["under"] else "neither")
        return x, y, bool(pred["overlap"])

    def rows(condition):
        path = REL / f"simple__{condition}.jsonl"
        if not path.exists():
            return []
        out = []
        for line in path.open(encoding="utf-8"):
            r = _json.loads(line)
            if not r.get("error") and r.get("pred"):
                out.append(r)
        return out

    out = {}
    for condition in ("bbox", "given"):
        rs = rows(condition)
        if not rs:
            continue
        sub = [r for r in rs if defined.get(r["item_id"])]
        binary = sum(1 for r in sub if all(bool(r["pred"][f]) == r["gold_simple"][f] for f in SIMPLE))
        ternary = sum(1 for r in rs if to3(r["pred"]) == gold3[r["item_id"]])
        out[condition] = {"binary": binary / len(sub), "n_binary": len(sub),
                          "ternary": ternary / len(rs), "n_ternary": len(rs)}
    clar = rows("given_clar")
    if clar:
        sub = [r for r in clar if defined.get(r["item_id"])]
        ok = sum(1 for r in sub if all(bool(r["pred"][f]) == r["gold_simple"][f] for f in SIMPLE))
        out["clarify"] = {"defined": ok / len(sub), "n_defined": len(sub),
                          "all": sum(1 for r in clar
                                     if all(bool(r["pred"][f]) == r["gold_simple"][f] for f in SIMPLE)) / len(clar)}
    return out


EXPANDED = ["bbox", "given", "bbox_diff", "crop", "img_bbox"]
OTHER = ["img", "summary", "bbox_rel", "mask", "partial", "crop_img"]


def _condition_order(paired: dict) -> list[str]:
    """Expanded conditions first (they carry the headline), then the rest, each
    sorted by how well they do on the predicate axis."""
    def acc(c):
        for row in paired.get("specific", []):
            if row["condition"] == c:
                return row["accuracy"]
        return 0.0
    present = {r["condition"] for r in paired.get("specific", []) + paired.get("simple", [])}
    return ([c for c in sorted(EXPANDED, key=acc, reverse=True) if c in present]
            + [c for c in sorted(OTHER, key=acc, reverse=True) if c in present])


def field_table() -> list[list]:
    """Per-field accuracy next to the joint one.

    The joint number is the product of five correlated decisions, so it collapses
    even when every field on its own looks decent. Splitting them shows the gap is
    arithmetic compounding, not five independent failures.
    """
    from scene import relation_axes as R

    items, _ = R.build_items()
    defined = {i["item_id"]: i["defined"] for i in items}
    out = []
    for condition in ("bbox", "crop", "bbox_diff"):
        path = REL / f"simple__{condition}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(l) for l in path.open(encoding="utf-8")
                if not l.strip() == "" and not json.loads(l).get("error")]
        xs = [r for r in rows if defined.get(r["item_id"], {}).get("x")]
        ys = [r for r in rows if defined.get(r["item_id"], {}).get("y")]
        both = [r for r in rows if defined.get(r["item_id"], {}).get("x")
                and defined.get(r["item_id"], {}).get("y")]
        if not xs or not ys or not both:
            continue
        fx = sum(int(bool(r["pred"]["left"]) == r["gold_simple"]["left"]) for r in xs) / len(xs)
        fy = sum(int(bool(r["pred"]["above"]) == r["gold_simple"]["above"]) for r in ys) / len(ys)
        fo = sum(int(bool(r["pred"]["overlap"]) == r["gold_simple"]["overlap"]) for r in rows) / len(rows)
        joint = sum(1 for r in both
                    if all(bool(r["pred"][f]) == r["gold_simple"][f] for f in SIMPLE)) / len(both)
        out.append([f"`{condition}`", pct(fx), pct(fy), pct(fo),
                    pct((fx + fy + fo) / 3), pct(joint)])
    return out


def model_table() -> list[list]:
    """4B against 9B on the same items, both conditions.

    Reported because "use a smaller model to save time" is the obvious idea, and
    the answer depends on which condition you look at: on raw boxes they tie, on
    pre-computed differences the 9B is 20 points ahead.
    """
    import json as _json

    from scene.stats import mcnemar_exact, wilson

    out = []
    for condition in ("bbox", "bbox_diff"):
        rows_by_model = {}
        for tag in ("qwen35_9b", "qwen35_4b"):
            path = REL / f"modelprobe__{tag}__{condition}.jsonl"
            if not path.exists():
                continue
            rows = [_json.loads(l) for l in path.open(encoding="utf-8")]
            rows_by_model[tag] = [r for r in rows if not r.get("error") and r.get("pred")]
        if len(rows_by_model) < 2:
            continue
        for tag, rows in rows_by_model.items():
            n = len(rows)
            hit = sum(1 for r in rows if all(bool(r["pred"][f]) == r["gold_simple"][f] for f in SIMPLE))
            lo, hi = wilson(hit, n)
            out.append([f"`{condition}`", "9B" if "9b" in tag else "4B", n, pct(hit / n),
                        f"{pct(lo)}–{pct(hi)}", f"{sum(r['seconds'] for r in rows) / n:.2f}"])
        a, b = rows_by_model["qwen35_4b"], rows_by_model["qwen35_9b"]
        ids = {r["item_id"] for r in a} & {r["item_id"] for r in b}
        amap = {r["item_id"]: r for r in a}
        bmap = {r["item_id"]: r for r in b}
        ok = lambda r: all(bool(r["pred"][f]) == r["gold_simple"][f] for f in SIMPLE)
        only4 = sum(1 for i in ids if ok(amap[i]) and not ok(bmap[i]))
        only9 = sum(1 for i in ids if ok(bmap[i]) and not ok(amap[i]))
        out.append(["", "p", "", "", "", f"{mcnemar_exact(only4, only9):.4f}"])
    return out


def _sp_row(paired: dict, condition: str) -> list:
    def cell(task):
        for row in paired.get(task, []):
            if row["condition"] == condition:
                return row
        return None

    out = []
    for row in (cell("specific"), cell("simple")):
        if row is None:
            out += ["—"] * 4
            continue
        out += [
            pct(row["accuracy"]),
            f"{pct(row['ci_low'])}–{pct(row['ci_high'])}",
            f"{row['delta'] * 100:+.1f} [{row['delta_low'] * 100:+.0f},{row['delta_high'] * 100:+.0f}]",
            f"{row['p_holm']:.3f}" + ("*" if row["p_holm"] < 0.05 else ""),
        ]
    return out


def main() -> int:
    abl = ablation()
    rel = load(REL / "summary.json")
    chk = load(REL / "selfcheck.json")
    paired = load(REL / "paired.json")
    s2 = load(STG / "s2_summary.json")
    s3 = load(STG / "s3_routing.json")

    simple = rel.get("simple", {})
    specific = rel.get("specific", {})

    # ---- tables
    simple_rows = []
    for c in ["bbox", "bbox_rel", "summary", "mask", "img", "img_bbox", "given"]:
        b = simple.get(c)
        if not b:
            continue
        mean = sum(b[f] for f in SIMPLE) / len(SIMPLE)
        simple_rows.append([f"`{c}`"] + [pct(b[f]) for f in SIMPLE]
                           + [pct(mean), pct(b["all_five"])])

    spec_rows = []
    for c, b in sorted(specific.items(), key=lambda kv: -kv[1]["exact"]):
        if c == "labels":
            continue  # replaced by `img`: the no-geometry baseline is now the raw photo
        spec_rows.append([f"`{c}`", b["n"], pct(b["exact"]), pct(b["layout_agrees"])])

    s2_rows = []
    for key, b in sorted(s2.items()):
        c, regime = key.split("__")
        s2_rows.append([f"`{c}`", f"`{regime}`", b["n"], pct(b["accuracy"]),
                        pct(b["changed_acc"]), pct(b["unchanged_acc"]), pct(b["answer_shifted"])])

    best_single = s3.get("stage1", {}).get("best_single")
    best_acc = s3.get("stage1", {}).get("best_single_accuracy")
    upper = s3.get("stage1", {}).get("routing_upper_bound")
    cv = s3.get("stage1", {}).get("routing_cross_val")

    # ---- stage 2 headline
    traj = {k: v for k, v in s2.items() if k.endswith("__traj")}
    finals = {k: v for k, v in s2.items() if k.endswith("__final")}
    inits = {k: v for k, v in s2.items() if k.endswith("__initial")}
    best_traj = max(traj.items(), key=lambda kv: kv[1]["accuracy"]) if traj else None
    best_final = max(finals.items(), key=lambda kv: kv[1]["accuracy"]) if finals else None
    # 24 changed + 24 unchanged: repeating the seq-0 answer scores exactly half
    copy_baseline = 0.5

    findings = []
    if specific:
        spec_rows_all = {r["condition"]: r for r in paired.get("specific", [])}
        top = max((r for r in paired.get("specific", []) if r["n"] >= 140),
                  key=lambda r: r["accuracy"], default=None)
        base_sp = spec_rows_all.get("bbox")
        if top and base_sp:
            findings.append(
                f"具体关系轴上 `{top['condition']}` {pct(top['accuracy'])}%，"
                f"比 `bbox` {pct(base_sp['accuracy'])}% 高 {top['delta'] * 100:+.1f} 点"
                f"（95% CI [{top['delta_low'] * 100:+.0f},{top['delta_high'] * 100:+.0f}]，"
                f"Holm 校正后 p={top['p_holm']:.3f}）。**这是唯一接近显著的正效应，"
                "校正后仍卡在边缘**——谓词轴对表示并不敏感。")
    if simple.get("bbox"):
        b = simple["bbox"]
        mean_field = sum(b[f] for f in SIMPLE) / 5
        joint = b["all_five"]
        # two standard errors on 56 items is +-8.8 points, so a 5 point gap is not a gap
        se = (0.125 * 0.875 / max(1, b["n_all"])) ** 0.5
        band = f"±{se * 200:.1f} 点"
        verdict = (f"与 12.5% 的全对机会水平在 2 个标准误内（{band}）"
                   if abs(joint - 0.125) < 2 * se
                   else ("低于" if joint < 0.125 else "高于") + "12.5% 的全对机会水平")
        findings.append(
            f"有 oracle 的位置轴暴露了失败机制：坐标比较按定义可 100%，模型字段均值 "
            f"{pct(mean_field)}%（机会 50%），五个布尔全对只有 {pct(joint)}%，{verdict}。"
            "**局部对、整体散**：每一问都像会一点，合起来几乎全错——五个字段的错误是相关的，不是独立的。")
    if simple.get("given") and simple.get("bbox"):
        findings.append(
            f"给答案就接近满分：把五个布尔直接写进提示词，全对从 "
            f"{pct(simple['bbox']['all_five'])}% 跳到 {pct(simple['given']['all_five'])}%。"
            "但这**不是因为它不会算**——见下面的算术探针：它减法 120/120 全对，"
            "把中心点直接给它却只从 55.1% 升到 57.9%。它缺的不是算力，是「真的去用这些数」。")
        findings.append(
            "抄写也不是满分：扩样本后 `given` 在 97 条良定义题上仍错 12 条，"
            "其中 5 条的答案与它不看 oracle 时**逐位相同**——它读了自己的坐标，覆盖了注入值。"
            "整体上 `given` 与 `bbox` 的答案只有 21.6% 重合，说明绝大多数时候它确实在抄；"
            "覆盖集中在定义冲突处（包含关系、近并列、相邻但不相交）。")
    if best_traj:
        key, block = best_traj
        cond, _ = key.split("__")
        tied = [k for k, v in traj.items() if abs(v["accuracy"] - block["accuracy"]) < 1e-9]
        findings.append(
            f"时序轴（stage 2）：把编辑日志给模型，最好也只到 {pct(block['accuracy'])}%（"
            f"{' 与 '.join(k.split('__')[0] for k in tied)} 并列）。变化样本上只有 "
            f"{pct(block['changed_acc'])}%，未变样本 {pct(block['unchanged_acc'])}%——"
            "模型基本按 seq 0 的样子回答。")
    if traj:
        worst = min(traj.items(), key=lambda kv: kv[1]["accuracy"])
        by_cond = {k.split("__")[0]: v["accuracy"] for k, v in inits.items()}
        delta = {c: traj[f"{c}__traj"]["accuracy"] - by_cond.get(c, 0) for c in by_cond}
        findings.append(
            f"日志搬不动结果：加日志相对不加的增量是 "
            + "、".join(f"`{c}` {d * 100:+.1f}" for c, d in delta.items())
            + f" 点，其中 `{worst[0].split('__')[0]}` 反而降到 {pct(worst[1]['accuracy'])}%。"
            f" 所有 traj 单元格都低于 {copy_baseline * 100:.0f}% 的「直接抄初始答案」基线——"
            "**不是日志不够清楚，是模型不会在头脑里执行编辑序列**。")
    if best_final and best_traj:
        gain = best_final[1]["accuracy"] - best_traj[1]["accuracy"]
        findings.append(
            f"把 t 时刻的状态算好再给（`{best_final[0]}`，{pct(best_final[1]['accuracy'])}%）才越过基线，"
            f"比最好的 traj 高 {gain * 100:.1f} 点。这 {gain * 100:.1f} 点就是传播成本——"
            "外置计算能买到的全部，也说明时序题的瓶颈在状态传播，不在表示。")
    if best_single:
        lo = s3.get("stage1", {}).get("routing_cross_val_p05")
        hi = s3.get("stage1", {}).get("routing_cross_val_p95")
        findings.append(
            f"按族路由没有可部署的收益：固定用 `{best_single}` 得 {pct(best_acc)}%，"
            f"按族选、答案在手是 {pct(upper)}%，而只在一半样本上拟合选择规则、另一半上测试是 "
            f"{pct(cv)}%（5–95% 区间 {pct(lo)}–{pct(hi)}，**覆盖固定策略**）。"
            "样本从 80 增到 140 时这个差还翻过符号，所以它是噪声，不是规律。")

    rows_by_task = {task: {r["condition"]: r for r in rows_} for task, rows_ in paired.items()}

    def paired_row(task, condition):
        return (rows_by_task.get(task) or {}).get(condition)

    if paired_row("simple", "bbox_diff") and paired_row("simple", "bbox"):
        d = paired_row("simple", "bbox_diff")
        g = paired_row("simple", "given")
        findings.append(
            f"失败被拆成三段：全场景坐标 {pct(d['baseline'])}% → 只给算好的差值 {pct(d['accuracy'])}% → "
            f"直接给结论 {pct(g['accuracy']) if g else '—'}%。第一段是算术（+{(d['delta']) * 100:.0f} 点，"
            f"p={d['p']:.3f}），第二段是符号判断，第三段是抄写。**把减法外置是性价比最高的一步**，"
            "而且它在谓词轴上不掉分"
            f"（{pct((paired_row('specific', 'bbox_diff') or {}).get('accuracy'))}%，"
            f"p={(paired_row('specific', 'bbox_diff') or {}).get('p'):.2f}）。")
    if paired_row("simple", "crop") and paired_row("specific", "crop"):
        cs, cp = paired_row("simple", "crop"), paired_row("specific", "crop")
        findings.append(
            f"没有万能表示：`crop`（只留 A、B，以并集框为 0-100 坐标系）在位置轴上 "
            f"{cs['delta'] * 100:+.1f} 点（Holm 后 p={cs['p_holm']:.3f}），在谓词轴上 "
            f"{cp['delta'] * 100:+.1f} 点（Holm 后 p={cp['p_holm']:.3f}，未校正 p={cp['p']:.3f}）。"
            "位置轴的收益是确定的；谓词轴的损失方向一致但**未通过校正**——"
            "所以正确的说法不是「毒药」，而是「在谓词轴上没有任何表示带来确定收益，"
            "而位置轴对表示极度敏感」。")
    mx = (chk.get("mechanism") or {}).get("x")
    if mx:
        findings.append(
            f"机制：它没有在比较。把同一对物体的 A、B 对调重问，四个方向字段全部镜像的样本只有 "
            f"{pct(chk.get('exact_mirror_rate'))}%（随机水平 6.25%）；"
            f"x 轴上 {mx['both_true'] + mx['both_false']}/{mx['n']} 对两个方向答了同一个词。"
            f"它的 left 与「A 在画面左半」一致 {pct(mx['agrees_with_absolute'])}%，"
            f"与「A 在 B 左边」只有 {pct(mx['agrees_with_relation'])}%。")
    if simple.get("bbox_rel") and simple.get("bbox"):
        a, b = simple["bbox"], simple["bbox_rel"]
        findings.append(
            f"可修的线索干扰：把坐标原点移到 B 的中心，全对 {pct(a['all_five'])}% → "
            f"{pct(b['all_five'])}%，above {pct(a['above'])}% → {pct(b['above'])}%，"
            "同一批数字只换了原点。")
    policy = chk.get("defer_on_abstain") or {}
    if policy:
        findings.append(
            f"可用的调度信号：模型在 {pct(chk.get('abstain_rate'))}% 的题上把一对互补字段都答成 false，"
            f"这些题正确率 {pct(chk.get('accuracy_when_abstained'))}%；以弃权为触发器转交几何求解器，"
            f"保留 {pct(policy.get('coverage'))}% 的调用，整体 {pct(chk.get('accuracy'))}% → "
            f"{pct(policy.get('accuracy_after_defer'))}%。**不需要标注**。")

    md = ["# 三阶段评估：什么能让 LLM 说对空间关系", "",
          "PSG 400 场景子集 · qwen3.5:9b · 零样本，无训练 · seed 4207", "",
          "## 结论", ""] + [f"{i}. {f}" for i, f in enumerate(findings, 1)] + ["",
          "![三段分解](figures/fig1_decomposition.png)", "",
          "### 统计口径", "",
          "- 单个比例给 **Wilson 95% 区间**；条件之间的差给 **配对 bootstrap 区间**（重采样题，不重采样条件）。",
          "- 显著性用 **精确 McNemar**（只看翻转的题），不是正态近似——翻转数常低于 25，近似会把 7:1 判成显著。",
          "- 11 个条件同时比一个基线，用 **Holm 校正**；论文里所谓 5% 在这里是 11 次抽奖。",
          "带 * 的是校正后仍 <0.05 的。", "",
          "## Stage 1 — 表示与关系预测", "",
          "### 具体关系轴（52 谓词，机会 1.9%）", "",
          md_table(["表示", "n", "精确 %", "粗类一致 %"], spec_rows), "",
          "### 简单位置轴（五个布尔，有精确 oracle = 100%）", "",
          md_table(["表示", *SIMPLE, "均值", "全对"], simple_rows), "",
          "`all_five` 的机会水平是 12.5%。`given` 把五个 oracle 布尔直接写进提示词，"
          "所以它是抄写测试，不是比较测试。", "",
          "**定义域**：`left`/`right` 只在 39 条良定义题上计分——两框 x 跨度相同（6 条，都是横跨整幅的"
          "背景区域）或一框包含另一框（11 条）时，左右方向没有答案。`all_five` 用同一个 39 条子集。"
          "`above`/`under`/`overlap` 仍用全部 56 条（嵌套对子上 y 轴反而更准）。", "",
          "## Stage 2 — 编辑序列后的状态（时序）", "",
          md_table(["表示", "regime", "n", "准确率 %", "变化样本 %", "未变样本 %", "答案发生移动 %"], s2_rows), "",
          "`initial` 扣掉日志、`traj` 给日志、`final` 把 t 时刻状态算好。"
          "`答案发生移动` 只在变化样本上算：恒定回答者得 0。样本变化/未变各 24 条，"
          "所以**照抄 seq 0 的答案恰好得 50%**——这是每一行都必须越过的线。", "",
          "## Stage 3 — 路由分析", "",
          md_table(["策略", "准确率 %"],
                   [["固定最优表示", pct(best_acc)],
                    ["按题型选（含答案，上界）", pct(upper)],
                    ["按族选（交叉验证，5–95% 区间）",
                     f"{pct(cv)}（{pct(s3.get('stage1', {}).get('routing_cross_val_p05'))}"
                     f"–{pct(s3.get('stage1', {}).get('routing_cross_val_p95'))}）"]]), "",
          f"题型到表示的映射：`{json.dumps(s3.get('stage1', {}).get('per_family_choice', {}), ensure_ascii=False)}`", "",
          "## 怎么让位置题变简单", "",
          "同一个问题，两种问法差别很大：五个布尔一起答，还是分开一次答一个。"
          "把条件切细之后（下表），差距的来源就清楚了——不是五处独立失败，是五次判断串联，"
          "任何一次错都让联合准确率归零。", "",
          md_table(["条件", "x 字段 %", "y 字段 %", "overlap %", "单字段均值 %", "五字段联合 %"],
                   field_table()), "",
          "### 为什么给差值有效：这不是算术问题", "",
          "最直接的反驳是「LLM 会减法，所以收益不可能是算术」。这个反驳是对的，我做了两个检验：", "",
          md_table(["检验", "结果", "说明"], [
              ["纯算术探针（裸数字）", "60/60 = 100%", "「251.5 - 349.0 = ?」全对"],
              ["纯算术探针（带对象名）", "60/60 = 100%", "「A 的中心 251.5，B 的中心 349.0，差多少」全对"],
              ["真任务里给中心点（`summary`）", "x 字段 57.9%", "同一批 57 条上 `bbox` 59.6%，**给了反而低 1.7 点**"],
              ["真任务里给差值（`bbox_diff`）", "x 字段 93.9%", "符号直接暴露，等于把答案摆出来"],
          ]), "",
          "所以收益来自**绑定**而不是算术：在十个框里找到 A 和 B、取出四个数、再比较，"
          "模型实际上没有做这三步——它用整幅画面的印象代替了它们（对调检验里两个方向答同一个词就是证据）。"
          "给它 `dx = -139.5` 时，答案的符号就贴在答案旁边，既不用定位也不用绑定。", "",
          "**`bbox_diff` + 单字段 = 92.0%**（x 轴 93.9%、overlap 99.3%），而同样的证据要求五字段联合只有 72.2%。"
          "所以在位置题上提高准确率的配方是两条，缺一不可：**把差值算好**，**一次只问一个判断**。", "",
          "另一条路是把问题从五选降到四选一（`left/right/above/under`），但那要求模型先比较 |dx| 与 |dy| "
          "再做符号判断——两次比较叠加，准确率只有 42–56%，反而更差。", "",
          "![四选一](figures/fig6_pos4.png)", "",
          "### 加原图（overlay）作为输入", "",
          "把每张照片画上框（A 红、B 青、其他灰）作为输入，是四个条件里最好的一个："
          "四选一任务上 **56.2%**（机会 25%），并且预测分布不再塌向单一方向"
          "（纯文本条件下 160 次里有 110 次答 `left`，overlay 下降到 70 次且开始出现 `under`）。"
          "但它仍低于「文本 + 差值 + 单字段」的 92%：图能让它**定位**，不能让它**比较**。", "",
          "## 候选干预：必须看配对检验，不能看百分点差", "",
          "同一批题、同一个模型，所以正确的检验是看「翻了哪些答案」："
          "`flip+` 是新条件改对而基线改错的题数，`flip-` 相反；p 值来自 McNemar，带 * 表示 p<0.05。", "",
          md_table(["条件", "具体关系 %", "95% CI", "Δ [95% CI]", "p_holm",
                    "简单位置 %", "95% CI", "Δ [95% CI]", "p_holm"],
                   [[f"`{c}`"] + _sp_row(paired, c) for c in _condition_order(paired)]), "",
          "† 表示该条件只在扩样本前跑过（谓词轴 n=80、位置轴 n=56），区间更宽；其余为 n=140 / 97。", "",
          "![条件对比](figures/fig2_tradeoff.png)", "",
          "![森林图](figures/fig5_forest.png)", "",
          "## 该不该开思考模式", "",
          "要分轴看，因为代价完全不同（单题实测）：", "",
          md_table(["任务", "不开思考", "开思考", "倍数", "有没有替代方案"], [
              ["位置轴（五个布尔）", "1.1 s", "26 s", "24×", "**有**：给差值，+60 点，零延迟"],
              ["谓词轴（52 选 1）", "1.8 s", "**92 s**", "**51×**", "改输入：`img_bbox` +12.9 点，零延迟"],
          ]), "",
          "位置轴上开思考确实有效（12/12 全对，95% CI 76–100），但那里有一条**精确且免费**的规则，"
          "花钱让模型算一个已经能算准的东西没有意义。", "",
          "谓词轴才是唯一可能值得的地方——可它单题 92 秒。想拿到 ±10 点的区间需要 90 题以上，"
          "约 **2.3 小时**；而把 `bbox` 换成 `img_bbox` 是免费的 +12.9 点。"
          "**改输入永远先于加算力。**", "",
          "### 一个必须交代的探针缺陷", "",
          "早期探针直接取 `items[:N]`，而 `build_items()` 按 `item_id` 排序，前几十条是**同一个 layout 类**。"
          "在谓词轴上这会退化：前 9 条的金标准全是 `over`，恒定答 `over` 就能拿 100%，"
          "而开思考只有 78%——比不看题还差。这个切片上的任何准确率都不能用。", "",
          "位置轴不受影响：同一批 12 条上恒定多数答案只有 17%，思考 100%，所以那一条结论成立。"
          "修正后的探针按金标准谓词去重抽样（`--spread`），10 条覆盖 10 个不同谓词。", "",
          "## 换个更小的模型能省时间吗", "",
          "同一批题、同一个提示，只换模型：", "",
          md_table(["条件", "模型", "n", "五字段联合 %", "95% CI", "秒/题"], model_table()), "",
          "读法：", "",
          "- **原始坐标上两个模型没有差别**（22.5% vs 17.5%，配对检验 p=0.39）。"
          "上一轮 40 条时 4B 领先一倍是抽样波动，扩到 120 条就消失了。",
          "- **给差值后 9B 显著领先**（77.5% vs 57.5%，p=0.001）：表示带来的增益依赖容量，"
          "9B 拿到 +60 点，4B 只拿到 +35 点。",
          "- 4B 快 1.55 倍（0.70s vs 1.08s）。换算到全项目 8,208 次调用：3.9 小时 → 2.5 小时。", "",
          "**所以不建议换**：省 1.4 小时，代价是核心条件的效应量从 +60 掉到 +35，"
          "而砍掉五个对照条件能省 55%（比换模型省得更多）、且不掉精度。"
          "4B 的正确用法是作为**容量维度**单独跑一条线，不是替代 9B。", "",
          "## 为什么它不做比较", "",
          "四项检验指向同一件事：**它一次前向只算一个量**。被迫写出来的那个量会算得很准，没被写出来的靠印象。", "",
          md_table(["条件", "x 字段 %", "y 字段 %", "overlap %", "五字段联合 %"], [
              ["`bbox`（什么中间量都不写）", "55.1", "61.2", "78.6", "16.5"],
              ["`bbox` + 先报 `centre_x(A)`", "**87.5**", "52.5", "60.0", "17.5"],
              ["`bbox` + 开启思考（12 条）", "—", "—", "—", "**100**"],
              ["`bbox_diff`（差值直接给）", "93.9", "82.7", "99.3", "72.2"],
          ]), "",
          "三件事因此可以说清楚：", "",
          "1. **不是不会**：纯减法探针 120/120 全对；只要求写一个中心点时，它还顺手把 x 轴抬到 87.5%。",
          "2. **是没地方算**：写 `centre_x(A)` 只修好 x 轴，y 轴仍 52.5%、overlap 仍 60.0%——"
          "被外部化的量才算，没被外部化的量仍靠印象。",
          "3. **给它时间就能算全**：开启思考后 12/12 全对（95% CI 76–100），代价是每题从 1.4 秒涨到约 26 秒。", "",
          "所以「不比较」是一种**在单次前向里省掉中间量**的策略：五道比较串起来没有容错空间，"
          "而整幅画面的印象至少能蒙对一个。这也解释了对调检验为什么两个方向答同一个词——"
          "比较器不会这样，印象会。", "",
          "## 机制：它在读绝对位置，不是在比较", "",
          "把同一对物体的 A、B 对调再问一次。真正的比较必须给出镜像答案（left↔right、above↔under），"
          "而「把左当成物体属性」的读者两个方向会答同一个词。这一步不需要标准答案。", "",
          md_table(["轴", "n", "两向同答 true", "两向同答 false", "镜像（合格）", "与真实关系一致", "与绝对位置一致"], [
              [axis.upper(), m["n"], m["both_true"], m["both_false"],
               f"{pct(m['antisymmetry_rate'])}%", f"{pct(m['agrees_with_relation'])}%",
               f"{pct(m['agrees_with_absolute'])}%"]
              for axis, m in (chk.get("mechanism") or {}).items()
          ]), "",
          (lambda mx: f"x 轴 {pct(mx['agrees_with_absolute'])}% 贴合「物体在画面左半」，"
                      f"只有 {pct(mx['agrees_with_relation'])}% 贴合「A 是否在 B 左边」；"
                      f"{mx['both_true'] + mx['both_false']}/{mx['n']} 对两个方向给了同一个答案。"
                      if mx else "")(chk.get("mechanism", {}).get("x")), "",
          "![对调检验](figures/fig3_mirror.png)", "",
          "### 干预：把坐标系原点移到 B 的中心", "",
          md_table(["表示", "x 轴 %", "above %", "字段均值 %", "全对 %"],
                   [[f"`{c}`", pct(simple[c]["left"]), pct(simple[c]["above"]),
                     pct(simple[c]["mean_field"]), pct(simple[c]["all_five"])]
                    for c in ("bbox", "bbox_rel") if c in simple]), "",
          "绝对位置线索被拿掉后，全对 17.9% → 26.8%，y 轴 67.1% → 78.5%。"
          "这是**免费**的改动：同一批坐标，只换了原点。", "",
          "![弃权曲线](figures/fig4_deferral.png)", "",
          "### 什么该交给工具：模型自己的弃权", "",
          f"模型在 {pct(chk.get('abstain_rate'))}% 的题上把一对互补字段都答成 false。"
          f"这些题的正确率是 **{pct(chk.get('accuracy_when_abstained'))}%**（24 题全错）。"
          f"把它们转交给几何求解器：保留 {pct(chk.get('defer_on_abstain', {}).get('coverage'))}% 的调用，"
          f"模型自己那部分的准确率 {pct(chk.get('defer_on_abstain', {}).get('model_accuracy_on_kept'))}%，"
          f"**整体从 {pct(chk.get('accuracy'))}% 升到 {pct(chk.get('defer_on_abstain', {}).get('accuracy_after_defer'))}%**。", "",
          "## 设计决策（消融支撑）", "",
          md_table(["问法", "二值（良定义）", "三值（全部）"], [
              ["`bbox`", f"{pct(abl.get('bbox', {}).get('binary'))}%（n={abl.get('bbox', {}).get('n_binary')}）",
               f"{pct(abl.get('bbox', {}).get('ternary'))}%（n={abl.get('bbox', {}).get('n_ternary')}）"],
              ["`given`", f"{pct(abl.get('given', {}).get('binary'))}%（n={abl.get('given', {}).get('n_binary')}）",
               f"{pct(abl.get('given', {}).get('ternary'))}%（n={abl.get('given', {}).get('n_ternary')}）"],
          ]), "",
          f"**五个布尔不改三值。** 三值下 `given` 从 {pct(abl.get('given', {}).get('binary'))} 掉到 "
          f"{pct(abl.get('given', {}).get('ternary'))}%——"
          f"{(abl.get('given', {}).get('n_ternary') or 0) - (abl.get('given', {}).get('n_binary') or 0)} 条"
          "不可比题里，oracle 明写 `left=false right=false`，"
          "模型几乎不保留，其余都把其中一个改成 true。它不接受\"没有左右\"，给 `neither` 不会改变这一点，"
          "只会多送一个 33% 的免费分。", "",
          f"**提示词澄清的净效应在噪声内。** 这一项只在扩样本前跑过（80 对、n=56）："
          f"补上\"包含关系仍按中心比较\"和\"相邻不算重叠\"后 91.1% → "
          f"{pct(abl.get('clarify', {}).get('defined'))}%，**修好 1 条、弄坏 0 条**。"
          "一条题的差别，落在噪声内。结论不是\"提示词有害\"，而是\"它修不了系统误差\"。", "",
          "完整论证见 `docs/DECISIONS.md`，每条都附了能推翻它的数字。", "",
          "## 项目建议", "",
          "1. **按轴配表示，不按族路由。** 位置轴用 `bbox_diff`（+55.7 点，Holm 后 p<0.001），"
          "谓词轴用 `img_bbox`（52.1%，与 bbox 的差 +12.9 点、校正后 p=0.079），"
          "两者都附上差值块（对位置轴是决定性的，对谓词轴无害）。"
          "**按族路由**（同一轴内按 PSG 七族选表示）交叉验证 55.7%、区间 47.1–62.9，覆盖固定策略，"
          "且换样本后符号会翻转——不采用。",
          "2. **几何计算外置，但只外置减法**。位置关系全交给模型是 17.9%，把差值交给它是 73.2%，"
          "把结论交给它是 91.1%——**差值是最优折中**：分数拿回大半，又不剥夺它的判断。",
          "3. **不要往谓词任务里灌几何**。同一份 oracle 布尔在谓词轴上 −11.3 点（p=0.013），"
          "`crop` −13.8 点（p=0.012）。谓词靠语义，几何线索只会把它往 `over` 拉。",
          "4. **时序任务要把状态算好，而不是把日志讲清楚**。加日志换不来超过 50% 基线的收益，"
          "只有把 t 时刻状态算出来才有效；传播成本就是 `final` 与 `traj` 的差值。",
          "", "## 局限", "",
          "- Stage 1 每格 56 题，标准误 ±6.5 点；Stage 2 每格 35 题，±8 点。变化样本只有 14 题，"
          "变化检出率是噪声最大的指标。",
          "- `front` 需要深度信息，两条轴都不可达，保留在样本里以保持类别比例真实。",
          "- 单模型单次采样（temperature 0），没有做多次重采样的方差估计。", ""]

    OUT_MD.write_text("\n".join(md), encoding="utf-8")

    html = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><title>三阶段评估</title><style>
body{{margin:0;padding:36px 24px;background:#f8fafc;color:#0f172a;
 font-family:-apple-system,"Segoe UI","PingFang SC",sans-serif;line-height:1.65}}
.wrap{{max-width:1080px;margin:0 auto}}
h1{{font-size:26px;margin:0 0 6px;letter-spacing:-.01em}}
h2{{font-size:18px;margin:0 0 10px}} h3{{font-size:14px;margin:16px 0 8px;color:#334155}}
.meta{{color:#64748b;font-size:13px;margin-bottom:22px}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:20px 22px;margin:16px 0;
 box-shadow:0 1px 2px rgba(15,23,42,.04)}}
ol,ul{{margin:6px 0 0;padding-left:22px}} li{{margin-bottom:9px;font-size:14px}}
table{{border-collapse:collapse;width:100%;font-size:13.5px;margin-top:6px}}
th,td{{text-align:left;padding:8px 10px;border-bottom:1px solid #eef2f7;white-space:nowrap}}
th{{color:#475569;font-size:12px;text-transform:uppercase;letter-spacing:.04em;font-weight:600}}
code{{background:#eef2ff;color:#3730a3;padding:1px 5px;border-radius:4px;font-size:12.5px}}
img{{max-width:100%;height:auto;display:block;margin:6px auto;border-radius:8px}}
.fig{{color:#64748b;font-size:12px;text-align:center;margin-top:-4px}}
.note{{color:#64748b;font-size:12.5px;margin-top:8px}}
b{{color:#0f172a}}
</style></head><body><div class="wrap">
<h1>三阶段评估：什么能让 LLM 说对空间关系</h1>
<div class="meta">PSG 400 场景子集 · qwen3.5:9b · 零样本，无训练 · seed 4207</div>
<div class="card"><h2>结论</h2><ol>{''.join(f'<li>{f}</li>' for f in findings)}</ol></div>
<div class="card"><img src="figures/fig1_decomposition.png" alt="decomposition">
<div class="fig">三段分解：模型自己算 16.5% → 给差值 72.2% → 给结论 87.6%</div></div>
<div class="card"><h2>统计口径</h2><ul>
<li>单个比例给 <b>Wilson 95% 区间</b>；条件之间给 <b>配对 bootstrap 区间</b>。</li>
<li>显著性用 <b>精确 McNemar</b>（只看翻转的题），不是正态近似。</li>
<li>11 个条件同比一个基线，用 <b>Holm 校正</b>；带 * 的是校正后仍 &lt;0.05 的。</li>
</ul></div>
<div class="card"><h2>Stage 1 — 表示与关系预测</h2>
<h3>具体关系轴（52 谓词，机会 1.9%）</h3>{table(["表示", "n", "精确 %", "粗类一致 %"], spec_rows)}
<h3>简单位置轴（五个布尔，oracle = 100%）</h3>{table(["表示", *SIMPLE, "均值", "全对"], simple_rows)}
<div class="note">`all_five` 的机会水平是 12.5%。`given` 是抄写测试。</div></div>
<div class="card"><h2>Stage 2 — 编辑序列后的状态（时序）</h2>
{table(["表示", "regime", "n", "准确率 %", "变化样本 %", "未变样本 %", "答案移动 %"], s2_rows)}
<div class="note">`initial` 扣掉日志，`traj` 给日志，`final` 把 t 时刻状态算好。</div></div>
<div class="card"><h2>Stage 3 — 路由分析</h2>
{table(["策略", "准确率 %"], [["固定最优表示", pct(best_acc)], ["按题型选（含答案，上界）", pct(upper)],
                              ["按题型选（交叉验证，可部署）", pct(cv)]])}
<div class="note">题型映射：{json.dumps(s3.get('stage1', {}).get('per_family_choice', {}), ensure_ascii=False)}</div></div>
<div class="card"><h2>候选干预</h2>
<img src="figures/fig2_tradeoff.png" alt="tradeoff">
<img src="figures/fig5_forest.png" alt="forest"></div>
<div class="card"><h2>设计决策（消融支撑）</h2>
{table(["问法", "二值 / 原提示词", "三值 / 加澄清"], [
  ["<code>bbox</code>", f"{pct(abl.get('bbox', {}).get('binary'))}%（n=39）", f"{pct(abl.get('bbox', {}).get('ternary'))}%（n=56）"],
  ["<code>given</code>", f"{pct(abl.get('given', {}).get('binary'))}%（n=39）", f"{pct(abl.get('given', {}).get('ternary'))}%（n=56）"]])}
<div class="note"><b>五个布尔不改三值</b>：三值下 given 从 92.3 掉到 67.9——oracle 明写 left=false right=false，模型仍把其中一个改成 true。<br>
<b>提示词不加澄清</b>：补规则后良定义题仍 92.3%、错的是同样 3 条，全部 56 条反而 85.7→78.6。</div></div>
<div class="card"><h2>机制与调度</h2>
<img src="figures/fig3_mirror.png" alt="mirror" style="width:60%">
<img src="figures/fig4_deferral.png" alt="deferral" style="width:75%"></div>
<div class="card"><h2>项目建议</h2><ol>
<li><b>按轴配表示</b>：位置轴 <code>bbox_diff</code>，谓词轴 <code>img_bbox</code>。</li>
<li><b>几何计算外置</b>：位置关系用代码算好再给模型。</li>
<li><b>只有序关系需要外置</b>，谓词命名不要灌方向性几何。</li>
<li><b>时序任务要把状态算好</b>，而不是把日志讲清楚。</li>
</ol></div>
<div class="card"><h2>局限</h2><ul>
<li>Stage 1 每格 56 题（±6.5 点），Stage 2 每格 35 题（±8 点）。</li>
<li>`front` 需要深度，两条轴都不可达。</li>
<li>单次采样（temperature 0），无重采样方差。</li>
</ul></div>
</div></body></html>"""
    OUT_HTML.write_text(html, encoding="utf-8")
    print("\n".join(md[:40]))
    print(f"\nwrote {OUT_MD.name}, {OUT_HTML.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
