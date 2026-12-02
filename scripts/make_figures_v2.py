#!/usr/bin/env python3
"""Figures for the v2 report. English labels: the default matplotlib font has no
CJK coverage and tofu boxes are worse than English."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import relation_axes as R  # noqa: E402
from scene.stats import mcnemar_exact, wilson  # noqa: E402

REL = ROOT / "results/relations_v2"
REL_P = ROOT / "results/relations_v2p"
STG = ROOT / "results/stages_v3"
FIG = ROOT / "results/figures"
SIMPLE = ["left", "right", "above", "under", "overlap"]

INK, MUTED, GRID = "#0f172a", "#64748b", "#e2e8f0"
GAIN, LOSS, BASE, ACCENT = "#0d9488", "#dc2626", "#94a3b8", "#4f46e5"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9,
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
})


def rows_of(task: str, condition: str) -> list[dict]:
    base = REL_P if task == "specific" else REL
    path = base / f"{task}__{condition}.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        if not row.get("error") and row.get("pred"):
            out.append(row)
    return out


def joint_rate(condition: str, defined: dict) -> tuple[float, float, float, int]:
    rows = [r for r in rows_of("simple", condition)
            if defined.get(r["item_id"], {}).get("x") and defined.get(r["item_id"], {}).get("y")]
    if not rows:
        return 0, 0, 0, 0
    hit = sum(1 for r in rows if all(bool(r["pred"][f]) == r["gold_simple"][f] for f in SIMPLE))
    lo, hi = wilson(hit, len(rows))
    return hit / len(rows), lo, hi, len(rows)


def fig_decomposition(defined: dict) -> Path:
    order = [("bbox", "boxes\n(model subtracts)"), ("bbox_diff", "differences\n(pre-computed)"),
             ("given", "answers\n(pre-computed)")]
    vals, errs, labels = [], [], []
    for cond, label in order:
        acc, lo, hi, n = joint_rate(cond, defined)
        if not n:
            continue
        vals.append(acc * 100)
        errs.append(((acc - lo) * 100, (hi - acc) * 100))
        labels.append(f"{label}\n(n={n})")
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    x = np.arange(len(vals))
    ax.bar(x, vals, color=[BASE, ACCENT, GAIN][: len(vals)], width=0.55,
           yerr=np.array(errs).T, error_kw={"ecolor": INK, "lw": 1, "capsize": 4})
    for i, v in enumerate(vals):
        ax.text(i, v + errs[i][1] + 2.5, f"{v:.1f}%", ha="center", fontsize=10, weight="bold")
    ax.set_xticks(x, labels, fontsize=8.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("all five fields correct (%)")
    ax.set_title("Where the loss sits: subtraction, then judgement, then copying",
                 fontsize=10.5, loc="left", pad=10)
    line = ax.axhline(12.5, color=MUTED, ls=":", lw=1)
    ax.set_xlim(-0.6, len(vals) - 0.4)
    ax.legend([line], ["chance 12.5%"], loc="upper left", frameon=False,
              fontsize=8, labelcolor=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    path = FIG / "v2_decomposition.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_fields(defined: dict) -> Path:
    """Single field next to the five-field conjunction, for each condition."""
    conditions = ["bbox", "crop", "bbox_diff", "given"]
    labels, singles, joints = [], [], []
    for cond in conditions:
        rows = rows_of("simple", cond)
        if not rows:
            continue
        xs = [r for r in rows if defined.get(r["item_id"], {}).get("x")]
        ys = [r for r in rows if defined.get(r["item_id"], {}).get("y")]
        fx = sum(int(bool(r["pred"]["left"]) == r["gold_simple"]["left"]) for r in xs) / len(xs)
        fy = sum(int(bool(r["pred"]["above"]) == r["gold_simple"]["above"]) for r in ys) / len(ys)
        fo = sum(int(bool(r["pred"]["overlap"]) == r["gold_simple"]["overlap"]) for r in rows) / len(rows)
        acc, _, _, _ = joint_rate(cond, defined)
        labels.append(cond)
        singles.append((fx + fy + fo) / 3 * 100)
        joints.append(acc * 100)
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.bar(x - 0.19, singles, width=0.36, color=BASE, label="average single field")
    ax.bar(x + 0.19, joints, width=0.36, color=ACCENT, label="all five together")
    for i, (a, b) in enumerate(zip(singles, joints)):
        ax.text(i - 0.19, a + 2, f"{a:.0f}", ha="center", fontsize=8, color=INK)
        ax.text(i + 0.19, b + 2, f"{b:.0f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("accuracy (%)")
    ax.set_title("Asking one question instead of five is worth 30-55 points",
                 fontsize=10.5, loc="left", pad=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    path = FIG / "v2_fields.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_predicate() -> Path:
    """The predicate axis, against the constant baseline that the old report missed."""
    rows = rows_of("specific", "img_bbox")
    if not rows:
        return FIG / "v2_predicate.png"
    base_rows = {r["item_id"]: r for r in rows_of("specific", "bbox")}
    shared = [r for r in rows if r["item_id"] in base_rows]
    counts: dict[str, int] = {}
    for r in shared:
        counts[r["gold_specific"]] = counts.get(r["gold_specific"], 0) + 1
    majority = max(counts.values()) / len(shared)

    accs = {}
    for cond, block in (("bbox", base_rows), ("img_bbox", {r["item_id"]: r for r in rows})):
        hit = sum(1 for r in shared if block[r["item_id"]]["pred"]["predicate"] == r["gold_specific"])
        lo, hi = wilson(hit, len(shared))
        accs[cond] = (hit / len(shared) * 100, lo * 100, hi * 100)

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    names = list(accs)
    vals = [accs[c][0] for c in names]
    errs = [[accs[c][0] - accs[c][1] for c in names], [accs[c][2] - accs[c][0] for c in names]]
    ax.bar(range(len(names)), vals, color=[BASE, ACCENT], width=0.5,
           yerr=errs, error_kw={"ecolor": INK, "lw": 1, "capsize": 4})
    for i, v in enumerate(vals):
        ax.text(i, accs[names[i]][2] + 2, f"{v:.1f}%", ha="center", fontsize=10, weight="bold")
    line = ax.axhline(majority * 100, color=LOSS, ls="--", lw=1.2)
    ax.legend([line], [f"constant answer ({majority * 100:.1f}%)"],
              loc="upper left", frameon=False, fontsize=8, labelcolor=LOSS)
    ax.set_xticks(range(len(names)), names)
    ax.set_ylim(0, 60)
    ax.set_ylabel(f"exact match, {len(counts)} predicates (%)")
    ax.set_title("Predicate axis: images add real accuracy over coordinates",
                 fontsize=10.5, loc="left", pad=10)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    path = FIG / "v2_predicate.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_temporal() -> Path:
    path_json = STG / "s2_summary.json"
    if not path_json.exists():
        return FIG / "v2_temporal.png"
    data = json.loads(path_json.read_text(encoding="utf-8"))
    cells = [(k, v) for k, v in data.items() if isinstance(v, dict) and "accuracy" in v]
    if not cells:
        return FIG / "v2_temporal.png"
    labels = [k.replace("__", " / ") for k, _ in cells]
    # 题集 above 占 46%，总体准确率会被常数答案抬高；图和报告统一看宏平均
    vals = [(v.get("macro_acc") or v["accuracy"]) * 100 for _, v in cells]
    changed = [v.get("changed_macro") if v.get("changed_macro") is not None else v.get("changed_acc")
               for _, v in cells]
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    x = np.arange(len(cells))
    ax.bar(x, vals, color=BASE, width=0.6, label="overall (macro over 4 classes)")
    for i, c in enumerate(changed):
        if c is not None:
            ax.plot([i, i], [vals[i], c * 100], color=ACCENT, lw=2)
            ax.plot(i, c * 100, "o", color=ACCENT, ms=5)
    ax.plot([], [], "o-", color=ACCENT, label="items the edits actually changed (macro)")
    chance = ax.axhline(25, color=LOSS, ls="--", lw=1.0)
    ax.set_xticks(x, labels, rotation=40, ha="right", fontsize=7.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("accuracy (%)")
    ax.set_title("Temporal axis: on changed items the log leaves the model at chance (25%)",
                 fontsize=10.5, loc="left", pad=10)
    ax.legend([ax.containers[0], ax.lines[0], chance],
              ["overall (macro over 4 classes)", "items the edits actually changed (macro)",
               "chance (4 classes)"], frameon=False, fontsize=7.5, loc="upper right")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    out = FIG / "v2_temporal.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    items, _ = R.build_items()
    defined = {i["item_id"]: i["defined"] for i in items}
    made = [fig_decomposition(defined), fig_fields(defined), fig_predicate(), fig_temporal()]
    for p in made:
        print("wrote", p.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
