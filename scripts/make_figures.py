#!/usr/bin/env python3
"""Figures for the report. English labels on purpose: the default matplotlib font
has no CJK coverage, and tofu boxes are worse than English."""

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

REL = ROOT / "results/relations"
FIG = ROOT / "results/figures"
INK, MUTED, GRID = "#0f172a", "#64748b", "#e2e8f0"
GAIN, LOSS, BASE, ACCENT = "#0d9488", "#dc2626", "#94a3b8", "#4f46e5"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "font.size": 9,
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
})


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def pick(rows: list[dict]) -> dict[str, dict]:
    return {r["condition"]: r for r in rows}


def fig_decomposition(paired: dict) -> Path:
    """The three stage reading: model computes, model decides, model copies."""
    simple = pick(paired.get("simple", []))
    order = [("bbox", "boxes\n(model subtracts)"), ("bbox_diff", "differences\n(pre-computed)"),
             ("given", "answers\n(pre-computed)")]
    vals = [simple[c]["accuracy"] * 100 for c, _ in order if c in simple]
    los = [simple[c]["ci_low"] * 100 for c, _ in order if c in simple]
    his = [simple[c]["ci_high"] * 100 for c, _ in order if c in simple]
    labels = [lab for c, lab in order if c in simple]

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x = np.arange(len(vals))
    colors = [BASE, ACCENT, GAIN]
    ax.bar(x, vals, color=colors, width=0.55,
           yerr=[np.subtract(vals, los), np.subtract(his, vals)],
           error_kw={"ecolor": INK, "lw": 1, "capsize": 4})
    for i, v in enumerate(vals):
        ax.text(i, his[i] + 2.5, f"{v:.1f}%", ha="center", fontsize=10, color=INK, weight="bold")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 105)
    ax.set_ylabel("all five fields correct (%)")
    ax.set_title("Where the loss sits: subtraction, then judgement, then copying",
                 fontsize=10.5, loc="left", pad=10)
    ax.axhline(12.5, color=MUTED, ls=":", lw=1)
    ax.text(len(vals) - 0.55, 15.5, "chance", color=MUTED, fontsize=8, ha="right")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    path = FIG / "fig1_decomposition.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_tradeoff(paired: dict) -> Path:
    """One plane: predicate accuracy against positional accuracy."""
    sp, si = pick(paired.get("specific", [])), pick(paired.get("simple", []))
    common = [c for c in si if c in sp]
    offsets = {"bbox": (-3.4, 1.6), "summary": (0.9, -2.6), "mask": (-4.2, 0.6),
               "bbox_rel": (1.2, -2.6), "partial": (1.0, 1.2), "img": (1.0, 1.2),
               "crop": (1.0, 1.2), "given": (1.0, 1.2), "bbox_diff": (1.0, 1.2),
               "img_bbox": (-2.2, 3.2), "labels": (1.0, 1.2), "crop_img": (1.0, 1.2)}
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for c in common:
        x, y = sp[c]["accuracy"] * 100, si[c]["accuracy"] * 100
        key = c in ("bbox", "crop", "bbox_diff", "given", "img_bbox")
        color, size = (BASE if c == "bbox" else (ACCENT if key else "#cbd5e1")), (95 if key else 55)
        ax.scatter(x, y, s=size, color=color, edgecolor="white", lw=1, zorder=3)
        dx, dy = offsets.get(c, (1.0, 1.2))
        ax.annotate(c, (x, y), xytext=(x + dx, y + dy), fontsize=8.5 if key else 8,
                    color=INK if key else MUTED, zorder=4)
    ax.set_xlim(left=ax.get_xlim()[0] - 1, right=ax.get_xlim()[1] + 2.5)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("predicate axis: exact hit rate (%)")
    ax.set_ylabel("positional axis: all five correct (%)")
    ax.set_title("No single representation wins both axes", fontsize=10.5, loc="left", pad=10)
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    path = FIG / "fig2_tradeoff.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_mirror() -> Path:
    """Swapping A and B: a comparing reader mirrors, a positional reader repeats.

    Rows are the answer to A->B, columns the answer to B->A. A reader that compares
    must land on the anti-diagonal; landing on the diagonal means it gave the same
    word in both directions, which is what reading absolute position produces.
    """
    items, _ = R.build_items()
    defined = {i["item_id"]: i["defined"] for i in items}
    base = pick_rows("simple__bbox")
    swap = pick_rows("simple__bbox_swap")
    grid = np.zeros((2, 2), dtype=int)
    for item_id, row in base.items():
        other = swap.get(f"{item_id}__swap")
        if not other or not defined.get(item_id, {}).get("x"):
            continue
        grid[int(bool(row["pred"]["left"])), int(bool(other["pred"]["left"]))] += 1
    mirrored = int(grid[0, 1] + grid[1, 0])

    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(grid, cmap="BuPu", vmin=0, vmax=grid.max() * 1.15)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(grid[i, j]), ha="center", va="center", fontsize=14,
                    color="white" if grid[i, j] > grid.max() * 0.6 else INK, weight="bold")
    ax.set_xticks([0, 1], ["says LEFT", "says NOT left"], fontsize=8.5)
    ax.set_yticks([0, 1], ["says LEFT", "says NOT left"], fontsize=8.5)
    ax.set_xlabel("asked B -> A", fontsize=9)
    ax.set_ylabel("asked A -> B", fontsize=9)
    ax.set_title(f"Mirrored (a real comparison): {mirrored} of {grid.sum()}", fontsize=9.5,
                 loc="left", pad=8, color=LOSS)
    fig.colorbar(im, ax=ax, fraction=0.046, shrink=0.8, label="pairs")
    ax.text(0.02, 1.16, "same word in both directions = positional reading", transform=ax.transAxes,
            fontsize=7.5, color=MUTED)
    path = FIG / "fig3_mirror.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_deferral(chk: dict) -> Path:
    """Two populations the model separates without being told the answer.

    It abstains on a large share of pairs (a complementary field pair left false)
    and is wrong on almost all of them. That difference is the whole trigger, so
    plot the two rates rather than a curve that looks linear by construction.
    """
    policy = chk.get("defer_on_abstain") or {}
    if not policy:
        return FIG / "fig4_deferral.png"
    kept = policy["model_accuracy_on_kept"] * 100
    abst = (chk.get("accuracy_when_abstained") or 0) * 100
    after = policy["accuracy_after_defer"] * 100
    share = chk.get("abstain_rate") * 100

    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    bars = ax.bar([0, 1, 2], [kept, abst, after], width=0.55,
                  color=[BASE, LOSS, GAIN])
    labels = [f"answered\n({100 - share:.0f}% of pairs)", f"abstained\n({share:.0f}% of pairs)",
              "after deferring\nabstent pairs"]
    for i, (bar, v) in enumerate(zip(bars, [kept, abst, after])):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2, f"{v:.1f}%", ha="center",
                fontsize=10, weight="bold", color=INK)
    ax.set_xticks([0, 1, 2], labels, fontsize=8.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("all five fields correct (%)")
    ax.set_title("The model knows when it does not know", fontsize=10.5, loc="left", pad=10)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    path = FIG / "fig4_deferral.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_pos4() -> Path:
    """The simplified task: one four-way answer, chance 25%."""
    path = REL / "pos4_summary.json"
    if not path.exists():
        return FIG / "fig6_pos4.png"
    data = json.loads(path.read_text(encoding="utf-8"))
    order = [c for c in ["bbox", "crop", "overlay", "bbox_diff"] if c in data]
    vals = [data[c]["accuracy"] * 100 for c in order]
    fig, ax = plt.subplots(figsize=(5.8, 3.4))
    colors = [BASE if c == "bbox" else (GAIN if c in ("overlay", "bbox_diff") else ACCENT) for c in order]
    bars = ax.bar(range(len(order)), vals, color=colors, width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + 2, f"{v:.1f}%", ha="center", fontsize=10, weight="bold", color=INK)
    ax.set_xticks(range(len(order)), order, fontsize=9)
    ax.axhline(25, color=MUTED, ls=":", lw=1)
    ax.text(len(order) - 0.5, 27, "chance (4-way)", color=MUTED, fontsize=8, ha="right")
    ax.set_ylim(0, 100)
    ax.set_ylabel("exact hit rate (%)")
    ax.set_title("One four-way answer instead of five booleans", fontsize=10.5, loc="left", pad=10)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    out = FIG / "fig6_pos4.png"
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_forest(paired: dict) -> Path:
    tasks = [(t, "predicate axis") for t in ("specific",)] + [("simple", "positional axis")]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), gridspec_kw={"width_ratios": [1, 1]})
    for ax, (task, title) in zip(axes, tasks):
        rows = [r for r in paired.get(task, []) if r["condition"] != "bbox"]
        rows.sort(key=lambda r: r["delta"])
        y = np.arange(len(rows))
        for i, r in enumerate(rows):
            color = GAIN if r["delta"] > 0 else LOSS
            alpha = 1.0 if r["p_holm"] < 0.05 else 0.35
            ax.plot([r["delta_low"] * 100, r["delta_high"] * 100], [i, i], color=color, lw=2, alpha=alpha)
            ax.plot(r["delta"] * 100, i, "o", color=color, ms=6, alpha=alpha)
        ax.axvline(0, color=INK, lw=0.9)
        ax.set_yticks(y, [r["condition"] for r in rows], fontsize=8.5)
        ax.set_xlabel("delta vs `bbox` (points, 95% CI)")
        n_max = max((r["n"] for r in rows), default=0)
        ax.set_title(f"{title}  (n={n_max})", fontsize=10, loc="left", pad=8)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    fig.suptitle("Effect of each representation, Holm-corrected "
                 "(faded = not significant)", fontsize=10.5, x=0.02, ha="left")
    path = FIG / "fig5_forest.png"
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def pick_rows(name: str) -> dict:
    path = REL / f"{name}.jsonl"
    out = {}
    if path.exists():
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            if not row.get("error") and row.get("pred"):
                out[row["item_id"]] = row
    return out


def main() -> int:
    FIG.mkdir(parents=True, exist_ok=True)
    paired = load(REL / "paired.json")
    chk = load(REL / "selfcheck.json")
    made = [fig_decomposition(paired), fig_tradeoff(paired), fig_mirror(),
            fig_deferral(chk), fig_pos4(), fig_forest(paired)]
    for path in made:
        print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
