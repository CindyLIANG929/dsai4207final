#!/usr/bin/env python3
"""Render stage-1 tables: relation triples, representations, and the coordinate-only ceiling."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import stage1  # noqa: E402

SRC = ROOT / "results/stage1/summary.json"
COORD = ROOT / "results/stage1/coord_only.json"
OUT_MD = ROOT / "results/stage1/report.md"
OUT_HTML = ROOT / "results/stage1/report.html"

TEXT = ["bbox", "mask", "summary"]
IMAGE = ["bbox_img", "mask_img", "summary_img"]
CONTROL = ["labels"]
METHODS = ["rule", "direct", "hybrid"]


def pct(value):
    return "—" if value is None else f"{value * 100:.1f}"


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def html_table(headers, rows):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def main() -> int:
    data = json.loads(SRC.read_text(encoding="utf-8"))
    table = data["table"]
    coord = json.loads(COORD.read_text(encoding="utf-8")) if COORD.exists() else None

    def cell(method, condition, task):
        return table.get(f"{method}|{condition}|{task}")

    coarse_rows = []
    for condition in TEXT + IMAGE:
        row = [f"`{condition}`"]
        for method in METHODS:
            block = cell(method, condition, "coarse")
            row.append("—" if not block else f"{pct(block['exact'])} (n={block['n']})")
        coarse_rows.append(row)

    fine_rows = []
    for condition in TEXT + IMAGE:
        for method in METHODS:
            block = cell(method, condition, "fine")
            if not block:
                continue
            fine_rows.append([f"`{condition}`", f"`{method}`", pct(block["exact"]), pct(block["too_general"]),
                              pct(block["too_specific"]), pct(block["wrong"]), pct(block["unknown"])])

    control_rows = []
    for condition in CONTROL:
        for task in ("coarse", "fine"):
            block = cell("direct", condition, task)
            if block:
                control_rows.append([f"`{condition}` only", f"`{task}`", pct(block["exact"]), block["n"]])

    # positional vs semantic, scored as two separate axes on the fine items
    fine_rows_raw = []
    for path in sorted((ROOT / "results/stage1").glob("fine__*.jsonl")):
        fine_rows_raw.extend(json.loads(line) for line in path.open(encoding="utf-8") if line.strip())
    axis = stage1.two_axis(fine_rows_raw) if fine_rows_raw else {}
    axis_rows = []
    for key in sorted(axis):
        b = axis[key]
        method, condition = key.split("|")
        if method == "hybrid" and condition not in TEXT:
            continue
        axis_rows.append([f"`{condition}`", f"`{method}`", pct(b["positional"]), pct(b["semantic"]),
                          pct(b["both"]), pct(b["positional_only"]), pct(b["semantic_only"]),
                          pct(b["neither"])])

    semantic_rows = []
    for condition in TEXT + IMAGE:
        for method in METHODS:
            block = cell(method, condition, "semantic")
            if block:
                semantic_rows.append([f"`{condition}`", f"`{method}`", pct(block["exact"]),
                                      pct(block["wrong"]), pct(block["unknown"]), block["n"]])

    sem_bbox = cell("direct", "bbox", "semantic")
    sem_finding = None
    if sem_bbox:
        sem_finding = (
            f"On the semantic task asked on its own (eight action classes, chance 12.5%), the LLM reaches "
            f"{pct(sem_bbox['exact'])}% and declines {pct(sem_bbox['unknown'])}% of the time, while the rule "
            "answers `unknown` on every item. Geometry can carry the layout axis and carries none of the "
            "semantic axis — not badly, but not at all."
        )

    coord_rows = []
    if coord:
        coord_rows.append(["coordinate-only kNN, full pool", coord["n"], pct(coord["accuracy"]),
                           f"{pct(coord['per_class'].get('on', {}).get('n', 0) / coord['n'])}"])
        balanced = cell("rule", "bbox", "coarse")
        if balanced:
            coord_rows.append(["same kNN, class-balanced sample", balanced["n"], pct(balanced["exact"]), "—"])

    findings = []
    if sem_finding:
        findings.append(sem_finding)
    if coord:
        pc = coord["per_class"]
        errs = {c: v["n"] * (1 - v["accuracy"]) for c, v in pc.items()}
        majority = pc.get("on", {}).get("n", 0) / coord["n"]
        findings.append(
            f"Coordinates alone, fitted properly (kNN over ten normalised geometric features, "
            f"leave-one-scene-out), reach {pct(coord['accuracy'])}% on all {coord['n']} relations. "
            f"Always answering `on` gets {pct(majority)}%, so geometry buys "
            f"{(coord['accuracy'] - majority) * 100:+.1f} points over the majority class — real, but far "
            "from solving the task."
        )
        findings.append(
            f"Missing depth explains at most {(errs.get('front', 0) / coord['n']) * 100:.1f} points: "
            f"`in front of` accounts for {int(errs.get('front', 0))} of the {int(sum(errs.values()))} errors "
            f"({errs.get('front', 0) / sum(errs.values()) * 100:.0f}%). The rest comes from the labels "
            "themselves — `on` encodes support, `beside` encodes intent, and neither is a predicate over "
            "two rectangles."
        )
    rule_coarse = cell("rule", "bbox", "coarse")
    direct_coarse = cell("direct", "bbox", "coarse")
    if rule_coarse and direct_coarse:
        findings.append(
            f"On the class-balanced sample the fitted coordinate reader scores {pct(rule_coarse['exact'])}% "
            f"and the LLM {pct(direct_coarse['exact'])}% — within noise of each other. The earlier 29% was a bad "
            "hand-written rule, not a limit of coordinates; the limit only shows up once the majority class is "
            "balanced away."
        )
    rule_fine = cell("rule", "bbox", "fine")
    if rule_fine:
        errors = rule_fine["too_general"] + rule_fine["too_specific"] + rule_fine["wrong"]
        if errors:
            findings.append(
                f"`rule` fine errors: {rule_fine['too_general'] / errors * 100:.0f}% too general, "
                f"{rule_fine['too_specific'] / errors * 100:.0f}% too specific, "
                f"{rule_fine['wrong'] / errors * 100:.0f}% the wrong relation. This is the split that decides "
                "whether 'knows layout, not detail' is the right description."
            )
    control_coarse = cell("direct", "labels", "coarse")
    control_fine = cell("direct", "labels", "fine")
    geo_fine = cell("direct", "bbox", "fine")
    if control_coarse and control_fine and geo_fine:
        findings.append(
            f"Labels alone, no coordinates, reach {pct(control_coarse['exact'])}% coarse and "
            f"{pct(control_fine['exact'])}% fine, against {pct(geo_fine['exact'])}% fine with `bbox`. On this "
            "task the category pair already predicts the predicate, so any representation comparison has to "
            "anonymise the labels first."
        )
    for condition in IMAGE:
        text_only = cell("direct", condition.replace("_img", ""), "fine")
        with_image = cell("direct", condition, "fine")
        if text_only and with_image:
            findings.append(
                f"Adding the image to `{condition.replace('_img', '')}` moves fine accuracy "
                f"{pct(text_only['exact'])}% -> {pct(with_image['exact'])}% "
                f"({(with_image['exact'] - text_only['exact']) * 100:+.1f} points)."
            )

    rule_axis = axis.get("rule|bbox")
    direct_axis = axis.get("direct|bbox")
    if rule_axis and direct_axis:
        findings.insert(0,
            f"Split into two axes, the rule scores {pct(rule_axis['positional'])}% positional and "
            f"{pct(rule_axis['semantic'])}% semantic; the LLM scores {pct(direct_axis['positional'])}% and "
            f"{pct(direct_axis['semantic'])}%. The rule is not worse at layout — it is slightly better — and its "
            "entire deficit is the semantic axis, which an eight-word vocabulary cannot express."
        )

    text_vals = [cell("direct", c, "coarse") for c in TEXT]
    img_vals = [cell("direct", c, "coarse") for c in IMAGE]
    if all(text_vals) and all(img_vals):
        text_spread = (max(v["exact"] for v in text_vals) - min(v["exact"] for v in text_vals)) * 100
        img_spread = (max(v["exact"] for v in img_vals) - min(v["exact"] for v in img_vals)) * 100
        findings.append(
            f"Spread across the three representations: {text_spread:.1f} points without the image, "
            f"{img_spread:.1f} points with it. Once appearance is visible the text representation stops "
            "mattering — which is why adding the image dimension is a different experiment, not a bigger one."
        )

    md = ["# Stage 1 — relation triples", "",
          f"400 PSG scenes · {data['n_rows']} scored rows · representations × methods × granularity", ""]
    md += ["## Coarse task (8-way layout)", "", md_table(["representation"] + METHODS, coarse_rows), "",
           "`other` is the correct class for every action relation; a coordinate rule can only reach it by "
           "falling through, which is why it is never predicted on purpose.", ""]
    md += ["## Fine task (56 PSG predicates)", "",
           md_table(["representation", "method", "exact %", "too general %", "too specific %", "wrong %", "unknown %"],
                    fine_rows), "",
           "`too general` = same coarse class, less specific (gold `sitting on`, pred `on`). "
           "`wrong` = a different coarse class.", ""]
    md += ["## Control — labels only, no geometry", "", md_table(["condition", "task", "exact %", "n"], control_rows), ""]
    if axis_rows:
        md += ["## Two axes on the same fine items", "",
               md_table(["representation", "method", "positional %", "semantic %", "both %",
                         "position only %", "semantic only %", "neither %"], axis_rows), "",
               "`positional` = the predicted predicate falls in the same coarse class as the gold; "
               "`semantic` = the predicted predicate carries the same action/posture as the gold. "
               "A rule with an eight-word vocabulary can win the first and cannot score on the second.", ""]
    if semantic_rows:
        md += ["## Semantic task (47 actions, asked separately)", "",
               md_table(["representation", "method", "exact %", "wrong %", "unknown %", "n"], semantic_rows), "",
               "Only relations that carry an action are asked here, so `unknown` is never correct.", ""]
    if coord_rows:
        md += ["## Coordinate-only ceiling", "", md_table(["reader", "n", "exact %", "majority class %"], coord_rows), ""]
        md += ["Per class, on the full pool:", "",
               md_table(["class", "n", "coordinate-only accuracy %"],
                        [[f"`{c}`", v["n"], pct(v["accuracy"])] for c, v in coord["per_class"].items()]), ""]
    md += ["## Findings", ""] + [f"- {f}" for f in findings] + [""]
    md += ["## Limits", "",
           "- 56 coarse and 56 fine items per cell; per-predicate claims are not supported.",
           "- The kNN baseline is fitted on the same 400 scenes it is evaluated on (leave-one-scene-out), so it "
           "is an optimistic estimate of a coordinate-only reader, not a lower bound.",
           "- `in front of` cannot be produced by 2D geometry, so that class is unreachable for any coordinate "
           "method by construction.", ""]
    OUT_MD.write_text("\n".join(md), encoding="utf-8")

    OUT_HTML.write_text(f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Stage 1 — relation triples</title><style>
body{{margin:0;padding:32px;background:#f8fafc;color:#0f172a;font-family:-apple-system,"Segoe UI",sans-serif;line-height:1.6}}
.wrap{{max-width:1000px;margin:0 auto}} h1{{font-size:24px;margin:0 0 4px}} h2{{font-size:17px;margin:0 0 8px}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:18px 20px;margin:14px 0}}
table{{border-collapse:collapse;width:100%;font-size:13.5px}} th,td{{text-align:left;padding:7px 10px;border-bottom:1px solid #eef2f7}}
th{{color:#475569;font-size:12.5px;text-transform:uppercase;letter-spacing:.03em}}
.meta{{color:#64748b;font-size:13px}} li{{font-size:13.5px;margin-bottom:6px}}
</style></head><body><div class="wrap">
<h1>Stage 1 — relation triples</h1><div class="meta">400 PSG scenes · {data['n_rows']} rows · qwen3.5:9b</div>
<div class="card"><h2>Coarse task (8-way layout)</h2>{html_table(["representation"] + METHODS, coarse_rows)}</div>
<div class="card"><h2>Fine task (56 predicates)</h2>{html_table(["representation", "method", "exact %", "too general %", "too specific %", "wrong %", "unknown %"], fine_rows)}</div>
<div class="card"><h2>Control — labels only</h2>{html_table(["condition", "task", "exact %", "n"], control_rows)}</div>
<div class="card"><h2>Coordinate-only ceiling</h2>{html_table(["reader", "n", "exact %", "majority class %"], coord_rows)}</div>
<div class="card"><h2>Findings</h2><ul>{''.join(f'<li>{f}</li>' for f in findings)}</ul></div>
</div></body></html>""", encoding="utf-8")
    print("\n".join(md))
    print(f"\nwrote {OUT_MD.name}, {OUT_HTML.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
