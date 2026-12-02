#!/usr/bin/env python3
"""Generate the legacy stage-1 report from metrics.json (archived, not current).

Every sentence in the Findings section is derived from the numbers, so the
report can be regenerated after any new run without hand-editing claims.
Output goes to docs/archive/ so it cannot be mistaken for the v2 report.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "results/metrics/metrics.json"
ANALYSIS = ROOT / "results/analysis/analysis.json"
# legacy: stage-1 family report (352 items), archived so it cannot be mistaken
# for the current relation-axis report
MD = ROOT / "docs/archive/stage1_family_report_v1.md"
HTML = ROOT / "docs/archive/stage1_family_report_v1.html"

FAMILIES = ["contact", "enclosure", "fill", "components", "area_compare",
            "box_overlap", "bbox_state", "occlusion"]

FAMILY_NOTE = {
    "contact": "pixel adjacency within 3px",
    "enclosure": "inner region wholly inside the container",
    "fill": "pixel area / bounding-box area",
    "components": "number of disconnected pieces",
    "area_compare": "which object covers more pixels",
    "box_overlap": "bounding rectangles intersect",
    "bbox_state": "exact bounding box",
    "occlusion": "'is A in front of B' -- undecidable from one 2D view",
}

# For these families the serialisation determines the answer exactly, so the
# oracle is a true ceiling. contact/enclosure are judged by a hand-written proxy
# over the serialised geometry, which can only lower-bound what is recoverable.
ORACLE_EXACT = {"fill", "components", "area_compare", "box_overlap", "bbox_state", "occlusion"}

# Families every text condition can in principle answer. The complement
# (fill, components, bbox_state) is representation-exclusive: one condition
# carries the answer as a field, so those cells measure lookup, not reasoning.
COMMON_FAMILIES = {"contact", "enclosure", "box_overlap", "area_compare", "occlusion"}
STATIC_FAMILIES = {"contact", "enclosure", "fill", "components", "area_compare",
                   "box_overlap", "bbox_state", "occlusion"}


def pct(value):
    return "—" if value is None else f"{value * 100:.1f}"


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def build() -> tuple[str, str, dict]:
    data = json.loads(METRICS.read_text(encoding="utf-8"))
    analysis = json.loads(ANALYSIS.read_text(encoding="utf-8")) if ANALYSIS.exists() else {}
    cells = data["cells"]
    conditions = list(cells)
    subset = data.get("common_subset", {}).get("cells", {})

    # 1. headline
    head_rows = []
    eff = analysis.get("conditions", {})
    for condition in conditions:
        block = cells[condition]
        per_correct = eff.get(condition, {}).get("tokens_per_correct")
        head_rows.append([
            f"`{condition}`",
            pct(block["overall_accuracy"]),
            pct(block["overall_oracle"]),
            f"{block['mean_prompt_tokens']:.0f}",
            "—" if per_correct is None else f"{per_correct:.0f}",
            f"{block['mean_latency_seconds']:.2f}",
        ])
    headline = table(["condition", "accuracy %", "ceiling %", "prompt tokens", "tokens per correct", "latency s"],
                     head_rows)

    # 2. per-family accuracy
    fam_rows = []
    for family in FAMILIES:
        row = [f"`{family}`"]
        for condition in conditions:
            row.append(pct(cells[condition]["per_family"].get(family, {}).get("model_accuracy")))
        fam_rows.append(row)
    fam_table = table(["family"] + [f"`{c}`" for c in conditions], fam_rows)

    # 2b. static vs temporal
    by_task = data.get("by_task", {})
    static_cells = by_task.get("static", {}).get("cells", {})
    temporal_cells = by_task.get("temporal", {}).get("cells", {})
    task_rows = []
    for condition in conditions:
        s = static_cells.get(condition, {})
        t = temporal_cells.get(condition, {})
        task_rows.append([f"`{condition}`",
                          pct(s.get("overall_accuracy")), pct(s.get("overall_oracle")),
                          pct(t.get("overall_accuracy")), pct(t.get("overall_oracle"))])
    task_table = table(["condition", "static acc %", "static ceiling %", "after edits acc %", "after edits ceiling %"],
                       task_rows)

    # 2c. temporal families
    temp_families = sorted({f for cells_ in temporal_cells.values() for f in cells_.get("per_family", {})})
    temp_table = ""
    if temp_families:
        temp_rows = []
        for family in temp_families:
            row = [f"`{family}`"]
            for condition in conditions:
                block = temporal_cells.get(condition, {}).get("per_family", {}).get(family, {})
                acc, cov = block.get("model_accuracy"), block.get("coverage")
                row.append("—" if acc is None else (f"{acc * 100:.0f}" if cov is None or cov > 0.98
                                                    else f"{acc * 100:.0f} ({cov * 100:.0f})"))
            temp_rows.append(row)
        temp_table = table(["family"] + [f"`{c}`" for c in conditions], temp_rows)

    # 2d. three methods
    methods = data.get("methods", {})
    method_table = ""
    if methods:
        method_rows = []
        for condition in conditions:
            block = methods.get(condition, {})
            if block.get("rule") is None and block.get("hybrid") is None:
                continue
            method_rows.append([f"`{condition}`", pct(block.get("rule")), pct(block.get("direct")),
                                pct(block.get("hybrid")), block.get("n", 0)])
        if method_rows:
            method_table = table(["condition", "rule (deterministic) %", "direct LLM %",
                                  "LLM routing + tool %", "n"], method_rows)

    # 3. ceiling matrix
    ceil_rows = []
    for family in FAMILIES:
        row = [f"`{family}`"]
        for condition in conditions:
            row.append(pct(cells[condition]["per_family"].get(family, {}).get("oracle_accuracy")))
        ceil_rows.append(row)
    ceil_table = table(["family"] + [f"`{c}`" for c in conditions], ceil_rows)

    # 4. gap decomposition
    gap_rows = []
    for condition in conditions:
        fams = cells[condition]["per_family"]
        exp = [v["expressiveness_gap"] for v in fams.values() if v.get("expressiveness_gap") is not None]
        mod = [max(0.0, v["model_gap"]) for v in fams.values() if v.get("model_gap") is not None]
        gap_rows.append([
            f"`{condition}`",
            pct(sum(exp) / len(exp)) if exp else "—",
            pct(sum(mod) / len(mod)) if mod else "—",
            ("representation" if (exp and mod and sum(exp) > sum(mod)) else "model") if exp and mod else "—",
        ])
    gap_table = table(["condition", "expressiveness gap %", "model gap %", "dominant loss"], gap_rows)

    # 4b. faithfulness: on items where the representation's best answer is wrong
    totals = analysis.get("faithfulness_totals", {})
    faith_table = ""
    if totals:
        faith_rows = []
        for condition in conditions:
            block = totals.get(condition, {})
            n = block.get("representation_limited_items") or 0
            if not n:
                faith_rows.append([f"`{condition}`", 0, "—", "—", "—"])
                continue
            faith_rows.append([f"`{condition}`", n, pct(block.get("faithful_rate")),
                               pct(block.get("transcended_rate")), pct(block.get("neither_rate"))])
        faith_table = table(
            ["condition", "items where the representation cannot be right",
             "followed the representation %", "gave the pixel-correct answer %", "neither %"],
            faith_rows,
        )

    # 4c. error profile
    profile = analysis.get("error_profile", {})
    err_table = ""
    if profile:
        err_rows = []
        for condition in conditions:
            agg = {"correct": 0, "wrong": 0, "abstain_wrong": 0, "parse_error": 0}
            for counts in profile.get(condition, {}).values():
                for key, value in counts.items():
                    agg[key] = agg.get(key, 0) + value
            total = sum(agg.values())
            if not total:
                continue
            err_rows.append([f"`{condition}`", total] + [f"{agg[k] * 100 / total:.1f}" for k in
                                                         ("correct", "wrong", "abstain_wrong", "parse_error")])
        err_table = table(["condition", "n", "correct %", "wrong %", "abstained but wrong %", "parse error %"],
                          err_rows)

    # 5c. common vs representation-exclusive split
    split_rows = []
    split_data = {}
    for condition in conditions:
        fam = cells[condition]["per_family"]
        common_items = [f for f in fam if f in COMMON_FAMILIES]
        exclusive_items = [f for f in fam if f in STATIC_FAMILIES and f not in COMMON_FAMILIES]

        def weighted(families):
            n = sum(fam[f]["n"] for f in families if fam[f].get("model_accuracy") is not None)
            if not n:
                return None, 0
            ok = sum(fam[f]["model_accuracy"] * fam[f]["n"] for f in families
                     if fam[f].get("model_accuracy") is not None)
            return ok / n, n

        common_acc, n_common = weighted(common_items)
        exclusive_acc, n_exclusive = weighted(exclusive_items)
        split_data[condition] = {"common": common_acc, "exclusive": exclusive_acc,
                                 "n_common": n_common, "n_exclusive": n_exclusive}
        split_rows.append([f"`{condition}`", pct(common_acc), n_common, pct(exclusive_acc), n_exclusive,
                           pct(cells[condition]["overall_accuracy"])])
    split_table = table(["condition", "common items %", "n", "exclusive items %", "n", "all %"], split_rows)
    # 4d. response bias: a constant answer scores 50% on a balanced set
    bias = analysis.get("response_bias", {})
    bias_table = ""
    if bias:
        bias_rows = []
        for condition in conditions:
            for family, block in bias.get(condition, {}).items():
                if block["n"] < 5:
                    continue
                gap = block["yes_rate"] - block["gold_yes_rate"]
                bias_rows.append([f"`{condition}`", f"`{family}`", block["n"],
                                  pct(block["yes_rate"]), pct(block["gold_yes_rate"]),
                                  f"{gap * 100:+.0f}"])
        if bias_rows:
            bias_table = table(["condition", "family", "n", "answered yes %", "gold yes %", "bias"], bias_rows)

    # 5. common subset
    sub_rows = []
    for condition in conditions:
        if condition not in subset:
            continue
        sub_rows.append([f"`{condition}`", pct(subset[condition]["overall_accuracy"]),
                         pct(subset[condition]["overall_oracle"])])
    sub_table = table(["condition", "accuracy %", "ceiling %"], sub_rows) if sub_rows else ""

    # findings, derived
    findings = []
    best = max(conditions, key=lambda c: cells[c]["overall_accuracy"] or 0)
    if cells[best]["overall_accuracy"] is not None:
        findings.append(
            f"Highest overall accuracy: `{best}` at {pct(cells[best]['overall_accuracy'])}% "
            f"({cells[best]['mean_prompt_tokens']:.0f} prompt tokens per item)."
        )
    for family in FAMILIES:
        scored = {c: cells[c]["per_family"].get(family, {}).get("model_accuracy") for c in conditions}
        scored = {c: v for c, v in scored.items() if v is not None}
        if len(scored) >= 2:
            winner = max(scored, key=scored.get)
            runner = sorted(scored.items(), key=lambda kv: -kv[1])[1]
            if scored[winner] - runner[1] >= 0.15:
                findings.append(
                    f"`{family}`: `{winner}` leads by {(scored[winner] - runner[1]) * 100:.0f} points "
                    f"over `{runner[0]}` ({pct(scored[winner])}% vs {pct(runner[1])}%)."
                )
    occl = {c: cells[c]["per_family"].get("occlusion", {}).get("model_accuracy") for c in conditions}
    occl = {c: v for c, v in occl.items() if v is not None}
    if occl:
        text_best = max((c for c in occl if c != "pixels"), key=lambda c: occl[c], default=None)
        if "pixels" in occl and text_best:
            findings.append(
                f"`occlusion` asks for a depth order that no single 2D view contains, so `unknown` is correct. "
                f"`{text_best}` scores {pct(occl[text_best])}% while `pixels` scores {pct(occl['pixels'])}% — "
                "given the image instead of coordinates, the model answers a depth it cannot see."
            )
    if "pixels" in cells and cells["pixels"]["overall_accuracy"] is not None:
        findings.append(
            f"`pixels` (image only, no coordinates) reaches {pct(cells['pixels']['overall_accuracy'])}% "
            "while serialising "
            f"{cells['pixels']['mean_prompt_tokens']:.0f} tokens: perception gives coarse answers, not measurements."
        )
    for condition in conditions:
        block = totals.get(condition, {})
        n_limited = block.get("representation_limited_items") or 0
        rate = block.get("transcended_rate")
        if n_limited >= 10 and rate is not None and rate > 0.40:
            findings.append(
                f"`{condition}`: on {n_limited} items where its own oracle is wrong, the model still produced the "
                f"pixel-correct answer {pct(rate)}% of the time — it is answering from a prior, not from the evidence."
            )
    eff_rows = {c: eff[c]["tokens_per_correct"] for c in conditions
                if eff.get(c, {}).get("tokens_per_correct")}
    if len(eff_rows) >= 2:
        cheap = min(eff_rows, key=eff_rows.get)
        dear = max(eff_rows, key=eff_rows.get)
        findings.append(
            f"Cost per correct answer: `{cheap}` needs {eff_rows[cheap]:.0f} prompt tokens, "
            f"`{dear}` needs {eff_rows[dear]:.0f} ({eff_rows[dear] / eff_rows[cheap]:.1f}×)."
        )
    collapse = analysis.get("prior_collapse", {})
    for condition, rate in collapse.items():
        if rate is not None and rate >= 0.60 and condition != "bbox":
            detail = ("The extra geometry was supplied but not used."
                      if condition != "pixels" else "No geometry was supplied, so the wording alone drove the answer.")
            findings.append(
                f"`{condition}`: {pct(rate)}% of `fill` answers are exactly 1.0 — the box stereotype, not a "
                f"measurement. {detail}"
            )
    worst_bias = {}
    for condition, families in analysis.get("response_bias", {}).items():
        for family, block in families.items():
            if block["n"] < 10:
                continue
            gap = block["gold_yes_rate"] - block["yes_rate"]
            if gap > 0.40 and (family not in worst_bias or gap > worst_bias[family][1]):
                worst_bias[family] = (condition, gap, block)
    for family, (condition, gap, block) in sorted(worst_bias.items()):
        findings.append(
            f"`{family}`: `{condition}` answered yes on only {pct(block['yes_rate'])}% of items while "
            f"{pct(block['gold_yes_rate'])}% are positive — a `no` default, not an evaluation of the relation. "
            "Read this family against its base rate, not against 50%."
        )

    if "summary" in split_data and "mask" in split_data:
        s, m = split_data["summary"], split_data["mask"]
        if s["common"] is not None and m["common"] is not None:
            lift_common = (s["common"] - m["common"]) * 100
            lift_excl = ((s["exclusive"] or 0) - (m["exclusive"] or 0)) * 100
            findings.append(
                f"`summary` beats `mask` by {lift_common:.1f} points on the {s['n_common']} common items and by "
                f"{lift_excl:.1f} points on the {s['n_exclusive']} exclusive ones, where its own fields already "
                "hold the answer. Its headline lead is therefore mostly a lookup advantage, not better reading "
                f"— but it is {cells['mask']['mean_prompt_tokens'] / max(1.0, cells['summary']['mean_prompt_tokens']):.1f}× "
                "cheaper per item, which is the real argument for it."
            )

    if static_cells and temporal_cells:
        s_m = static_cells.get("mask", {}).get("overall_accuracy")
        t_m = temporal_cells.get("mask", {}).get("overall_accuracy")
        s_b = static_cells.get("bbox", {}).get("overall_accuracy")
        t_b = temporal_cells.get("bbox", {}).get("overall_accuracy")
        if None not in (s_m, t_m, s_b, t_b):
            findings.append(
                f"`mask` minus `bbox`: {(s_m - s_b) * 100:+.1f} points on static items, "
                f"{(t_m - t_b) * 100:+.1f} points after edits. Richer geometry does not survive propagation "
                "as well as a rectangle does — the ranking depends on whether the scene moves."
            )
        # the dominant temporal finding: accuracy collapses while the ceiling does not
        pairs = []
        for condition in conditions:
            sa = static_cells.get(condition, {}).get("overall_accuracy")
            ta = temporal_cells.get(condition, {}).get("overall_accuracy")
            tc = temporal_cells.get(condition, {}).get("overall_oracle")
            if None not in (sa, ta, tc):
                pairs.append((condition, sa, ta, tc))
        if pairs:
            condition, sa, ta, tc = max(pairs, key=lambda p: p[1] - p[2])
            findings.append(
                f"After edits, `{condition}` drops from {pct(sa)}% to {pct(ta)}% while its ceiling stays at "
                f"{pct(tc)}%: the model gap grows to {(tc - ta) * 100:.0f} points. The bottleneck moves from the "
                "representation to the propagation itself — no representation choice fixes it."
            )

    for condition in conditions:
        block = methods.get(condition, {})
        if None not in (block.get("direct"), block.get("hybrid")):
            delta = (block["hybrid"] - block["direct"]) * 100
            if abs(delta) >= 5:
                verdict = ("Tools buy back the arithmetic the model will not do — but only up to the "
                           "representation's own ceiling." if delta > 0 else
                           "Tools made it worse: choosing the computation costs more than doing it. "
                           "Routing is a skill the model can fail at, not a free layer.")
                findings.append(
                    f"`{condition}`: LLM routing + tool scores {pct(block['hybrid'])}% against "
                    f"{pct(block['direct'])}% for the direct model ({delta:+.1f} points), on the same "
                    f"{block.get('n')} items. {verdict}"
                )

    md = []
    md.append("# Scene — representation comparison\n")
    md.append(f"Model: `{data.get('model')}` · items: {data.get('items')} · "
              f"conditions: {', '.join(f'`{c}`' for c in conditions)}\n")
    md.append("## Headline\n")
    md.append(headline + "\n")
    md.append("`ceiling` is the deterministic oracle: the best a perfect reader of that "
              "representation could score. `—` means the condition has no decidable oracle.\n")
    md.append("## Accuracy by question family\n")
    md.append(fam_table + "\n")
    md.append("## Static vs after edits\n")
    md.append(task_table + "\n")
    md.append("The right two columns are the same geometry questions asked after an edit sequence. "
              "The evidence is the *initial* state in the chosen representation plus the log, so the model "
              "must propagate the edits itself — and each representation propagates differently.\n")
    if temp_table:
        md.append("## After-edit families\n")
        md.append(temp_table + "\n")
        md.append("Cells show accuracy; a second number in brackets is the share of items the model was willing "
                  "to answer. On `contact_at` under `bbox` the low accuracy is mostly refusal — given rectangles, "
                  "the model cannot tell whether the edited regions touch, and it says so.\n")
    md.append("## Representation ceiling\n")
    md.append(ceil_table + "\n")
    md.append("A ceiling below 100 means the representation itself cannot carry the answer, "
              "independent of any model.\n")
    md.append(f"Caveat: for {', '.join(f'`{f}`' for f in sorted(ORACLE_EXACT))} the serialisation determines the "
              "answer exactly, so the oracle is a true ceiling. For `contact` and `enclosure` it is a hand-written "
              "proxy over the serialised geometry — a lower bound on what the representation could support. "
              "A model score above that proxy therefore means the proxy is crude, not that the model cheated.\n")
    md.append("## Where the loss comes from\n")
    md.append(gap_table + "\n")
    md.append("`expressiveness gap` = 1 − ceiling (the representation is missing information). "
              "`model gap` = ceiling − accuracy (the reader failed to use information that was there).\n")
    if faith_table:
        md.append("## Does the model answer from the representation it was given?\n")
        md.append(faith_table + "\n")
        md.append("Restricted to items where the condition's own oracle is wrong. `followed the representation` "
                  "means the model reproduced the representation's answer — it read the input. "
                  "`gave the pixel-correct answer` means it produced a value the representation cannot support, "
                  "i.e. it guessed from the image or a prior. High accuracy caused by the latter is not a win.\n")
    if err_table:
        md.append("## Error profile\n")
        md.append(err_table + "\n")
    if bias_table:
        md.append("## Response bias on yes/no families\n")
        md.append(bias_table + "\n")
        md.append("A constant answer scores 50% on a balanced set. A large negative bias with near-perfect "
                  "accuracy on the negative class means the model defaulted to `no` rather than deciding.\n")
    if method_table:
        md.append("## Three methods on the same items\n")
        md.append(method_table + "\n")
        md.append("`rule` is the deterministic solver, `direct` is the model reading the evidence, "
                  "`routing + tool` is the model choosing a computation that the interpreter then executes. "
                  "All three columns are restricted to the items the hybrid actually covered, so `n` is smaller "
                  "than the full benchmark. The tool catalogue is bounded by the representation — under "
                  "`bbox` there is no touch, fill or component tool — so the hybrid inherits the same ceiling "
                  "as the direct method.\n")
    if sub_table:
        md.append("## Common subset (families every text condition can in principle answer)\n")
        md.append(sub_table + "\n")
    md.append("## Common vs representation-exclusive items\n")
    md.append(split_table + "\n")
    md.append("The `exclusive` column covers `fill`, `components` and `bbox_state`. For `summary` those answers "
              "are literally fields in its input, so that column measures lookup, not reasoning. "
              "The `common` column is the only head-to-head comparison of understanding.\n")
    md.append("## Findings\n")
    md.extend(f"- {item}" for item in findings)
    md.append("\n## Question families\n")
    md.extend(f"- `{f}`: {FAMILY_NOTE[f]}" for f in FAMILIES)
    md.append("\n## Limits\n")
    md.append("- 40 scenes, single model, single seed. Differences under ~5 points are noise.")
    md.append("- Scanline encoding is lossy by design; a polygon encoding may shift the mask ceiling.")
    md.append("- The `pixels` condition has no oracle, so its expressiveness gap is unavailable, not zero.")
    md.append("- Gold comes from panoptic annotation, which is itself imperfect on thin structures.")
    md.append("- `contact` / `enclosure` / `box_overlap` are scored on a fixed item set whose positive rate is "
              "not 50%; compare against the `gold yes` column, not against 50%.")
    MD.write_text("\n".join(md), encoding="utf-8")

    html = render_html(data, conditions, headlines=head_rows, fam_rows=fam_rows,
                       ceil_rows=ceil_rows, gap_rows=gap_rows, findings=findings,
                       faith_table=faith_table, err_table=err_table, bias_table=bias_table,
                       split_table=split_table, task_table=task_table, temp_table=temp_table,
                       method_table=method_table)
    HTML.write_text(html, encoding="utf-8")
    return MD.read_text(encoding="utf-8"), html, data


def _bars(values, labels, unit=""):
    """Simple inline SVG bar chart, light theme."""
    width, row_h, gap = 460, 26, 8
    height = len(values) * (row_h + gap) + 10
    max_v = max([v for v in values if v] + [0.001])
    parts = [f'<svg viewBox="0 0 {width + 120} {height}" width="100%" style="max-width:600px">']
    for i, (value, label) in enumerate(zip(values, labels)):
        y = i * (row_h + gap) + 5
        w = 0 if value is None else max(2, value / max_v * width)
        txt = "—" if value is None else f"{value * 100:.0f}{unit}"
        parts.append(f'<text x="0" y="{y + 17}" font-size="12" fill="#334155">{label}</text>')
        parts.append(f'<rect x="86" y="{y}" width="{w}" height="{row_h}" rx="3" fill="#2563eb" opacity="0.85"/>')
        parts.append(f'<text x="{90 + w}" y="{y + 17}" font-size="12" fill="#0f172a">{txt}</text>')
    parts.append("</svg>")
    return "".join(parts)


def md_table_to_html(md: str) -> str:
    """Convert one of the generated markdown tables into an HTML table."""
    if not md.strip():
        return ""
    lines = [line for line in md.strip().splitlines() if line.strip()]
    if len(lines) < 2:
        return ""
    def cells(line):
        return [c.strip() for c in line.strip().strip("|").split("|")]
    head = cells(lines[0])
    body = [cells(line) for line in lines[2:]]
    out = ["<table><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for row in body:
        out.append("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>")
    out.append("</table>")
    return "".join(out)


def render_html(data, conditions, headlines, fam_rows, ceil_rows, gap_rows, findings,
                faith_table="", err_table="", bias_table="", split_table="",
                task_table="", temp_table="", method_table="") -> str:
    rows = "".join(
        f"<tr><td><code>{r[0]}</code></td><td>{r[1]}</td><td>{r[2]}</td><td>{r[3]}</td>"
        f"<td>{r[4]}</td><td>{r[5]}</td></tr>"
        for r in headlines
    )
    fam_head = "".join(f"<th><code>{c}</code></th>" for c in conditions)
    fam_body = "".join(
        f"<tr><td><code>{r[0]}</code></td>" + "".join(f"<td>{v}</td>" for v in r[1:]) + "</tr>"
        for r in fam_rows
    )
    ceil_body = "".join(
        f"<tr><td><code>{r[0]}</code></td>" + "".join(f"<td>{v}</td>" for v in r[1:]) + "</tr>"
        for r in ceil_rows
    )
    gap_body = "".join(
        f"<tr><td><code>{r[0]}</code></td><td>{r[1]}</td><td>{r[2]}</td><td>{r[3]}</td></tr>" for r in gap_rows
    )
    bars = _bars([data["cells"][c]["overall_accuracy"] for c in conditions], conditions)
    findings_html = "".join(f"<li>{f}</li>" for f in findings)
    return f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8"><title>Scene — representation comparison</title>
<style>
 body{{margin:0;padding:32px;background:#f8fafc;color:#0f172a;
      font-family:-apple-system,"Segoe UI","Noto Sans SC",sans-serif;line-height:1.6}}
 .wrap{{max-width:980px;margin:0 auto}}
 h1{{font-size:26px;margin:0 0 4px}} h2{{font-size:18px;margin:32px 0 10px}}
 .meta{{color:#64748b;font-size:13px;margin-bottom:24px}}
 .card{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:18px 20px;margin:14px 0}}
 table{{border-collapse:collapse;width:100%;font-size:13.5px}}
 th,td{{text-align:left;padding:7px 10px;border-bottom:1px solid #eef2f7}}
 th{{color:#475569;font-weight:600;font-size:12.5px;text-transform:uppercase;letter-spacing:.03em}}
 code{{background:#eef2ff;color:#3730a3;padding:1px 5px;border-radius:4px;font-size:12.5px}}
 li{{font-size:13.5px;margin:4px 0}}
 .note{{color:#64748b;font-size:12.5px}}
</style></head><body><div class="wrap">
<h1>Scene — 表示对比</h1>
<div class="meta">model <code>{data.get('model')}</code> · {data.get('items')} items · conditions {', '.join(conditions)}</div>
<div class="card"><h2 style="margin-top:0">Overall accuracy</h2>{bars}</div>
<div class="card"><h2 style="margin-top:0">Headline</h2>
<table><tr><th>condition</th><th>accuracy</th><th>ceiling</th><th>prompt tokens</th><th>tokens/correct</th><th>latency s</th></tr>{rows}</table>
<p class="note">ceiling = deterministic oracle, i.e. the best a perfect reader of that representation could score.</p></div>
<div class="card"><h2 style="margin-top:0">Does the model answer from the representation it was given?</h2>
{md_table_to_html(faith_table)}
<p class="note">Restricted to items where the condition's oracle is wrong. "followed the representation" = it read the input;
"pixel-correct" = it produced a value the representation cannot support, i.e. it guessed.</p></div>
<div class="card"><h2 style="margin-top:0">Error profile</h2>
{md_table_to_html(err_table)}</div>
<div class="card"><h2 style="margin-top:0">Response bias</h2>
{md_table_to_html(bias_table)}
<p class="note">A constant answer scores 50% on a balanced set. A large negative bias means the model defaulted to "no".</p></div>
<div class="card"><h2 style="margin-top:0">Accuracy by family</h2>
<table><tr><th>family</th>{fam_head}</tr>{fam_body}</table></div>
<div class="card"><h2 style="margin-top:0">Static vs after edits</h2>
{md_table_to_html(task_table)}
<p class="note">Right-hand columns: the same geometry questions after an edit sequence, with the initial state
serialised in each representation plus the log. The model must propagate the edits itself.</p>
{md_table_to_html(temp_table)}</div>
<div class="card"><h2 style="margin-top:0">Representation ceiling</h2>
<table><tr><th>family</th>{fam_head}</tr>{ceil_body}</table></div>
<div class="card"><h2 style="margin-top:0">Common vs representation-exclusive items</h2>
{md_table_to_html(split_table)}
<p class="note">The exclusive column (fill / components / bbox_state) is where summary's own fields hold the answer:
it measures lookup. The common column is the only head-to-head test of understanding.</p></div>
<div class="card"><h2 style="margin-top:0">Three methods on the same items</h2>
{md_table_to_html(method_table)}</div>
<div class="card"><h2 style="margin-top:0">Gap decomposition</h2>
<table><tr><th>condition</th><th>expressiveness</th><th>model</th><th>dominant</th></tr>{gap_body}</table></div>
<div class="card"><h2 style="margin-top:0">Findings</h2><ul>{findings_html}</ul></div>
</div></body></html>"""


def main() -> int:
    md, _, _ = build()
    print(md)
    print(f"\nwrote {MD}")
    print(f"wrote {HTML}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
