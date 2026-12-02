#!/usr/bin/env python3
"""One report for the three stages.

    python scripts/make_stages_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S1 = ROOT / "results/stage1"
S2 = ROOT / "results/stage2"
S3 = ROOT / "results/stage3"
SIDE = ROOT / "results/side/summary.json"
# legacy: v1 numbers (duplicate temporal items, broken mask scaling)
OUT_MD = ROOT / "docs/archive/stages_report_v1.md"
OUT_HTML = ROOT / "docs/archive/stages_report_v1.html"

CONDITIONS = ["bbox", "mask", "summary"]


def pct(v):
    return "—" if v is None else f"{v * 100:.1f}"


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def html_table(headers, rows):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def main() -> int:
    sections, findings = [], []

    # ---------------- stage 1 ----------------
    s1 = json.loads((S1 / "summary.json").read_text(encoding="utf-8")) if (S1 / "summary.json").exists() else {}
    rows = []
    for condition in CONDITIONS:
        for method in ("rule", "direct", "hint"):
            block = s1.get(f"{condition}__{method}")
            if not block:
                continue
            rows.append([f"`{condition}`", f"`{method}`", block["n"], pct(block["exact"]),
                         pct(block["family"]), pct(block["layout"])])
    sections.append(("Stage 1 — static relations, PSG vocabulary", [
        md_table(["representation", "method", "n", "exact %", "family %", "layout %"], rows) if rows else "not run",
        "",
        "54 relations sampled balanced over PSG's seven published families (8 each, 6 for sports). "
        "The model picks one of 56 predicates; chance is 1.8% exact, ~14% family, 33% layout. "
        "`rule` can only emit the generic word for its layout.",
    ]))

    d_bbox = s1.get("bbox__direct")
    h_bbox = s1.get("bbox__hint")
    m_mask = s1.get("mask__direct")
    if d_bbox and m_mask:
        findings.append(
            f"With the full vocabulary, `mask` reaches {pct(m_mask['layout'])}% on layout and "
            f"{pct(m_mask['exact'])}% exact, against {pct(d_bbox['layout'])}% / {pct(d_bbox['exact'])}% for "
            "`bbox`. Under the three-class prompt the same items had mask *behind* bbox — the collapsed "
            "label set was hiding the representation effect."
        )
    if d_bbox and h_bbox:
        findings.append(
            f"Hint versus direct, same evidence: {pct(d_bbox['layout'])}% -> {pct(h_bbox['layout'])}% layout, "
            f"{pct(d_bbox['exact'])}% -> {pct(h_bbox['exact'])}% exact. A hint into a 56-word space "
            "narrows the model toward the rule's four-word vocabulary."
        )
    rule_bbox = s1.get("bbox__rule")
    if rule_bbox:
        findings.append(
            f"The coordinate rule scores {pct(rule_bbox['exact'])}% exact and {pct(rule_bbox['family'])}% "
            f"family but {pct(rule_bbox['layout'])}% layout: it is a layout reader, and the vocabulary "
            "makes that visible instead of hiding it behind a collapsed label."
        )

    # ---------------- stage 2 ----------------
    s2_files = sorted(S2.glob("summary__*.json")) if S2.exists() else []
    s2_rows = []
    for path in s2_files:
        regime = path.stem.replace("summary__", "")
        block = json.loads(path.read_text(encoding="utf-8"))
        for key, value in sorted(block.items()):
            s2_rows.append([f"`{regime}`", f"`{key}`", value["n"], pct(value["layout"]), pct(value["detected"])])
    sections.append(("Stage 2 — the relation after an edit log", [
        md_table(["input format", "reader", "n", "layout at t %", "detected change %"], s2_rows) if s2_rows
        else "not run",
        "",
        "`layout at t` compares the collapsed answer to the geometric label. `detected change` asks only "
        "whether the answer moved when the relation moved, which needs no agreed definition: a model that "
        "answers identically at seq 0 and seq t scores 50%.",
    ]))
    for path in s2_files:
        regime = path.stem.replace("summary__", "")
        block = json.loads(path.read_text(encoding="utf-8"))
        direct = block.get("bbox__direct")
        if direct and direct.get("detected") is not None:
            findings.append(
                f"Stage 2 `{regime}`: layout {pct(direct['layout'])}%, change detection "
                f"{pct(direct['detected'])}%. The second number is the fair one — the first still carries "
                "the disagreement between the model's reading and the hand-written rule."
            )

    # ---------------- stage 3 ----------------
    s3 = json.loads((S3 / "summary.json").read_text(encoding="utf-8")) if (S3 / "summary.json").exists() else {}
    s3_rows = []
    for condition, block in s3.items():
        for family, value in sorted(block.items()):
            s3_rows.append([f"`{condition}`", f"`{family}`", value["n"], pct(value["direct"]),
                            pct(value["hybrid"])])
    sections.append(("Stage 3 — cross-image questions", [
        md_table(["representation", "family", "n", "direct %", "tool-assisted %"], s3_rows) if s3_rows
        else "not run",
        "",
        "Same items for both columns; the tool performs the replay the model cannot do in one pass.",
    ]))
    gains = []
    for condition, block in s3.items():
        for family, value in block.items():
            if value["direct"] is not None and value["hybrid"] is not None:
                gains.append(value["hybrid"] - value["direct"])
    if gains:
        findings.append(
            f"Cross-image: tool assistance adds {sum(gains) / len(gains) * 100:+.1f} points on average. "
            "The gain is arithmetic, not knowledge."
        )

    # ---------------- side ----------------
    if SIDE.exists():
        side = json.loads(SIDE.read_text(encoding="utf-8"))
        sections.append(("Side diagnostic — left / right, kept out of the taxonomy", [
            md_table(["reader", "n", "accuracy %"], [[f"`{c}`", v["n"], pct(v["accuracy"])]
                                                     for c, v in side.items()]),
            "",
            "A pure x comparison: the rule is exact by construction, and the label-only control sits at "
            "chance. Reported separately because it measures geometric execution, not representational fit.",
        ]))

    findings.append(
        "The through-line: every time the answer space was narrowed, accuracy fell and the comparison "
        "stopped discriminating. Ask in the vocabulary the data was annotated in, score in the one you need."
    )

    md = ["# Three stages", ""]
    for title, blocks in sections:
        md += [f"## {title}", ""] + blocks + [""]
    md += ["## Findings", ""] + [f"- {f}" for f in findings] + [""]
    OUT_MD.write_text("\n".join(md), encoding="utf-8")

    cards = ""
    for title, blocks in sections:
        body = ""
        for block in blocks:
            if block.startswith("|"):
                lines = block.strip().splitlines()
                headers = [c.strip().strip("`") for c in lines[0].strip("|").split("|")]
                body_rows = [[c.strip().strip("`") for c in line.strip("|").split("|")] for line in lines[2:]]
                body += html_table(headers, body_rows)
            elif block:
                body += f"<p class='note'>{block}</p>"
        cards += f"<div class='card'><h2>{title}</h2>{body}</div>"

    OUT_HTML.write_text(f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Three stages</title>
<style>
body{{margin:0;padding:32px;background:#f8fafc;color:#0f172a;font-family:-apple-system,"Segoe UI",sans-serif;line-height:1.6}}
.wrap{{max-width:1040px;margin:0 auto}} h1{{font-size:24px;margin:0 0 4px}} h2{{font-size:17px;margin:0 0 10px}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:18px 20px;margin:14px 0}}
table{{border-collapse:collapse;width:100%;font-size:13px;margin:8px 0}}
th,td{{text-align:left;padding:6px 9px;border-bottom:1px solid #eef2f7}}
th{{color:#475569;font-size:12px;text-transform:uppercase;letter-spacing:.03em}}
.note{{color:#475569;font-size:13px}} li{{font-size:13.5px;margin-bottom:6px}}
</style></head><body><div class="wrap"><h1>Three stages</h1>
{cards}
<div class="card"><h2>Findings</h2><ul>{''.join(f'<li>{f}</li>' for f in findings)}</ul></div>
</div></body></html>""", encoding="utf-8")
    print("\n".join(md))
    print(f"wrote {OUT_MD.name}, {OUT_HTML.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
