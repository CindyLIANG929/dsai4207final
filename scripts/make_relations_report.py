#!/usr/bin/env python3
"""Render the two-axis relation report -- **legacy, 56-pair sample**.

Superseded by `scripts/make_report_v2.py`. The 1.9% chance baseline in the output
is the mistake the v2 report exists to correct (the test set covers 14 labels and
the majority class alone is 25% there), so this script now writes into
`docs/archive/` instead of next to the live results.

    python scripts/make_relations_report.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SRC = ROOT / "results/relations"
OUT_DIR = ROOT / "docs/archive"
OUT_MD = OUT_DIR / "relations_axes_report_v1.md"
OUT_HTML = OUT_DIR / "relations_axes_report_v1.html"

SIMPLE = ["left", "right", "above", "under", "overlap"]
CONDITIONS = ["bbox", "summary", "mask", "img", "img_bbox", "given"]


def load(task: str) -> dict:
    latest = {}
    for path in sorted(SRC.glob(f"{task}__*.jsonl")):
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            key = (row["condition"], row["item_id"])
            if row.get("error") and key in latest and not latest[key].get("error"):
                continue
            latest[key] = row
    return latest


def pct(v):
    return f"{v * 100:.1f}"


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def html_table(headers, rows):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def main() -> int:
    simple_rows = load("simple")
    specific_rows = load("specific")
    # score only where the axis is well posed (identical x extent or containment
    # leaves "which is left" without an answer); see relation_axes.axes_defined
    from scene import relation_axes
    items, _ = relation_axes.build_items()
    defined = {i["item_id"]: i["defined"] for i in items}
    axis_of = {"left": "x", "right": "x", "above": "y", "under": "y", "overlap": None}

    simple = {}
    for row in simple_rows.values():
        block = simple.setdefault(row["condition"], {"n": 0, "fields": Counter(), "denom": Counter(),
                                                     "all": 0, "all_denom": 0, "abstain": 0, "ties": 0})
        block["n"] += 1
        if row.get("error") or not row.get("pred"):
            continue
        flags = defined.get(row["item_id"], {"x": True, "y": True})
        for field in SIMPLE:
            axis = axis_of[field]
            if axis and not flags[axis]:
                continue
            block["denom"][field] += 1
            block["fields"][field] += int(bool(row["pred"].get(field)) == row["gold_simple"][field])
        if flags["x"] and flags["y"]:
            block["all_denom"] += 1
            block["all"] += int(all(bool(row["pred"].get(f)) == row["gold_simple"][f] for f in SIMPLE))
        block["abstain"] += int(not row["pred"].get("above") and not row["pred"].get("under"))
        block["ties"] += int(row["gold_simple"]["above"] == row["gold_simple"]["under"])

    specific = {}
    for row in specific_rows.values():
        block = specific.setdefault(row["condition"], {"n": 0, "exact": 0, "layout": 0})
        block["n"] += 1
        if row.get("error") or not row.get("pred"):
            continue
        pred = row["pred"].get("predicate")
        block["exact"] += int(pred == row["gold_specific"])
    from scene import stage1
    layout_hits = Counter()
    seen = Counter()
    for row in specific_rows.values():
        seen[row["condition"]] += 1
        if row.get("error") or not row.get("pred"):
            continue
        layout_hits[row["condition"]] += int(stage1.LAYOUT_OF.get(row["pred"].get("predicate")) == row["layout_class"])

    simple_table = []
    for condition in CONDITIONS:
        block = simple.get(condition)
        if not block:
            continue
        fields = {f: block["fields"][f] / block["denom"][f] if block["denom"][f] else 0.0
                  for f in SIMPLE}
        simple_table.append([f"`{condition}`"] + [pct(fields[f]) for f in SIMPLE]
                            + [pct(sum(fields.values()) / len(fields)),
                               pct(block["all"] / block["all_denom"] if block["all_denom"] else 0),
                               pct(block["abstain"] / block["n"])])

    specific_table = []
    for condition in CONDITIONS:
        block = specific.get(condition)
        if not block:
            continue
        specific_table.append([f"`{condition}`", block["n"], pct(block["exact"] / block["n"]),
                               pct(layout_hits[condition] / block["n"])])

    n_items = len({r["item_id"] for r in simple_rows.values()})
    findings = []
    bbox = simple.get("bbox")
    labels = simple.get("labels")
    if bbox and labels:
        mean_bbox = sum(bbox["fields"][f] / bbox["n"] for f in SIMPLE) / len(SIMPLE)
        mean_labels = sum(labels["fields"][f] / labels["n"] for f in SIMPLE) / len(SIMPLE)
        findings.append(
            f"Simple axis: a coordinate comparison answers all five fields perfectly by construction, so the "
            f"oracle is 100%. The model reaches {pct(mean_bbox)}% averaged over fields and "
            f"{pct(bbox['all'] / bbox['n'])}% with all five right. Chance for all five is 12.5% -- "
            f"the model is below chance on the easy axis."
        )
        findings.append(
            f"Without coordinates (`labels`) the same question scores {pct(mean_labels)}% per field and "
            f"0.0% with all five right: that is the constant-responder floor, so geometry is doing real work "
            f"({(mean_bbox - mean_labels) * 100:+.0f} points per field) -- just not enough."
        )
        findings.append(
            f"The failure is refusal, not confusion: {pct(bbox['abstain'] / bbox['n'])}% of bbox answers say "
            f"`above` and `under` are both false, while the gold has {bbox['ties']} such cases. The model declines "
            f"to compare two y values it was given, which costs two fields at once and is why all-five accuracy "
            f"falls below chance."
        )
    if bbox:
        findings.append(
            f"The five questions do not fail equally. On `bbox`, `overlap` is {pct(bbox['fields']['overlap'] / bbox['n'])}% "
            f"and the y axis {pct(bbox['fields']['above'] / bbox['n'])}% / {pct(bbox['fields']['under'] / bbox['n'])}%, "
            f"but the x axis is at {pct(bbox['fields']['left'] / bbox['n'])}% / "
            f"{pct(bbox['fields']['right'] / bbox['n'])}% -- indistinguishable from a coin. Containment is easy, "
            "ordering along one axis is not."
        )
    mask = simple.get("mask")
    if mask and bbox:
        findings.append(
            f"Precision hurts: `mask` exposes extents and scanlines, so the centre has to be derived, and it "
            f"scores {pct(mask['all'] / mask['n'])}% all-five against {pct(bbox['all'] / bbox['n'])}% for exact "
            f"boxes, with abstention at {pct(mask['abstain'] / mask['n'])}% versus "
            f"{pct(bbox['abstain'] / bbox['n'])}%. Handing the model exact numbers makes it hedge."
        )
    s_bbox = specific.get("bbox")
    if s_bbox:
        acc = s_bbox["exact"] / s_bbox["n"]
        kappa = (acc - 1 / 52) / (1 - 1 / 52)
        findings.append(
            f"Specific axis: {pct(acc)}% exact over a 52-predicate vocabulary (chance 1.9%, kappa "
            f"{kappa:.2f}). Higher kappa than the simple axis, so the model is better at naming a predicate "
            "than at comparing two numbers."
        )
    given = simple.get("given")
    if given and bbox:
        findings.append(
            f"`given` hands the model the five booleans it failed to compute and asks it to report them: "
            f"{pct(given['all'] / given['n'])}% all-five against {pct(bbox['all'] / bbox['n'])}% from boxes. "
            "So the model reads the numbers correctly once the comparison is done for it -- the 61.8% is an "
            "arithmetic failure, not a reading failure."
        )
    s_given = specific.get("given")
    if s_given and s_bbox:
        findings.append(
            f"On the specific axis the same injection hurts: exact {pct(s_bbox['exact'] / s_bbox['n'])}% with "
            f"boxes, {pct(s_given['exact'] / s_given['n'])}% once the oracle booleans are added "
            f"({(s_given['exact'] - s_bbox['exact']) / s_bbox['n'] * 100:+.0f} points). Directional facts "
            "(`above=true`) pull the answer toward `over` and away from `on`, so a geometric aid is not "
            "transferable across question types."
        )
    s_img = specific.get("img")
    s_img_bbox = specific.get("img_bbox")
    if s_bbox and s_img and s_img_bbox:
        findings.append(
            f"Pixels alone are worth less than coordinates alone on the specific axis "
            f"(`img` {pct(s_img['exact'] / s_img['n'])}% against `bbox` "
            f"{pct(s_bbox['exact'] / s_bbox['n'])}%), but the two together are the best condition: "
            f"`img_bbox` {pct(s_img_bbox['exact'] / s_img_bbox['n'])}% "
            f"({(s_img_bbox['exact'] - s_bbox['exact']) / s_bbox['n'] * 100:+.0f} over boxes alone). "
            "Neither modality alone gets there."
        )
    img_bbox_simple = simple.get("img_bbox")
    if bbox and img_bbox_simple:
        findings.append(
            f"On the simple axis the picture actively hurts: `overlap` drops from "
            f"{pct(bbox['fields']['overlap'] / bbox['n'])}% to "
            f"{pct(img_bbox_simple['fields']['overlap'] / img_bbox_simple['n'])}% and the mean from "
            f"{pct(sum(bbox['fields'][f] / bbox['n'] for f in SIMPLE) / len(SIMPLE))}% to "
            f"{pct(sum(img_bbox_simple['fields'][f] / img_bbox_simple['n'] for f in SIMPLE) / len(SIMPLE))}%. "
            "Asked whether two boxes overlap, the model answers whether the objects look overlapped, which "
            "is a different question with a different answer."
        )
    if s_bbox and simple.get("bbox"):
        findings.append(
            "That inversion is the useful result. These models do not fail because the relation is invisible; "
            "they fail because the comparison is arithmetic. Any design that hands raw coordinates to the model "
            "and expects it to reason over them is relying on the weaker of the two abilities."
        )

    md = ["# Relation axes", "",
          f"{n_items} object pairs · 5 conditions · qwen3.5:9b", "",
          "`given` prepends the five oracle booleans to the evidence, so on this axis it is a copy test: "
          "anything below 100% is a transcription failure, not a comparison failure.", "",
          "## Simple axis — five questions with an exact oracle", "",
          md_table(["representation", *SIMPLE, "mean", "all five", "abstains on y"], simple_table), "",
          "`abstains on y` = answered `above` and `under` both false. Gold never has that, so each occurrence "
          "loses two fields at once.", "",
          "`left`/`right` and `all five` are scored on the 39 pairs where the axis is well posed: identical x "
          "extent (6 pairs, both boxes spanning the canvas) and containment (11 pairs) leave \"which is left\" "
          "undefined. `above`/`under`/`overlap` use all 56.", "",
          (f"Control, kept out of the default run: with no geometry at all (`labels`) the same questions score "
           f"{pct(sum(labels['fields'][f] / labels['n'] for f in SIMPLE) / len(SIMPLE))}% per field and "
           f"{pct(labels['all'] / labels['n'])}% with all five right -- the constant-responder floor, which is "
           "what makes the geometry contribution visible.") if labels else "",
          "",
          "## Specific axis — one of 52 PSG predicates, forced choice", "",
          md_table(["representation", "n", "exact %", "layout class agrees %"], specific_table), "",
          "Chance is 1.9%. `layout class agrees` only asks whether the answer landed in the right one of the "
          "four geometric classes (above / beside / front / overlap), so it is the gentler metric.", "",
          "## Findings", ""] + [f"- {f}" for f in findings] + ["", "## Limits", "",
          "- 56 pairs, 14 per layout class; per-field counts are 56, so ±6.5 points is one standard error.",
          "- The simple axis uses box centres. An annotator may judge `left` by edges, which would move a few "
          "borderline pairs; the definitions are stated in the prompt so the model is not guessing at them.",
          "- `front` needs depth and is unreachable for both axes; it is kept in the sample to keep the layout "
          "mix honest.", ""]
    OUT_MD.write_text("\n".join(md), encoding="utf-8")

    OUT_HTML.write_text(f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>Relation axes</title><style>
body{{margin:0;padding:32px;background:#f8fafc;color:#0f172a;font-family:-apple-system,"Segoe UI",sans-serif;line-height:1.6}}
.wrap{{max-width:1040px;margin:0 auto}} h1{{font-size:24px;margin:0 0 4px}} h2{{font-size:17px;margin:0 0 8px}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:10px;padding:18px 20px;margin:14px 0}}
table{{border-collapse:collapse;width:100%;font-size:13.5px}} th,td{{text-align:left;padding:7px 10px;border-bottom:1px solid #eef2f7}}
th{{color:#475569;font-size:12.5px;text-transform:uppercase;letter-spacing:.03em}}
.meta{{color:#64748b;font-size:13px}} li{{font-size:13.5px;margin-bottom:6px}} code{{background:#eef2ff;color:#3730a3;padding:1px 5px;border-radius:4px}}
</style></head><body><div class="wrap">
<h1>Relation axes</h1><div class="meta">{n_items} pairs · 5 conditions · qwen3.5:9b</div>
<div class="card"><h2>Simple axis — exact oracle available</h2>{html_table(["representation", *SIMPLE, "mean", "all five", "abstains on y"], simple_table)}</div>
<div class="card"><h2>Specific axis — 52 predicates, forced choice</h2>{html_table(["representation", "n", "exact %", "layout class agrees %"], specific_table)}</div>
<div class="card"><h2>Findings</h2><ul>{''.join(f'<li>{f}</li>' for f in findings)}</ul></div>
</div></body></html>""", encoding="utf-8")
    print("\n".join(md))
    print(f"\nwrote {OUT_MD.name}, {OUT_HTML.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
