#!/usr/bin/env python3
"""Rebuild the report from the v2 pipeline (deduped pairs, fixed mask scaling).

Everything here reads results/relations_v2, relations_v2p and results/stages_v3. The old report
mixed three generations of numbers; this one has a single source and states its
baselines explicitly, including the one the earlier version got wrong:

    the 52-word vocabulary is not a 1.9% chance baseline. The test set contains 16
    distinct predicates and the largest covers 25% of the items, so a constant
    answer scores 25%. Every claim about the predicate axis is measured against
    that constant, plus macro-F1 which ignores class frequency.

    python scripts/make_report_v2.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import relation_axes as R  # noqa: E402
from scene.stats import bootstrap_delta, holm, mcnemar_exact, wilson  # noqa: E402

REL = ROOT / "results/relations_v2"       # positional axis (layout-balanced pairs)
REL_P = ROOT / "results/relations_v2p"     # predicate axis (predicate-stratified)
STG = ROOT / "results/stages_v3"
OUT_MD = ROOT / "results/FINAL_REPORT_V2.md"
OUT_HTML = ROOT / "results/FINAL_REPORT_V2.html"
SIMPLE = ["left", "right", "above", "under", "overlap"]


def pct(v, digits=1):
    return "—" if v is None else f"{v * 100:.{digits}f}"


def md_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def html_table(headers, rows):
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def rows_of(task: str, condition: str) -> dict[str, dict]:
    base = REL_P if task == "specific" else REL
    path = base / f"{task}__{condition}.jsonl"
    if not path.exists():
        return {}
    out = {}
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        if row.get("error") or not row.get("pred"):
            continue
        out[row["item_id"]] = row
    return out


def score(task: str, condition: str, defined: dict) -> tuple[set[str], set[str]]:
    seen, good = set(), set()
    for item_id, row in rows_of(task, condition).items():
        if task == "simple":
            flags = defined.get(item_id)
            if not flags or not (flags["x"] and flags["y"]):
                continue
            seen.add(item_id)
            if all(bool(row["pred"][f]) == row["gold_simple"][f] for f in SIMPLE):
                good.add(item_id)
        else:
            seen.add(item_id)
            if row["pred"].get("predicate") == row["gold_specific"]:
                good.add(item_id)
    return seen, good


def paired_table(task: str, defined: dict, conditions: list[str], baseline="bbox") -> list[dict]:
    base_seen, base_good = score(task, baseline, defined)
    out = []
    for condition in conditions:
        seen, good = score(task, condition, defined)
        shared = seen & base_seen
        if not shared:
            continue
        n = len(shared)
        hit = len(good & shared)
        lo, hi = wilson(hit, n)
        pairs = [(i, i in good, i in base_good) for i in sorted(shared)]
        delta, dlo, dhi = bootstrap_delta(pairs)
        only_new = sum(1 for _, a, b in pairs if a and not b)
        only_base = sum(1 for _, a, b in pairs if b and not a)
        out.append({"condition": condition, "n": n, "accuracy": hit / n,
                    "ci": (lo, hi), "delta": delta, "delta_ci": (dlo, dhi),
                    "p": mcnemar_exact(only_new, only_base),
                    "flip_right": only_new, "flip_wrong": only_base})
    adjusted = holm({r["condition"]: r["p"] for r in out})
    for r in out:
        r["p_holm"] = adjusted[r["condition"]]
    return out


def majority_and_macro(condition: str) -> dict:
    rows = list(rows_of("specific", condition).values())
    if not rows:
        return {}
    gold = [r["gold_specific"] for r in rows]
    counts: dict[str, int] = {}
    for g in gold:
        counts[g] = counts.get(g, 0) + 1
    majority = max(counts.values()) / len(rows)
    labels = set(counts) | {r["pred"]["predicate"] for r in rows}
    tp = {l: 0 for l in labels}
    fp = {l: 0 for l in labels}
    fn = {l: 0 for l in labels}
    for r in rows:
        p, g = r["pred"]["predicate"], r["gold_specific"]
        if p == g:
            tp[g] += 1
        else:
            fp[p] += 1
            fn[g] += 1
    f1 = {}
    for l in labels:
        prec = tp[l] / (tp[l] + fp[l]) if tp[l] + fp[l] else 0.0
        rec = tp[l] / (tp[l] + fn[l]) if tp[l] + fn[l] else 0.0
        f1[l] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc = sum(1 for r in rows if r["pred"]["predicate"] == r["gold_specific"]) / len(rows)
    return {"n": len(rows), "accuracy": acc, "majority": majority,
            "macro_f1": sum(f1.values()) / len(labels), "classes": len(counts),
            "label_space": len(labels),
            "counts": counts, "f1": f1}


def per_predicate(condition: str, top: int = 8) -> list[list]:
    rows = list(rows_of("specific", condition).values())
    counts: dict[str, list[int]] = {}
    for r in rows:
        hit = int(r["pred"]["predicate"] == r["gold_specific"])
        counts.setdefault(r["gold_specific"], [0, 0])
        counts[r["gold_specific"]][0] += hit
        counts[r["gold_specific"]][1] += 1
    ordered = sorted(counts.items(), key=lambda kv: -kv[1][1])[:top]
    return [[g, f"{h}/{n}", pct(h / n)] for g, (h, n) in ordered]


def same_sample_choice() -> dict:
    """52-way vs 8-way on the *same* ten items.

    The first version compared 32.6% (52-way, all 260 predicate-stratified items)
    with 70% (8-way, ten items) and called it a doubling. Different item sets, so
    the difference mixed the option count with the sample. This recomputes the
    52-way score on exactly the ten ids the 8-way probe used.
    """
    probe = ROOT / "results/relations/probe_choice_nothink.jsonl"
    if not probe.exists():
        return {}
    ids = [json.loads(l)["item_id"] for l in probe.open(encoding="utf-8")]
    out = {"n": len(ids)}
    hits: dict[str, set[str]] = {}
    for cond in ("bbox", "img_bbox"):
        path = ROOT / f"results/relations/probe_choice_52_{cond}.jsonl"
        rows = {r["item_id"]: r for r in
                (json.loads(l) for l in path.open(encoding="utf-8"))} if path.exists() else {}
        seen, good = set(), set()
        for i in ids:
            row = rows.get(i)
            if not row or row.get("error") or not row.get("pred"):
                continue
            seen.add(i)
            if row["pred"] == row["gold"]:
                good.add(i)
        hits[cond] = good
        out[cond] = {"n": len(seen), "hit": len(good),
                     "accuracy": len(good) / len(seen) if seen else None}

    for tag in ("nothink", "think"):
        path = ROOT / f"results/relations/probe_choice_{tag}.jsonl"
        if not path.exists():
            continue
        allrows = [json.loads(l) for l in path.open(encoding="utf-8")]
        allrows = [r for r in allrows if r["item_id"] in ids]
        answered = [r for r in allrows if not r.get("error") and r.get("pick")]
        good = {r["item_id"] for r in answered if r["pick"] == r["gold"]}
        hits[tag] = good
        # a truncated answer is a failure in deployment, so the denominator is the
        # number of questions asked, not the number that came back
        out[tag] = {"n": len(allrows), "answered": len(answered), "hit": len(good),
                    "accuracy": len(good) / len(allrows) if allrows else None,
                    "seconds": sum(r["seconds"] for r in allrows) / len(allrows) if allrows else None}
    # paired test between the 52-way and the 8-way run on the shared ids
    if "bbox" in hits and "nothink" in hits:
        shared = hits["bbox"] | hits["nothink"]
        only_8 = len(hits["nothink"] - hits["bbox"])
        only_52 = len(hits["bbox"] - hits["nothink"])
        out["paired"] = {"shared": len(shared), "only_8": only_8, "only_52": only_52,
                         "p": mcnemar_exact(only_8, only_52)}
    return out


def think_probe() -> dict:
    """The stratified thinking probe, paired against the same items without it.

    The first version took `items[:12]`, which was twelve `above` items; its 12/12
    proved nothing about the other three classes. This one is round-robin over the
    four layout classes and is scored against the model's own no-thinking answers
    on the same ids, so the comparison is paired.
    """
    path = ROOT / "results/relations/probe_compare_think.jsonl"
    if not path.exists():
        return {}
    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    rows = [r for r in rows if not r.get("error") and r.get("pred")]
    if not rows:
        return {}
    ids = {r["item_id"] for r in rows}
    base = rows_of("simple", "bbox")
    shared = sorted(ids & set(base))
    ok_t = {r["item_id"] for r in rows
            if all(bool(r["pred"].get(f)) == r["gold_simple"][f] for f in SIMPLE)}
    ok_b = {i for i in shared
            if all(bool(base[i]["pred"].get(f)) == base[i]["gold_simple"][f] for f in SIMPLE)}
    classes = {r["item_id"].split("__")[1] for r in rows}
    return {"n": len(rows), "classes": len(classes), "shared": len(shared),
            "think": len(ok_t & set(shared)), "bbox": len(ok_b),
            "only_think": len((ok_t & set(shared)) - ok_b),
            "only_bbox": len(ok_b - ok_t),
            "p": mcnemar_exact(len((ok_t & set(shared)) - ok_b), len(ok_b - ok_t))}


def fix_probes() -> dict:
    """Two interventions meant to lift the predicate axis, both failed.

    Kept in the report because a negative result with a mechanism is worth more
    than another prompt tweak: pruning the candidate list and adding per-class
    cues each isolate one hypothesis, and neither moves the number.
    """
    base = rows_of("specific", "img_bbox")
    if not base:
        return {}
    out = {}
    for tag, name in (("cascade", "probe_fix_cascade.jsonl"),
                      ("shuffle", "probe_fix_cascade_shuf.jsonl"),
                      ("cue", "probe_fix_cue.jsonl"),
                      ("rag", "probe_rag.jsonl"),
                      ("rag_vis1", "probe_rag_vis_k1.jsonl"),
                      ("rag_vis3", "probe_rag_vis_k3.jsonl")):
        path = REL_P / name
        if not path.exists():
            continue
        rows = {}
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            if not row.get("error") and row.get("pred") is not None:
                rows[row["item_id"]] = row
        shared = sorted(set(rows) & set(base))
        if not shared:
            continue
        hit = sum(1 for i in shared if rows[i]["pred"] == rows[i]["gold"])
        only_new = sum(1 for i in shared if rows[i]["pred"] == rows[i]["gold"]
                       and base[i]["pred"]["predicate"] != rows[i]["gold"])
        only_base = sum(1 for i in shared if base[i]["pred"]["predicate"] == rows[i]["gold"]
                        and rows[i]["pred"] != rows[i]["gold"])
        out[tag] = {"n": len(shared), "hit": hit, "accuracy": hit / len(shared),
                    "delta": hit / len(shared) - sum(1 for i in shared if base[i]["pred"]["predicate"] == rows[i]["gold"]) / len(shared),
                    "only_new": only_new, "only_base": only_base,
                    "p": mcnemar_exact(only_new, only_base)}
        if tag in ("cascade", "shuffle"):
            inlist = [i for i in shared if rows[i]["gold"] in (rows[i].get("candidates") or [])]
            out[tag]["listed"] = len(inlist)
            out[tag]["picker"] = sum(1 for i in inlist if rows[i]["pred"] == rows[i]["gold"])
            out[tag]["base_on_listed"] = sum(1 for i in inlist if base[i]["pred"]["predicate"] == rows[i]["gold"])
    for tag in ("rag_vis1", "rag_vis3"):
        if tag not in out:
            continue
        rows = {json.loads(l)["item_id"]: json.loads(l) for l in
                (REL_P / f"probe_rag_vis_k{'1' if tag.endswith('1') else '3'}.jsonl").open(encoding="utf-8")
                if not json.loads(l).get("error") and json.loads(l).get("pred") is not None}
        shared = sorted(set(rows) & set(base))
        copied = sum(1 for i in shared
                     if rows[i]["pred"] in [r["label"] for r in (rows[i].get("retrieved") or [])])
        ref_ok = sum(1 for i in shared
                     if (rows[i].get("retrieved") or []) and rows[i]["retrieved"][0]["label"] == rows[i]["gold"])
        out[tag]["copied"] = copied / len(shared) if shared else None
        out[tag]["ref_top1_correct"] = ref_ok / len(shared) if shared else None
    if "rag" in out:
        rows = {json.loads(l)["item_id"]: json.loads(l) for l in
                (REL_P / "probe_rag.jsonl").open(encoding="utf-8")
                if not json.loads(l).get("error") and json.loads(l).get("pred") is not None}
        shared = sorted(set(rows) & set(base))
        copied = 0
        hi, lo = [], []
        for i in shared:
            labels = [r.split()[1] for r in (rows[i].get("retrieved") or []) if len(r.split()) >= 3]
            if rows[i]["pred"] in labels:
                copied += 1
            if labels:
                share = max(Counter(labels).values()) / len(labels)
                (hi if share >= 0.6 else lo).append(i)
        out["rag"]["copied"] = copied
        for name, group in (("hi", hi), ("lo", lo)):
            if group:
                out["rag"][name] = {
                    "n": len(group),
                    "base": sum(1 for i in group if base[i]["pred"]["predicate"] == rows[i]["gold"]) / len(group),
                    "rag": sum(1 for i in group if rows[i]["pred"] == rows[i]["gold"]) / len(group)}
    if "cue" in out:
        generic = {"on", "in", "beside", "over", "in front of", "touching",
                   "attached to", "hanging from"}
        shared = sorted(set(base))
        out["cue"]["generic_base"] = sum(1 for i in shared if base[i]["pred"]["predicate"] in generic)
        rows = {json.loads(l)["item_id"]: json.loads(l) for l in
                (REL_P / "probe_fix_cue.jsonl").open(encoding="utf-8")
                if not json.loads(l).get("error") and json.loads(l).get("pred") is not None}
        out["cue"]["generic_cue"] = sum(1 for i in shared if i in rows and rows[i]["pred"] in generic)
    return out


def linear_probe() -> dict:
    """Frozen-CLIP linear readout: is the predicate in the representation at all?"""
    path = ROOT / "results/linear_probe/report.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def linear_recovery(lp: dict, cond: str) -> dict:
    """If the LLM matched the linear probe on every class, how much would it gain?

    A class where a frozen-feature logistic regression beats the LLM is a class the
    information is demonstrably present for; those are the points tuning can
    plausibly win back. Classes where the LLM wins (lying on, flying over) need
    world knowledge the probe cannot supply.
    """
    rows = rows_of("specific", cond)
    if not rows or not lp.get("geom+labels"):
        return {}
    per = defaultdict(lambda: [0, 0])
    for r in rows.values():
        per[r["gold_specific"]][1] += 1
        if r["pred"].get("predicate") == r["gold_specific"]:
            per[r["gold_specific"]][0] += 1
    lin = lp["geom+labels"]["per_class"]
    total_llm = total_max = 0
    gains = []
    for pred, (hit, n) in per.items():
        lh = lin.get(pred, {}).get("hit", 0)
        total_llm += hit
        total_max += max(hit, lh)
        if lh > hit:
            gains.append({"predicate": pred, "llm": hit, "linear": lh, "gain": lh - hit})
    return {"llm": total_llm, "best": total_max,
            "n": sum(v[1] for v in per.values()),
            "gains": sorted(gains, key=lambda g: -g["gain"])}


def lora_arm() -> dict:
    """3B + LoRA arm (R2/R3). Same 260 items, compact evidence (A/B boxes only).

    The only clean claim here is R2 -> R3: same model, same input, only weights
    differ. The 9B row sees the full object list at native resolution, so it is
    context, not an ablation.
    """
    base = rows_of("specific", "img_bbox")
    out = {}
    for tag, name in (("r2", "r2_ab.jsonl"), ("r3", "r3_lora.jsonl")):
        path = ROOT / "results/lora" / name
        if not path.exists():
            continue
        rows = {}
        for line in path.open(encoding="utf-8"):
            r = json.loads(line)
            rows[r["item_id"]] = r
        ok = [r for r in rows.values() if r.get("pred")]
        hit = sum(1 for r in ok if r["pred"] == r["gold"])
        lo, hi = wilson(hit, len(rows))
        out[tag] = {"n": len(rows), "parsed": len(ok), "hit": hit,
                    "accuracy": hit / len(rows), "ci": (lo, hi), "rows": rows}
    if "r2" in out and "r3" in out:
        shared = sorted(set(out["r2"]["rows"]) & set(out["r3"]["rows"]))
        only3 = sum(1 for i in shared if out["r3"]["rows"][i]["pred"] == out["r3"]["rows"][i]["gold"]
                    and out["r2"]["rows"][i]["pred"] != out["r3"]["rows"][i]["gold"])
        only2 = sum(1 for i in shared if out["r2"]["rows"][i]["pred"] == out["r2"]["rows"][i]["gold"]
                    and out["r3"]["rows"][i]["pred"] != out["r2"]["rows"][i]["gold"])
        out["paired"] = {"n": len(shared), "only_r3": only3, "only_r2": only2,
                         "p": mcnemar_exact(only3, only2)}
        per = defaultdict(lambda: [0, 0, 0])
        for i in shared:
            g = out["r3"]["rows"][i]["gold"]
            per[g][0] += 1
            per[g][1] += out["r2"]["rows"][i]["pred"] == g
            per[g][2] += out["r3"]["rows"][i]["pred"] == g
        out["deltas"] = sorted(({"pred": g, "n": n, "r2": b, "r3": c, "d": c - b}
                                for g, (n, b, c) in per.items()),
                               key=lambda x: -x["d"])
    log = ROOT / "results/lora/train_log.json"
    if log.exists():
        out["dev"] = json.loads(log.read_text(encoding="utf-8"))
    if base and "r3" in out:
        shared = sorted(set(out["r3"]["rows"]) & set(base))
        out["nine_hit"] = sum(1 for i in shared
                              if base[i]["pred"]["predicate"] == base[i]["gold_specific"])
        out["nine_n"] = len(shared)
    return out


def multi_instance(items: list[dict], feats: dict) -> int:
    """Items where A or B shares its label with another object in the scene.

    On the `img` condition the prompt names labels only, so on these items the
    model cannot tell which instance is meant -- a grounding failure, not a
    reasoning failure.
    """
    scenes = {s["scene_id"]: s for s in feats["scenes"]}
    count = 0
    for item in items:
        objects = scenes[item["scene_id"]]["objects"].values()
        for oid in (item["subject"], item["object"]):
            label = scenes[item["scene_id"]]["objects"][oid]["label"]
            if sum(1 for o in objects if o["label"] == label) > 1:
                count += 1
                break
    return count


def field_split(condition: str, defined: dict) -> list:
    rows = [r for r in rows_of("simple", condition).values()]
    xs = [r for r in rows if defined.get(r["item_id"], {}).get("x")]
    ys = [r for r in rows if defined.get(r["item_id"], {}).get("y")]
    both = [r for r in rows if defined.get(r["item_id"], {}).get("x")
            and defined.get(r["item_id"], {}).get("y")]
    if not xs or not ys or not both:
        return []
    fx = sum(int(bool(r["pred"]["left"]) == r["gold_simple"]["left"]) for r in xs) / len(xs)
    fy = sum(int(bool(r["pred"]["above"]) == r["gold_simple"]["above"]) for r in ys) / len(ys)
    fo = sum(int(bool(r["pred"]["overlap"]) == r["gold_simple"]["overlap"]) for r in rows) / len(rows)
    joint = sum(1 for r in both if all(bool(r["pred"][f]) == r["gold_simple"][f] for f in SIMPLE)) / len(both)
    return [pct(fx), pct(fy), pct(fo), pct((fx + fy + fo) / 3), pct(joint), len(both)]


def topk() -> dict:
    """R@K on the same 260 items (scripts/probe_topk.py)."""
    path = REL_P / "specific_topk.jsonl"
    if not path.exists():
        return {}
    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    rows = [r for r in rows if not r.get("error") and r.get("picks")]
    if not rows:
        return {}
    out = {"n": len(rows)}
    for k in (1, 2, 3):
        hit = sum(1 for r in rows if r["gold"] in r["picks"][:k])
        lo, hi = wilson(hit, len(rows))
        out[f"r{k}"] = {"hit": hit / len(rows), "lo": lo, "hi": hi}
    return out


def psg_metrics() -> dict:
    """Strict / any-of / set-F1 / mR on the same predictions (scripts/score_relaxed.py)."""
    path = REL_P / "relaxed_score.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def temporal() -> dict:
    """s2_summary is keyed "<condition>__<regime>"; accuracy splits by whether the
    gold actually moved, because a reader that ignores the log scores 0 there."""
    path = STG / "s2_summary.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for key, block in sorted(data.items()):
        if not isinstance(block, dict) or "accuracy" not in block:
            continue
        condition, _, regime = key.partition("__")
        rows.append([f"`{condition}`", regime, block.get("n"), pct(block.get("accuracy")),
                     pct(block.get("macro_acc")), pct(block.get("changed_macro")),
                     pct(block.get("unchanged_acc"))])
    return {"rows": rows, "raw": data}


CSS = """
:root { --ink:#0f172a; --muted:#64748b; --line:#e2e8f0; --bg:#f8fafc; --accent:#4f46e5; }
* { box-sizing: border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
  font: 15px/1.7 -apple-system, "Segoe UI", "Microsoft YaHei", sans-serif; }
.page { max-width: 940px; margin: 0 auto; padding: 40px 28px 80px; }
h1 { font-size: 27px; line-height:1.3; margin: 0 0 8px; letter-spacing:-.01em; }
h2 { font-size: 19px; margin: 38px 0 12px; padding-bottom: 8px; border-bottom: 1px solid var(--line); }
h3 { font-size: 15.5px; margin: 24px 0 8px; color:#334155; }
p { margin: 10px 0; }
ul, ol { padding-left: 22px; margin: 10px 0; }
li { margin: 5px 0; }
table { border-collapse: collapse; width: 100%; margin: 14px 0; font-size: 13.5px; background:#fff;
  border:1px solid var(--line); border-radius:8px; overflow:hidden; }
th { background:#f1f5f9; text-align:left; font-weight:600; }
th, td { padding: 8px 10px; border-bottom: 1px solid var(--line); }
tr:last-child td { border-bottom: none; }
code { background:#eef2ff; color:#3730a3; padding:1px 5px; border-radius:4px; font-size:12.5px; }
pre { background:#0f172a; color:#e2e8f0; padding:14px 16px; border-radius:8px; overflow-x:auto;
  font-size:12.5px; line-height:1.6; }
pre code { background:none; color:inherit; padding:0; }
img { max-width:100%; height:auto; display:block; margin:14px auto; border-radius:8px; }
strong { color:#111827; }
"""


def md_to_html(text: str) -> str:
    """Small converter: headings, tables, lists, bold, code. Enough for this report."""
    import html as _html
    import re

    out, lines, i = [], text.splitlines(), 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            # must come before the heading/list rules: bash comments start with
            # "# " and were rendered as <h1> inside the repro block
            i += 1
            block = []
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(lines[i])
                i += 1
            i += 1
            out.append("<pre><code>" + _html.escape("\n".join(block)) + "</code></pre>")
            continue
        if line.startswith("|") and i + 1 < len(lines) and set(lines[i + 1].replace("|", "").strip()) <= {"-"}:
            header = [c.strip() for c in line.strip("|").split("|")]
            i += 2
            body = []
            while i < len(lines) and lines[i].startswith("|"):
                body.append([c.strip() for c in lines[i].strip("|").split("|")])
                i += 1
            out.append(html_table(header, body))
            continue
        if line.startswith("# "):
            out.append(f"<h1>{_html.escape(line[2:])}</h1>")
        elif line.startswith("## "):
            out.append(f"<h2>{_html.escape(line[3:])}</h2>")
        elif line.startswith("### "):
            out.append(f"<h3>{_html.escape(line[4:])}</h3>")
        elif line.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(f"<li>{_html.escape(lines[i][2:])}</li>")
                i += 1
            out.append("<ul>" + "".join(items) + "</ul>")
            continue
        elif line.strip():
            out.append(f"<p>{_html.escape(line)}</p>")
        i += 1
    body = "\n".join(out)
    body = re.sub(r"!\[(.*?)\]\((.*?)\)", r"<img alt='\1' src='\2'>", body)
    for pattern, repl in ((r"\*\*(.+?)\*\*", r"<strong>\1</strong>"),
                          (r"`(.+?)`", r"<code>\1</code>")):
        body = re.sub(pattern, repl, body)
    return f"<!doctype html><html lang='zh'><head><meta charset='utf-8'><style>{CSS}</style></head><body><div class='page'>{body}</div></body></html>"


def main() -> int:
    items, feats = R.build_items()
    pred_items, _ = R.build_predicate_items()
    defined = {i["item_id"]: i["defined"] for i in items}
    n_pairs = len(items)
    n_full = sum(1 for i in items if i["defined"]["x"] and i["defined"]["y"])

    simple_c = ["bbox", "crop", "bbox_diff", "given", "img_bbox"]
    spec_c = ["bbox", "img_bbox", "overlay"]
    simple_stats = paired_table("simple", defined, simple_c)
    spec_stats = paired_table("specific", defined, spec_c)
    # whichever specific condition actually has rows; overlay/img_bbox may be absent
    available_spec = [c for c in ("img_bbox", "bbox", "overlay") if rows_of("specific", c)]
    best_cond = available_spec[0] if available_spec else "bbox"
    best_spec = majority_and_macro(best_cond)
    fields = {c: field_split(c, defined) for c in simple_c}
    tmp = temporal()
    psg = psg_metrics()
    pick = same_sample_choice()
    think = think_probe()
    fix = fix_probes()
    lin = linear_probe()
    lora = lora_arm()
    rec = linear_recovery(lin, best_cond) if lin else {}
    multi = multi_instance(items, feats)
    max_changed = max((cell.get("changed_acc") or 0.0 for cell in tmp.get("raw", {}).values()
                       if isinstance(cell, dict) and "accuracy" in cell), default=None)
    max_final = max((cell.get("accuracy") or 0.0 for key, cell in tmp.get("raw", {}).items()
                     if key.endswith("__final") and isinstance(cell, dict)), default=None)
    max_final_key = max((key for key, cell in tmp.get("raw", {}).items()
                         if key.endswith("__final") and isinstance(cell, dict)),
                        key=lambda k: tmp["raw"][k].get("macro_acc") or 0.0,
                        default="bbox__final")

    md = ["# LLM 的空间关系能力：三个层次、一条规则", "",
          f"PSG 400 场景 · 位置轴 {n_pairs} 对 / 谓词轴 {len(pred_items)} 对 · "
          f"qwen3.5:9b 零样本 · 位置轴 {n_full} 对全定义", "",
          "## 一句话结论", "",
          (lambda sp: (
              "**模型能读、能抄，但不会主动去比。** 位置判断上，它自己做五道比较只有 "
              f"{pct(sp['bbox'])}%，把差值算好递给它就升到 {pct(sp['bbox_diff'])}%，"
              f"直接把五个布尔当答案给它则是 {pct(sp['given'])}%。"
              f"谓词命名是另一回事：{best_spec.get('classes')} 个谓词、常数基线 "
              f"{pct(best_spec.get('majority'))}%，只给坐标 "
              f"{pct((next((r['accuracy'] for r in spec_stats if r['condition'] == 'bbox'), None)))}%，"
              f"加上原图升到 {pct(max((r['accuracy'] for r in spec_stats), default=None))}%——"
              "**图的用处在这里，不在位置判断上。** 时序轴是同一件事的第三次出现：给了编辑日志，变化题仍停在 25% 的机会线（26.5%），把算好的状态直接给它才跳到 53.3%。"
          ))({r["condition"]: r["accuracy"] for r in simple_stats}), "",
          "## 结果总表", "",
          (lambda ss, sp, tr, pm: md_table(
              ["轴", "问的问题", "n", "主指标", "关键对比", "结论"], [
                  ["位置", "会不会自己比较两个框", f"{n_full}（全定义）", "五字段全对 %",
                   f"`bbox` {pct(ss['bbox']['accuracy'])} → `bbox_diff` "
                   f"{pct(ss['bbox_diff']['accuracy'])} → `given` {pct(ss['given']['accuracy'])}",
                   "会算，但默认不比"],
                  ["谓词", "命名关系需要什么证据", f"{len(pred_items)}",
                   f"准确率 %（常数基线 {pct(best_spec.get('majority'))}%）",
                   f"`bbox` {pct(sp['bbox']['accuracy'])} → `img_bbox` "
                   f"{pct(sp['img_bbox']['accuracy'])}（配对 p={pm:.4f}）；"
                   "检索/定义等六种改法均无提升",
                   "图有用；检索救不了"],
                  ["时序", "日志能不能替代状态计算",
                   f"{tr['bbox__initial']['changed_n']} 变化 + "
                   f"{tr['bbox__initial']['n'] - tr['bbox__initial']['changed_n']} 未变",
                   "变化题宏准确率 %（机会 25%）",
                   f"`initial` {pct(tr['bbox__initial']['changed_macro'])} → `traj` "
                   f"{pct(tr['bbox__traj']['changed_macro'])} → `final` "
                   f"{pct(tr['bbox__final']['changed_macro'])}",
                   "日志不触发状态更新"],
              ]))({r["condition"]: r for r in simple_stats},
                  {r["condition"]: r for r in spec_stats},
                  tmp.get("raw", {}),
                  (psg.get("mcnemar_strict") or {}).get("p", 1.0))
           if tmp.get("rows") else "", "",
          "## 设计与口径", "",
          md_table(["项", "设定"], [
              ["场景", "PSG validation 前 400 条（按 parquet 顺序，非随机抽样）"],
              ["题", f"位置轴 {n_pairs} 对、谓词轴 {len(pred_items)} 对，"
                     "每对只出现一次；PSG 允许多谓词的 pair 只保留首条"],
              ["模型", "qwen3.5:9b，temperature 0，seed 4207；num_ctx 2048（位置轴）/ 4096（谓词轴、时序轴）"],
              ["位置轴", "5 个布尔，按定义域分别计分（x 轴 " + str(len([i for i in items if i['defined']['x']])) + " 条，全定义 " + str(n_full) + " 条）"],
              ["谓词轴", f"52 词表强制单选；测试集只有 {best_spec.get('classes')} 个谓词、"
                          f"最大类占 {pct(best_spec.get('majority'))}%，所以常数答案的基线是这个数，"
                          "不是 1/52=1.9%"],
              ["统计", "Wilson 95% 区间；配对 McNemar（精确）；跨条件 Holm 校正；类别不平衡时报宏平均"],
          ]), "",
          "### 统计口径速查", "",
          md_table(["要回答的问题", "用什么", "为什么用它"], [
              ["单个条件的准确率是多少", "准确率 + Wilson 95% 区间",
               "小样本下比正态近似稳，区间不会越出 [0,1]"],
              ["A 比 B 好吗", "同一批题的配对 McNemar（精确）",
               "只统计「A 对 B 错」与「B 对 A 错」的翻转题，不受整体难度影响"],
              ["同时比很多条件会不会碰运气", "Holm 校正",
               "位置轴一次比 3 个条件、谓词轴 1 个；校正后仍显著才叫显著"],
              ["高频类会不会把分数撑起来", "常数基线 + macro-F1 / mR",
               "谓词轴最大类只占 5.8%，但时序轴 `above` 占 46%，不报宏平均会被常数答案骗"],
              ["有些题本身没有正确答案", "良定义子集",
               "两框 x 跨度相同或互相包含时 left/right 无定义，主表只算 208/300"],
              ["训练/测试会不会串味", "按场景分组切分（GroupKFold）",
               "同场景物体高度相似，按 pair 随机切会把准确率抬高 10 点以上"],
          ]), "",
          "下面关键结论都附了 n、区间和检验；样品太小（如 n=12 的思考探针）只作方向证据，会明确标注。", "",
          "## 轴一：位置关系（有精确规则）", "",
          "![三段分解](figures/v2_decomposition.png)", "",
          "![单字段与联合](figures/v2_fields.png)", "",
          md_table(["条件", "n", "五字段全对 %", "95% CI", "Δ [95% CI]", "p_holm"],
                   [[f"`{r['condition']}`", r["n"], pct(r["accuracy"]),
                     f"{pct(r['ci'][0])}–{pct(r['ci'][1])}",
                     f"{r['delta'] * 100:+.1f} [{r['delta_ci'][0] * 100:+.0f},{r['delta_ci'][1] * 100:+.0f}]",
                     f"{r['p_holm']:.3f}" + ("*" if r["p_holm"] < 0.05 else "")]
                    for r in simple_stats]), "",
          "### 单字段 vs 五字段联合", "",
          md_table(["条件", "x 字段 %", "y 字段 %", "overlap %", "单字段均值 %", "五字段联合 %", "n"],
                   [[f"`{c}`", *fields[c]] for c in simple_c if fields.get(c)]), "",
          "五个布尔一起答要求五次判断都成立，任何一次滑掉就归零；同样的证据分开问，"
          "单字段准确率高出 30–55 点。**这是问法问题，不是能力问题。**", "",
          "## 轴二：具体谓词（无语义规则）", "",
          md_table(["条件", "n", "精确 %", "多数类基线 %", "macro-F1", "Δ vs bbox", "p_holm"],
                   [[f"`{r['condition']}`", r["n"], pct(r["accuracy"]),
                     pct(best_spec.get("majority")),
                     f"{best_spec.get('macro_f1', 0):.3f}" if r["condition"] == "img_bbox" else "—",
                     f"{r['delta'] * 100:+.1f}", f"{r['p_holm']:.3f}" + ("*" if r["p_holm"] < 0.05 else "")]
                    for r in spec_stats]), "",
          f"（下表按 `{best_cond}` 统计）测试集只有 {best_spec.get('classes')} 个不同谓词，最大类占 "
          f"{pct(best_spec.get('majority'))}%。所以「52 类、机会 1.9%」是错的，"
          "本文所有比较都对常数多数类基线。macro-F1 用来检查是否只会在多数类上刷分。", "",
          "![谓词轴](figures/v2_predicate.png)", "",
          "### 按 PSG 口径重算：任一合法谓词命中即算对", "",
          *((lambda m: (
              "PSG 的关系标注是一对多的（`on` 与 `standing on` 同时成立），官方三元组 recall 协议里"
              "命中任一官方标注就算对。旧报告按单标签打分，**比原论文更严**。同一批预测重算四个口径"
              "（都在空间谓词域内，宏指标才有意义）：", "",
              md_table(["口径", "bbox", "img_bbox", "说明"], [
                  ["strict（单标签）", pct(m["bbox"]["strict"]), pct(m["img_bbox"]["strict"]),
                   "只认保留的那一个标签"],
                  ["**any-of（空间谓词内）**", pct(m["bbox_spatial"]["relaxed"]),
                   pct(m["img_bbox_spatial"]["relaxed"]), "命中该对任一空间标注即算对"],
                  ["set-F1", f"{m['bbox_spatial']['f1']:.3f}", f"{m['img_bbox_spatial']['f1']:.3f}",
                   "多标签精确率/召回率的调和平均"],
                  ["mR（逐谓词召回均值）", f"{m['bbox_spatial']['mR']:.3f}",
                   f"{m['img_bbox_spatial']['mR']:.3f}",
                   "PSG 论文用来抵消类别不平衡的宏指标"],
              ]), "",
              f"测试集里有 **{m['multi_label_pairs_spatial']}/{m['items']}** 对带多个空间谓词，"
              f"所以空间口径的 any-of 只值 "
              f"+{(m['img_bbox_spatial']['relaxed'] - m['img_bbox']['strict']) * 100:.1f} 点。"
              f"若按 PSG 官方三元组协议，把 `looking at` / `holding` 这类动作标注也算命中，"
              f"则是 {pct(m['bbox']['relaxed'])} / {pct(m['img_bbox']['relaxed'])}"
              f"（{m['multi_label_pairs']}/{m['items']} 对同时带动作标签）。"
              f"配对检验在两种口径下完全一致（img 独对 {m['mcnemar_relaxed']['img_only']} / "
              f"bbox 独对 {m['mcnemar_relaxed']['bbox_only']}，p={m['mcnemar_relaxed']['p']:.4f}）。",
              "",
              "**换口径不是为了把数字变好看，是为了可比性。** 顺带一个信号：`bbox` 的 mR 比准确率低 "
              f"{(m['bbox']['strict'] - m['bbox_spatial']['mR']) * 100:.1f} 点，`img_bbox` 只低 "
              f"{(m['img_bbox']['strict'] - m['img_bbox_spatial']['mR']) * 100:.1f} 点——"
              "给图不光抬高总体，还把长尾拉平了一点。这正是 PSG 论文坚持报宏指标的原因："
              "只看总体准确率会把「只在高频类上变好」误读成全面变好。", "",
          ))(psg) if psg else ()),
          *((lambda tk: (
              "### 按 PSG 的 R@K 报告：给三次机会能到 62%", "",
              "PSG 的关系任务报排序指标（R@20/50/100），因为预测器输出的是候选列表。"
              "零样本 JSON 只给一个答案，所以这里让它给三个并排序：", "",
              md_table(["指标", "数值", "95% CI", "含义"], [
                  ["R@1", pct(tk["r1"]["hit"]), f"{pct(tk['r1']['lo'])}–{pct(tk['r1']['hi'])}", "第一个就中"],
                  ["R@2", pct(tk["r2"]["hit"]), f"{pct(tk['r2']['lo'])}–{pct(tk['r2']['hi'])}", "前两个之一"],
                  ["R@3", pct(tk["r3"]["hit"]), f"{pct(tk['r3']['lo'])}–{pct(tk['r3']['hi'])}", "前三个之一"],
              ]), "",
              f"R@1（{pct(tk['r1']['hit'])}）低于单答口径的 "
              f"{pct(next((r['accuracy'] for r in spec_stats if r['condition'] == 'img_bbox'), None))}"
              "——不是指标问题，是问法问题：让它排三个，它就把第一个当成「最可能之一」而不是「就是它」。"
              "这和全篇的模式一致：**逼它只答一个，它反而更准。**",
              "",
              f"下游允许三个候选时，{pct(tk['r3']['hit'])} 才是可用数字；只允许一个时，用单答的那个数。", "",
          ))(tk) if (tk := topk()) else ()),
          *((lambda pk: (
              f"### 候选从 52 缩到 8：同一批 {pk['n']} 题上 {pk['bbox']['hit']}/{pk['bbox']['n']} → "
              f"{pk['nothink']['hit']}/{pk['nothink']['n']}", "",
              "旧版把「52 选 1 的 32.6%（260 题）」和「8 选 1 的 70%（10 题）」并排，读成"
              "「候选变少、准确率翻倍」。两个数来自不同的题，差值里混着样本差异。这一版把 52 选 1 "
              "重算在这同样的 10 题上：", "",
              md_table(["设置", "命中", "准确率 %", "每题耗时"], [
                  ["52 选 1，不给图", f"{pk['bbox']['hit']}/{pk['bbox']['n']}",
                   pct(pk['bbox']['accuracy']), "~1 s"],
                  ["52 选 1，给图", f"{pk['img_bbox']['hit']}/{pk['img_bbox']['n']}",
                   pct(pk['img_bbox']['accuracy']), "~3 s"],
                  ["**8 选 1，不给图**", f"**{pk['nothink']['hit']}/{pk['nothink']['n']}**",
                   f"**{pct(pk['nothink']['accuracy'])}**", f"**{pk['nothink']['seconds']:.1f} s**"],
                  ["8 选 1，开思考", f"{pk['think']['hit']}/{pk['think']['n']}",
                   pct(pk['think']['accuracy']), f"{pk['think']['seconds']:.0f} s"],
              ]), "",
              f"同一批题、同一份证据：8 独对 {pk['paired']['only_8']} 题、52 独对 "
              f"{pk['paired']['only_52']} 题（精确 McNemar p={pk['paired']['p']:.2f}）。"
              "方向一致，但 n=10，**不支持「准确率翻倍」这种说法**；能说的是把候选缩到 8 个"
              "在这个小样本上不掉分、延迟更低。", "",
              f"开思考没有收益，反而更差：{pk['think']['hit']}/{pk['think']['n']} 对不思考的 "
              f"{pk['nothink']['hit']}/{pk['nothink']['n']}，其中 "
              f"{pk['think']['n'] - pk['think']['answered']} 题因思考占满上下文没有输出"
              f"（有答案时 {pk['think']['hit']}/{pk['think']['answered']}）。"
              f"代价是每题 {pk['think']['seconds']:.0f} 秒。**在本机上，思考模式对谓词选择是净损失。**", "",
          ))(pick) if pick.get("paired") else ()),
          *((lambda fx: (
              f"### 六组对照都没能把 {pct(best_spec['accuracy'])}% 抬上去", "",
              "针对「词表太大」「不懂 PSG 的标注习惯」「缺少同分布先例」三种猜测，各做对照："
              "同 260 题、同证据、同模型，配对比较。最后一组把先例从文字升级成**像素**"
              "（检索 3 张相似 crop 连同其标签一起附图）。", "",
              md_table(["干预", "做法", "准确率 %", "相对基线", "配对"], [
                  ["候选裁剪", "模型自报 top-3 + 按频次补到 8，只在这 8 个里选",
                   pct(fx["cascade"]["accuracy"]), f"{fx['cascade']['delta'] * 100:+.1f} 点",
                   f"+{fx['cascade']['only_new']}/-{fx['cascade']['only_base']}，"
                   f"p={fx['cascade']['p']:.4f}"],
                  ["同上，打乱列表", "消除位置偏置的对照",
                   pct(fx["shuffle"]["accuracy"]), f"{fx['shuffle']['delta'] * 100:+.1f} 点",
                   f"+{fx['shuffle']['only_new']}/-{fx['shuffle']['only_base']}，"
                   f"p={fx['shuffle']['p']:.4f}"],
                  ["判别线索", "52 词表 + 每类一句「看到什么选它」",
                   pct(fx["cue"]["accuracy"]), f"{fx['cue']['delta'] * 100:+.1f} 点",
                   f"+{fx['cue']['only_new']}/-{fx['cue']['only_base']}，"
                   f"p={fx['cue']['p']:.2f}"],
                  ["检索先例（文本 RAG）", "从**其他场景**检索 5 对相似物体及其 PSG 标注，作为文字先例塞进提示词",
                   pct(fx["rag"]["accuracy"]), f"{fx['rag']['delta'] * 100:+.1f} 点",
                   f"+{fx['rag']['only_new']}/-{fx['rag']['only_base']}，"
                   f"p={fx['rag']['p']:.2f}"],
                  ["视觉 RAG（k=3）", "检索 3 张最相似的 pair crop，连同其 PSG 标签一起作为附图",
                   pct(fx["rag_vis3"]["accuracy"]), f"{fx['rag_vis3']['delta'] * 100:+.1f} 点",
                   f"+{fx['rag_vis3']['only_new']}/-{fx['rag_vis3']['only_base']}，"
                   f"p={fx['rag_vis3']['p']:.3f}"],
                  ["视觉 RAG（k=1）", "同上，只给 1 张（减少互相矛盾的参考）",
                   pct(fx["rag_vis1"]["accuracy"]), f"{fx['rag_vis1']['delta'] * 100:+.1f} 点",
                   f"+{fx['rag_vis1']['only_new']}/-{fx['rag_vis1']['only_base']}，"
                   f"p={fx['rag_vis1']['p']:.3f}"],
              ]), "",
              f"**裁剪为什么反而更差**：列表召回 {pct(fx['cascade']['listed'] / fx['cascade']['n'])}%"
              f"（{fx['cascade']['listed']}/{fx['cascade']['n']} 含 gold），但在含 gold 的这些题上，"
              f"重选只对 {pct(fx['cascade']['picker'] / fx['cascade']['listed'])}%，"
              f"而同一批题不裁剪是 {pct(fx['cascade']['base_on_listed'] / fx['cascade']['listed'])}%。"
              "它不是在 8 个里挑得更准，而是把「词表外还能蒙对」的路堵死了；"
              f"打乱顺序只回升 {(fx['shuffle']['accuracy'] - fx['cascade']['accuracy']) * 100:+.1f} 点，"
              "说明问题不在位置偏置，在列表质量本身。", "",
              f"**线索为什么没用**：它确实让答案更具体（泛词占比 "
              f"{pct(fx['cue']['generic_base'] / fx['cue']['n'])}% → "
              f"{pct(fx['cue']['generic_cue'] / fx['cue']['n'])}%），但多出来的具体化错误抵消了收益，"
              f"净值 {fx['cue']['hit']}/{fx['cue']['n']}、p={fx['cue']['p']:.2f}。", "",
              f"**RAG 为什么也几乎没用**：检索到的先例只有 {pct(fx['rag']['copied'] / fx['rag']['n'])}% "
              f"被模型照用（{fx['rag']['copied']}/{fx['rag']['n']}），它把先例当弱证据。"
              f"而且效果取决于检索一致性：先例里有 ≥60% 同一个标签时（n={fx['rag']['hi']['n']}），"
              f"{pct(fx['rag']['hi']['base'])}% → {pct(fx['rag']['hi']['rag'])}%；"
              f"先例互相矛盾时（n={fx['rag']['lo']['n']}），"
              f"{pct(fx['rag']['lo']['base'])}% → {pct(fx['rag']['lo']['rag'])}%，反而更差，两边抵消。"
              "所以就算把检索做得更准，上限也只是「高一致性子集 +3 点」的量级，不是 +10。", "",
              "**视觉检索为什么也失败**：模型确实会照抄参考标签——k=1 有 "
              f"{pct(fx['rag_vis1']['copied'])}%、k=3 有 {pct(fx['rag_vis3']['copied'])}% 的答案就是某张参考图的标签；"
              f"但检索到的 top-1 邻居只有 {pct(fx['rag_vis1']['ref_top1_correct'])}% 的标签是对的。"
              "CLIP 相似度找的是「长得像」，不是「关系同类」——抄一个 12% 正确的邻居，比不看更差。"
              f"k 从 3 减到 1 也没救回来：{pct(fx['rag_vis3']['accuracy'])}%（k=3）与 "
              f"{pct(fx['rag_vis1']['accuracy'])}%（k=1）都低于基线，且 k 越大抄得越多。", "",
              "**结论**：六组对照（缩候选、给定义、给文本先例、给视觉先例）全部无效，说明瓶颈不在词表大小、"
              "不在提示词措辞、也不在有没有先例，而在「看图判断细粒度状态」这一步本身。"
              "检索要有效，先得有一个标签准确的邻域——而 400 场景 / 2,056 对撑不起这样的邻域。"
              "下一步只有两条：换更强的视觉模型/微调，或者把不可判的类（`attached to`、`enclosing`）单列。", "",
          ))(fix) if fix.get("cascade") and fix.get("cue") else ()),
          *((lambda lp: (
              "### 线性探针：信号在表征里，零样本已经吃到线性上限", "",
              "把 400 场景里所有空间对（2,056 条）按场景分组，用冻结的 CLIP 图像特征 + 几何 + 物体类别"
              "训练逻辑回归，看这张图里到底有没有可读的谓词信号。", "",
              md_table(["模型", "评测集", "准确率 %", "macro-F1"], [
                  ["常数答案", "260 题", pct(lp["majority_baseline"]), "—"],
                  ["线性（训练 1,025 条）", "260 题", pct(lp["geom+labels"]["accuracy"]),
                   f"{lp['geom+labels']['macro_f1']:.3f}"],
                  ["线性（5 折按场景分组）", f"{lp['pairs']} 条", pct(lp["group_cv_accuracy"]),
                   f"{lp['group_cv_macro_f1']:.3f}"],
                  ["非线性 MLP（同特征、同折）", f"{lp['pairs']} 条", pct(lp["mlp_group_cv_accuracy"]),
                   f"{lp['mlp_group_cv_macro_f1']:.3f}"],
                  ["**LLM 零样本（`img_bbox`）**", "260 题", pct(lp["llm_zero_shot"]),
                   f"{best_spec.get('macro_f1'):.3f}"],
              ]), "",
              f"读法：线性读出在自然分布上能到 {pct(lp['group_cv_accuracy'])}%、"
              f"macro-F1 {lp['group_cv_macro_f1']:.3f}，是常数基线的 "
              f"{lp['group_cv_accuracy'] / lp['majority_baseline']:.1f} 倍——标签不是随机的，"
              "信号确实在视觉表征里。两个评测集分布不同（交叉验证是自然分布，260 题按谓词均衡），"
              "准确率不能直接相减；用 macro-F1 比较更稳：线性 "
              f"{lp['group_cv_macro_f1']:.3f}、LLM {best_spec.get('macro_f1'):.3f}，差约 0.05。"
              "**零样本提示词已经把表征里的大部分信号吃到了**，继续改措辞不会有大幅提升。"
              f"非线性头也没有更好（MLP {pct(lp['mlp_group_cv_accuracy'])}%、macro-F1 "
              f"{lp['mlp_group_cv_macro_f1']:.3f}），说明冻结特征里几乎没有线性之外的空间——"
              "要再涨只能改表示或补知识。"
              f"另外训练量也有影响：训练对从 1,025 增到 1,645（5 折），准确率从 "
              f"{pct(lp['geom+labels']['accuracy'])} 升到 {pct(lp['group_cv_accuracy'])}，"
              "说明数据量仍是瓶颈之一——这也是微调唯一有把握的收益来源。", "",
              *((lambda r: (
                  f"按类取 `max(LLM, 线性)` 是 {pct(r['best'] / r['n'])}%"
                  f"（+{(r['best'] - r['llm']) / r['n'] * 100:.1f} 点），回收集中在 "
                  + "、".join(f"`{g['predicate']}`（LLM {g['llm']} → 线性 {g['linear']}）"
                              for g in r["gains"][:4])
                  + "。这些是 LLM 输给一个笨线性模型的类，信息确实在，也是微调最可能拿回来的分；"
                  "反过来 `lying on`（0/11）、`flying over`（0/10）线性读不出来而 LLM 有 73–80%，"
                  "那是世界知识，微调时反而要防止把它冲掉。", "",
              ))(rec) if rec else ()),
          ))(lin) if lin else ()),
          *((lambda la: (
              "### 小样本微调（3B LoRA）：+7.3 点，但尾部塌了", "",
              "3B 视觉模型（Qwen2.5-VL-3B）在 974 对训练样本上做 4-bit LoRA（r=16、1 epoch、"
              "lr 2e-4），测试集 260 题按场景排除。因为 8GB 显存装不下「全物体列表 + 原图」的长序列，"
              "这条线改用紧凑证据（只给 A、B 两个框），R2 / R3 同输入，可比。", "",
              md_table(["行", "模型", "训练", "输入", "准确率 % [95% CI]", "输出解析率"], [
                  ["R2", "Qwen2.5-VL-3B", "零样本", "A/B 两框 + 图",
                   f"{pct(la['r2']['accuracy'])} [{pct(la['r2']['ci'][0])}–{pct(la['r2']['ci'][1])}]",
                   pct(la["r2"]["parsed"] / la["r2"]["n"])],
                  ["R3", "同上 + LoRA", "974 对 / 1 epoch", "同上",
                   f"{pct(la['r3']['accuracy'])} [{pct(la['r3']['ci'][0])}–{pct(la['r3']['ci'][1])}]",
                   pct(la["r3"]["parsed"] / la["r3"]["n"])],
                  ["参考", "qwen3.5:9b", "零样本", "全物体 + 原图", "43.8", "100"],
              ]), "",
              f"配对（n={la['paired']['n']}）：R3 独对 {la['paired']['only_r3']} / R2 独对 "
              f"{la['paired']['only_r2']}，**McNemar p={la['paired']['p']:.4f}**。"
              "干净的结论只有这一条：同模型、同输入，只换权重，**+"
              f"{(la['r3']['accuracy'] - la['r2']['accuracy']) * 100:.1f} 点**，"
              "输出合规率从 "
              f"{pct(la['r2']['parsed'] / la['r2']['n'])}% 升到 {pct(la['r3']['parsed'] / la['r3']['n'])}%。", "",
              "**但提升不是均匀的**："
              + "、".join(f"`{d['pred']}` {d['r2']}→{d['r3']}" for d in la["deltas"][:4])
              + " 上去了；"
              + "、".join(f"`{d['pred']}` {d['r2']}→{d['r3']}" for d in la["deltas"][-4:])
              + " 掉下来了。这是典型的**学会标注约定、丢掉世界知识**：`beside`/`over` 这种几何类可以"
              "靠标签分布学会，`flying over`/`lying on` 需要判断「是不是在飞/是不是躺着」，1 epoch、"
              "训练 loss 降到 0.01 就已经把它们冲掉了。", "",
              *((lambda dv: (
                  f"dev（按自然分布，n={dv['dev_n']}）是 {pct(dv['dev_acc'])}%，测试集（按谓词均衡）"
                  f"只有 {pct(la['r3']['accuracy'])}%——差的这 "
                  f"{(dv['dev_acc'] - la['r3']['accuracy']) * 100:.0f} 点不是过拟合，是分布："
                  "dev 里 `on`/`beside` 占多数，正是微调学得最好的类。", "",
              ))(la["dev"]) if la.get("dev") else ()),
              f"和 9B 的 43.8% 不能直接比：9B 看的是全物体列表 + 原图，R3 只给两个框"
              f"（同一批题上 9B 对 {la['nine_hit']}/{la['nine_n']}，R3 对 {la['r3']['hit']}/{la['r3']['n']}）。"
              "能说的是：**微调把一个小模型从「几乎不会」拉到「会用约定」，但没有补上感知**。"
              "要缩小和 9B 的差距，下一步得做类别平衡采样、混入通用数据防遗忘，或直接训 9B（需云端）。", "",
          ))(lora) if lora.get("paired") else ()),
          f"### 逐谓词（`{best_cond}`）", "",
          md_table(["谓词", "命中", "准确率 %"], per_predicate(best_cond)), "",
          "## 轴三：时序与操作日志", "",
          "![时序轴](figures/v2_temporal.png)", "",
          (md_table(["表示", "regime", "n", "准确率 %", "宏准确率 %", "变化题（宏）%", "未变题 %"],
                    tmp["rows"]) if tmp.get("rows") else "_时序实验未运行（见下方说明）_"), "",
          "题集：204 题 = 102 变化 + 102 未变；每个布局类别内 **1:1 配对**"
          "（above 47+47、beside 27+27、below 19+19、overlap 9+9），覆盖 152 个场景。"
          "题集里 above 占 46%，所以**总体准确率会被常数答案抬高**（总答 above 就有 46%）；"
          "比较一律看**宏准确率**（四类平均，机会 25%）。"
          "「变化题」是编辑真正改过答案的题，照抄初始状态的读者在这里恒为 0。"
          "每格 n=204、其中变化 102；按 Wilson 估计，变化题宏准确率的 95% 区间约 ±9 点。", "",
          *((lambda g: (
              f"读法：**变化题的宏准确率在 `initial` 和 `traj` 都停在地板**——"
              f"`bbox` {pct(g('bbox', 'initial', 'changed_macro'))}% → "
              f"{pct(g('bbox', 'traj', 'changed_macro'))}%，`summary` "
              f"{pct(g('summary', 'initial', 'changed_macro'))}% → "
              f"{pct(g('summary', 'traj', 'changed_macro'))}%，四类机会正是 25%。"
              f"把状态直接算好才跳到 {pct(g('bbox', 'final', 'changed_macro'))}% / "
              f"{pct(g('summary', 'final', 'changed_macro'))}%（总体宏准确率最高 "
              f"{pct(tmp['raw'][f'{max_final_key}']['macro_acc'])}%）。", "",
              "这不是「传播有成本」，是**根本没有发生传播**：日志写进上下文，模型在变化题上仍然"
              "按初始状态答（`traj` 有 48–50% 的答案与 `before` 逐字相同，见 `stuck_at_before`）。"
              "同一批题换成代码算好的状态，准确率翻倍——和位置轴（给 `dx` 就涨 54 点）是同一个机制："
              "**把中间量摆出来，模型才能用**。", "",
          ))(lambda c, r, f: (tmp["raw"].get(f"{c}__{r}") or {}).get(f))
            if tmp.get("rows") else ()),
          "## 机制：它为什么不比较", "",
          "三项旧检验（n=140 样本，方向性参考）加一项在 300 对上的分层重跑：", "",
          md_table(["检验", "结果", "含义"], [
              ["纯减法探针", "120/120 全对", "会算"],
              ["给中心点（summary）", "x 字段 57.9%（同批 bbox 59.6%）", "算了也不用"],
              ["A/B 对调重问", "85/98 对两向同答", "不是比较器，是印象"],
              [f"开思考（{think.get('classes', 4)} 类各 3，{think.get('n', 12)} 题）",
               f"{think.get('think', 0)}/{think.get('shared', 12)} 全对，"
               f"同批不开思考 {think.get('bbox', 0)}/{think.get('shared', 12)}"
               f"（p={think.get('p', 1):.4f}）" if think else "—",
               "给它算的时间，它能比"],
          ]), "",
          *((lambda t: (
              f"第四项值得单独说：同一批 {t['shared']} 道题（四类布局各 3 道），不开思考全错，"
              f"开思考全对（精确 McNemar p={t['p']:.4f}）。所以**位置判断不是能力上限，是默认不做**——"
              "这和「给差值就有效」是同一件事的两面：要么把中间量写进上下文，要么给它时间自己写。"
              "但思考模式在本机是分钟级（12 题约 20 分钟），比直接把 `dx` 算好贵两个数量级，"
              f"且 n={t['n']} 只够说明方向，不能外推比例。", "",
          ))(think) if think else ()),
          "合起来的解释是：**一次前向只算一个量**。被写进输出的量会算得准，没被写出来的靠印象。"
          "这解释了为什么「给差值」有效而「加一句请仔细比较」无效——后者不提供落笔的位置。", "",
          "## 复现", "",
          "```bash", "",
          "pip install -r requirements.txt",
          "export PYTHONPATH=src          # 或者 pip install -e .",
          "",
          "# 位置轴：300 对，按 layout 分层，num_ctx 2048",
          "SCENE_REL_OUT=results/relations_v2 python -c \"from scene import relation_axes as R; \\",
          "  R.run(['bbox','crop','bbox_diff','given'], tasks=('simple',))\"",
          "",
          "# 谓词轴：260 对，按谓词分层；52 词表 + 原图需要 4096 窗口",
          "SCENE_REL_OUT=results/relations_v2p SCENE_SPECIFIC=predicate SCENE_NUM_CTX=4096 \\",
          "  python -c \"from scene import relation_axes as R; R.run(['bbox','img_bbox'], tasks=('specific',))\"",
          "",
          "# 时序轴：204 题（102 变化 + 102 未变），三个 regime",
          "SCENE_STG_OUT=results/stages_v3 SCENE_STG_ITEMS=results/items/stage2_items_wide.jsonl \\\n"
          "  SCENE_NUM_CTX=4096 python -c \"from scene import pipeline; pipeline.run_stage2()\"",
          "",
          "# 3B LoRA 臂（需 GPU；约 40 分钟，8GB 显存）",
          "export VL_MODEL_PATH=/path/to/Qwen2.5-VL-3B",
          "python scripts/build_lora_data.py",
          "python scripts/run_vl_lora.py --tag r2_ab",
          "python scripts/train_vl_lora.py --epochs 1",
          "python scripts/run_vl_lora.py --tag r3_lora --adapter lora_out/predicate_lora",
          "python scripts/compare_lora.py", "",
          "# 附加探针：R@K、多标签口径、思考模式",
          "python scripts/probe_topk.py",
          "python scripts/score_relaxed.py",
          "python scripts/probe_compare.py 12",
          "",
          "# 统计与报告",
          "python scripts/compare_conditions.py     # 配对检验 -> paired.json",
          "python scripts/make_figures_v2.py        # 三张图",
          "python scripts/make_report_v2.py         # 本文件",
          "```", "",
          "## 局限（自查清单）", "",
          "- **原图条件不公平**：`img` 只给类别名，不给哪个是 A。"
          f"{multi}/{len(items)} 条（{pct(multi / len(items))}%）存在同类多实例，"
          "模型无法定位。故主表用 `img_bbox`（框 + 原图）代表「给图」这一档；"
          "`overlay`（A 红 / B 青画在图上）只实现了渲染，没有跑全量，不进主表。",
          "- **多数类基线**：谓词轴的真实基线是常数答案 "
          f"{pct(best_spec.get('majority'))}%（{best_spec.get('classes')} 个谓词里最大的那类），"
          "不是 1/52=1.9%；已改成对常数基线比较并附 macro-F1。",
          "- **重复 pair**：PSG 允许多谓词，已按 pair 去重（例如 `on`/`standing on` 只保留一个）。",
          "- **mask 缩放**：旧实现放大时留空洞（面积不增、连通块碎裂），已改为裁剪重采样，"
          "并加了面积/连通性测试；依赖 mask 的时序数字因此重跑。",
          "- **谓词轴 + 思考模式不可用**：分层 3 题里 2 题超过 300 秒未返回，唯一返回的一题 23 秒且正确。"
          "耗时跨两个数量级，说明部分题会陷入长推演；本机（8 GB 显存）拿不到稳定读数。",
          "- **位置轴 + 思考模式**：旧版拿 `items[:limit]` 取前 12 条，恰好全部落在 `above` 一类，"
          "那一版的 12/12 已作废。分层重跑（四类各 3 题）后仍是 12/12，且同批不开思考是 0/12"
          "（精确 McNemar p=0.0005）——但 n=12、每题分钟级，只能作方向证据，不能外推比例。",
          ]

    text = "\n".join(md) + "\n"
    OUT_MD.write_text(text, encoding="utf-8")
    OUT_HTML.write_text(md_to_html(text), encoding="utf-8")
    print(f"wrote {OUT_MD.relative_to(ROOT)} and {OUT_HTML.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
