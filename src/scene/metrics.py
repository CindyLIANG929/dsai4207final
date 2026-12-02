"""Scoring and aggregation.

Two gaps are reported for every (condition, family) cell:

    expressiveness gap = 1 - oracle_accuracy
        how much the representation itself cannot carry
    model gap         = oracle_accuracy - model_accuracy
        how much of the available information the model failed to use

A single accuracy number hides which of the two dominates, and the fix differs:
one needs a richer representation, the other needs a better reader.
"""

from __future__ import annotations

from collections import defaultdict

FILL_TOL = 0.05
BBOX_TOL = 1.0

BOOL_ANSWER = {"contact", "enclosure", "box_overlap", "occlusion",
               "contact_at", "order_changed", "layer_changed"}
FILL = {"fill", "fill_at"}
COUNT = {"components"}
CHOICE = {"area_compare"}
BBOX = {"bbox_state", "state_at"}
ID_SET = {"diff_ids"}


def score(item: dict, answer: dict | None, error: str | None = None) -> dict:
    """Exact-match scoring with tolerances fixed in advance."""
    if error or not isinstance(answer, dict):
        return {"correct": False, "parse_error": bool(error), "value": None}
    family = item["family"]
    gold = item["gold"]

    if family in BOOL_ANSWER:
        value = str(answer.get("answer", "")).strip().lower()
        # gold is a Python bool for decidable families and the literal string
        # "unknown" for occlusion; both normalise to the same vocabulary.
        expected = gold if isinstance(gold, str) else ("yes" if gold else "no")
        return {"correct": value == expected, "parse_error": False, "value": value}

    if family in FILL:
        try:
            value = float(answer.get("fill_ratio"))
        except (TypeError, ValueError):
            return {"correct": False, "parse_error": True, "value": None}
        return {"correct": abs(value - float(gold)) <= FILL_TOL, "parse_error": False, "value": value}

    if family in COUNT:
        try:
            value = int(answer.get("components"))
        except (TypeError, ValueError):
            return {"correct": False, "parse_error": True, "value": None}
        return {"correct": value == int(gold), "parse_error": False, "value": value}

    if family in CHOICE:
        value = str(answer.get("larger", "")).strip()
        return {"correct": value == gold, "parse_error": False, "value": value}

    if family in BBOX:
        value = answer.get("bbox")
        if not isinstance(value, list) or len(value) != 4:
            return {"correct": False, "parse_error": True, "value": value}
        try:
            nums = [float(v) for v in value]
        except (TypeError, ValueError):
            return {"correct": False, "parse_error": True, "value": value}
        return {"correct": all(abs(a - b) <= BBOX_TOL for a, b in zip(nums, gold)),
                "parse_error": False, "value": nums}

    if family in ID_SET:
        value = answer.get("ids")
        if not isinstance(value, list):
            return {"correct": False, "parse_error": True, "value": value}
        got = sorted({str(v) for v in value})
        return {"correct": got == sorted(gold), "parse_error": False, "value": got}

    return {"correct": False, "parse_error": True, "value": None}


def _mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _round(value, digits=4):
    return None if value is None else round(value, digits)


def aggregate(rows: list[dict], conditions: list[str]) -> dict:
    by_mode = defaultdict(list)
    for row in rows:
        by_mode[(row["condition"], row["mode"], row["family"])].append(row)

    cells = {}
    for condition in conditions:
        families = sorted({row["family"] for row in rows if row["condition"] == condition})
        per_family = {}
        for family in families:
            model_rows = by_mode[(condition, "model", family)]
            oracle_rows = by_mode[(condition, "oracle", family)]
            model = _mean([r["correct"] for r in model_rows])
            orc = _mean([r["correct"] for r in oracle_rows]) if oracle_rows else None
            answered = [r for r in model_rows if r["value"] is not None and r["value"] != "unknown"]
            per_family[family] = {
                "n": len(model_rows) or len(oracle_rows),
                "model_accuracy": _round(model),
                "answered_accuracy": _round(_mean([r["correct"] for r in answered])),
                "coverage": _round(len(answered) / len(model_rows)) if model_rows else None,
                "oracle_accuracy": _round(orc),
                "expressiveness_gap": _round(1 - orc) if orc is not None else None,
                "model_gap": _round(orc - model) if (orc is not None and model is not None) else None,
                "abstention_rate": _round(_mean([r["value"] == "unknown" for r in model_rows
                                                 if r["value"] is not None]) or 0.0),
                "parse_error_rate": _round(_mean([r["parse_error"] for r in model_rows]) or 0.0),
                "prompt_tokens": _round(_mean([r["prompt_tokens"] for r in model_rows]) or 0.0, 1),
                "latency_seconds": _round(_mean([r["latency_seconds"] for r in model_rows]) or 0.0, 3),
            }
        model_rows = [r for r in rows if r["condition"] == condition and r["mode"] == "model"]
        oracle_rows = [r for r in rows if r["condition"] == condition and r["mode"] == "oracle"]
        overall = _mean([r["correct"] for r in model_rows])
        orc_all = _mean([r["correct"] for r in oracle_rows]) if oracle_rows else None
        cells[condition] = {
            "overall_accuracy": _round(overall),
            "overall_oracle": _round(orc_all),
            "mean_prompt_tokens": _round(_mean([r["prompt_tokens"] for r in model_rows]) or 0.0, 1),
            "mean_latency_seconds": _round(_mean([r["latency_seconds"] for r in model_rows]) or 0.0, 3),
            "per_family": per_family,
        }
    return {"cells": cells, "n_rows": len(rows)}


def methods(rows: list[dict], conditions: list[str]) -> dict:
    """Rule / direct LLM / hybrid, compared on the same items.

    `rule` is the deterministic solver (oracle rows), `direct` is the model
    reading the evidence, `hybrid` is the model routing to a tool that the
    interpreter executes. If the hybrid only covered a subset, the other two are
    restricted to that subset -- otherwise the three columns would describe
    different item sets and the comparison would be meaningless.
    """
    by = defaultdict(list)
    for row in rows:
        by[(row["condition"], row["mode"])].append(row)

    result = {}
    for condition in conditions:
        hybrid = by[(condition, "tool")]
        subset = {r["item_id"] for r in hybrid} if hybrid else None

        def acc(mode):
            group = by[(condition, mode)]
            if subset is not None:
                group = [r for r in group if r["item_id"] in subset]
            values = [r["correct"] for r in group]
            return (round(sum(values) / len(values), 4) if values else None), len(values)

        rule, n_rule = acc("oracle")
        direct, n_direct = acc("model")
        hyb, n_hyb = acc("tool")
        result[condition] = {
            "rule": rule, "direct": direct, "hybrid": hyb,
            "n": max(n_rule, n_direct, n_hyb),
            "on_hybrid_subset": subset is not None,
        }
    return result


COMMON_FAMILIES = {"contact", "enclosure", "box_overlap", "area_compare", "occlusion"}


def common_subset(rows: list[dict], conditions: list[str]) -> dict:
    """Head-to-head on the families every text condition can in principle answer.

    fill / components / bbox_state are representation-exclusive: including them
    in one average would reward a condition for the questions it alone can see.
    """
    return aggregate([r for r in rows if r["family"] in COMMON_FAMILIES], conditions)


def by_task(rows: list[dict], conditions: list[str]) -> dict:
    """Split static vs temporal: the same representation can win one and lose the other."""
    # older rows predate the task field, so a missing or null value means static
    static = [r for r in rows if (r.get("task") or "static") == "static"]
    temporal = [r for r in rows if r.get("task") == "temporal"]
    return {
        "static": aggregate(static, conditions) if static else {"cells": {}, "n_rows": 0},
        "temporal": aggregate(temporal, conditions) if temporal else {"cells": {}, "n_rows": 0},
    }
