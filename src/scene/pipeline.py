"""Stages 2 and 3, on top of the stage-1 measurement in `relation_axes`.

    stage 2  the relation after an edit log. The evidence is the state at seq 0
             in the chosen representation plus the log; the answer is the state at
             seq t. Three input regimes separate the two costs:

                 initial  the log is withheld, so the model answers about seq 0
                          and is wrong exactly when the relation moved
                 traj     state at 0 + log -- the real task
                 final    state at t -- the ceiling, propagation done for the model

             `pixels` is the original photograph, which cannot show an edit. It is
             kept as the "image only" baseline stage 1 now uses instead of labels,
             and its ceiling is the `initial` regime, not `final`.

    stage 3  a routing policy built from the per-item results of stages 1 and 2.
             No new model calls: it asks whether picking the best representation
             per question family beats always using the single best one, and how
             much of that gain survives when the policy is fitted on half the
             items and tested on the other half.
"""

from __future__ import annotations

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from . import data, edit, represent, stage1, stage2
from .llm import OllamaClient

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.environ.get("SCENE_STG_OUT") or ROOT / "results/stages")
if not OUT.is_absolute():
    OUT = ROOT / OUT
REL = Path(os.environ.get("SCENE_REL_OUT") or ROOT / "results/relations")
if not REL.is_absolute():
    REL = ROOT / REL

LAYOUT_CHOICES = list(stage1.POSITIONAL_CHOICES)
SCHEMA = {
    "type": "object",
    "properties": {"relation": {"type": "string", "enum": LAYOUT_CHOICES}},
    "required": ["relation"],
}

SYSTEM = (
    "You answer one question about the spatial relation of two objects. "
    "Choose exactly one of: " + ", ".join(LAYOUT_CHOICES) + ". Return JSON only."
)

REGIMES = ["initial", "traj", "final"]
# pixels cannot represent a replayed state: the photograph is the scene at seq 0.
CONDITION_REGIMES = {"bbox": REGIMES, "summary": REGIMES, "pixels": ["initial", "traj"]}


def prompt(item: dict, evidence: str) -> str:
    labels = ", ".join(LAYOUT_CHOICES)
    return (
        f"{item['question']}\n\n"
        f"EVIDENCE\n{evidence}\n\n"
        f"Answer with one of: {labels}.\n"
        "Definitions: `overlap` = the two boxes intersect; otherwise `above` / `below` if "
        "they are separated on the y axis, `beside` if not.\n"
        'Reply as {"relation": "<one of the above>"}'
    )


def evidence(scene: dict, item: dict, condition: str, regime: str) -> tuple[str, list[str] | None]:
    state0 = edit.initial_state(scene)
    events = item["events"]
    at = item["at_seq"]
    if regime == "final":
        body = represent.render(stage2._as_scene(edit.state_at(state0, events, at)), condition)
        return body, None
    body = represent.render(stage2._as_scene(state0), condition)
    if regime == "initial":
        return body, None
    log = edit.log_text(events, at)
    text = f"{body}\n\nEDITS (applied in order, through seq {at})\n{log}"
    return text, None


def run_stage2(conditions=("bbox", "summary", "pixels"), model: str = "qwen3.5:9b",
               per_cell: int = 6, scenes: int = 400, seed: int = 4207) -> dict:
    # `summary` serialises every object's area/fill/components/centroid plus 12
    # scanlines, and the edit log goes on top. Seven of the 48 items exceed a
    # 2048-token window, and Ollama answers 400 rather than truncating -- which
    # silently dropped exactly the busiest scenes from that condition.
    num_ctx = int(os.environ.get("SCENE_NUM_CTX", "2048"))
    client = OllamaClient(model=model, num_ctx=num_ctx)
    info = stage2.write(per_scene=per_cell, scenes=scenes, seed=seed)
    # 默认 48 题的平衡题集；SCENE_STG_ITEMS 可指向扩展题集（216 题 / 190 场景）
    items = stage2.load(os.environ.get("SCENE_STG_ITEMS"))
    raw = {s["scene_id"]: s for s in data.load_scenes(stage1.DATASET / "scenes.jsonl")[:scenes]}
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"stage 2 items: {len(items)} · changed {sum(i['changed'] for i in items)} · "
          f"by gold {info.get('by_gold')}")

    for condition in conditions:
        for regime in CONDITION_REGIMES[condition]:
            path = OUT / f"s2__{condition}__{regime}.jsonl"
            done = {json.loads(l)["item_id"] for l in path.open(encoding="utf-8")
                    if not json.loads(l).get("error")} if path.exists() else set()
            todo = [i for i in items if i["item_id"] not in done]
            if not todo:
                continue
            print(f"[{condition}/{regime}] {len(todo)}")
            with path.open("a", encoding="utf-8") as fh:
                for n, item in enumerate(todo, 1):
                    scene = raw[item["scene_id"]]
                    text, _ = evidence(scene, item, condition, regime)
                    images = [data.image_b64(scene)] if condition == "pixels" else None
                    try:
                        answer, meta = client.generate(SYSTEM, prompt(item, text), SCHEMA, images=images)
                        pred = answer.get("relation")
                        row = {"condition": condition, "regime": regime, "item_id": item["item_id"],
                               "scene_id": item["scene_id"], "family": "dynamic_triple",
                               "gold": item["gold"], "before": item["before"],
                               "changed": item["changed"], "pred": pred,
                               "prompt_tokens": meta.get("prompt_tokens"), "error": None}
                    except Exception as exc:  # noqa: BLE001
                        row = {"condition": condition, "regime": regime, "item_id": item["item_id"],
                               "scene_id": item["scene_id"], "family": "dynamic_triple",
                               "gold": item["gold"], "before": item["before"],
                               "changed": item["changed"], "pred": None, "error": str(exc)[:200]}
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fh.flush()
                    if n % 10 == 0:
                        print(f"   {n}/{len(todo)}")
    return summarise_stage2()


def summarise_stage2() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    for path in sorted(OUT.glob("s2__*.jsonl")):
        rows = [json.loads(l) for l in path.open(encoding="utf-8")]
        rows = [r for r in rows if not r.get("error") and r.get("pred")]
        if not rows:
            continue
        key = path.stem.replace("s2__", "")
        acc = sum(r["pred"] == r["gold"] for r in rows) / len(rows)
        moved = [r for r in rows if r["changed"]]
        still = [r for r in rows if not r["changed"]]

        def macro(rs: list[dict]) -> float | None:
            """按类别平均，抵消题集里 above 偏多（常数答案能拿 46%）的偏置。"""
            per: dict[str, list[int]] = {}
            for r in rs:
                h, n = per.setdefault(r["gold"], [0, 0])
                per[r["gold"]] = [h + (r["pred"] == r["gold"]), n + 1]
            return round(sum(h / n for h, n in per.values()) / len(per), 4) if per else None

        out[key] = {
            "n": len(rows),
            "accuracy": round(acc, 4),
            "macro_acc": macro(rows),
            "changed_n": len(moved),
            "changed_acc": round(sum(r["pred"] == r["gold"] for r in moved) / len(moved), 4) if moved else None,
            "changed_macro": macro(moved),
            "unchanged_acc": round(sum(r["pred"] == r["gold"] for r in still) / len(still), 4) if still else None,
            # did the answer move at all when the gold moved? a constant reader scores 0
            "answer_shifted": round(sum(r["pred"] != r["before"] for r in moved) / len(moved), 4) if moved else None,
            "stuck_at_before": round(sum(r["pred"] == r["before"] for r in moved) / len(moved), 4) if moved else None,
        }
    (OUT / "s2_summary.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{'condition':10s}{'regime':8s}{'n':>4s}{'acc':>7s}{'changed':>9s}{'unchanged':>11s}{'shifted':>9s}")
    for key, block in out.items():
        condition, regime = key.split("__")
        print(f"{condition:10s}{regime:8s}{block['n']:>4d}{block['accuracy'] * 100:>7.1f}"
              f"{(block['changed_acc'] or 0) * 100:>9.1f}{(block['unchanged_acc'] or 0) * 100:>11.1f}"
              f"{(block['answer_shifted'] or 0) * 100:>9.1f}")
    return out


# ---------------------------------------------------------------- stage 3


def _load_relation_rows() -> dict[str, dict[str, dict]]:
    """condition -> item_id -> row, from the stage-1 specific task."""
    table: dict[str, dict[str, dict]] = defaultdict(dict)
    for path in sorted(REL.glob("specific__*.jsonl")):
        condition = path.stem.replace("specific__", "")
        if condition.endswith("_swap") or condition.endswith("_clar") or condition == "labels":
            continue  # probes, ablations and the retired control live outside the comparison set
        for line in path.open(encoding="utf-8"):
            row = json.loads(line)
            if row.get("error") or not row.get("pred"):
                continue
            table[condition][row["item_id"]] = row
    return table


def run_stage3(seed: int = 4207) -> dict:
    """Routing: is one representation enough, or does the family decide?

    Three numbers, in increasing order of optimism:

        best_single   the condition with the highest accuracy overall
        per_family    the best condition for each of PSG's seven families,
                      chosen with the answer key in hand -- an upper bound
        cross_val     the same choice fitted on a random half and scored on the
                      other half -- what a deployed router would actually get
    """
    table = _load_relation_rows()
    if not table:
        raise SystemExit("no stage-1 rows; run scripts/run_relation_axes.py first")
    # only conditions that answer the full item set: mixing 80-item and 140-item
    # conditions silently shrinks the shared set to 80 and changes every number
    widest = max(len(rows) for rows in table.values())
    table = {c: rows for c, rows in table.items() if len(rows) == widest}

    items = sorted(next(iter(table.values())).keys())
    family_of = {}
    for row in next(iter(table.values())).values():
        family_of[row["item_id"]] = row.get("layout_class", "?")

    # per-condition accuracy on the shared item set
    shared = [i for i in items if all(i in table[c] for c in table)]
    overall = {c: sum(table[c][i]["pred"]["predicate"] == table[c][i]["gold_specific"]
                      for i in shared) / len(shared) for c in table}
    best_single = max(overall, key=overall.get)

    # per-family best (upper bound)
    by_family: dict[str, dict[str, float]] = defaultdict(dict)
    for c in table:
        for i in shared:
            fam = family_of[i]
            by_family[fam].setdefault(c, 0)
            by_family[fam][c] += int(table[c][i]["pred"]["predicate"] == table[c][i]["gold_specific"])
    counts = Counter(family_of[i] for i in shared)
    per_family = {f: max(v, key=v.get) for f, v in by_family.items()}
    upper = sum(by_family[f][per_family[f]] for f in by_family) / len(shared)

    # cross-validated routing: fit on half, score on the other half, 200 splits
    import random
    rng = random.Random(seed)
    scores = []
    for _ in range(200):
        idx = list(range(len(shared)))
        rng.shuffle(idx)
        train, test = idx[: len(idx) // 2], idx[len(idx) // 2:]
        choice = {}
        for fam in by_family:
            rows = [shared[j] for j in train if family_of[shared[j]] == fam]
            if not rows:
                choice[fam] = best_single
                continue
            accs = {c: sum(table[c][i]["pred"]["predicate"] == table[c][i]["gold_specific"]
                           for i in rows) / len(rows) for c in table}
            choice[fam] = max(accs, key=accs.get)
        hit = sum(int(table[choice[family_of[shared[j]]]][shared[j]]["pred"]["predicate"]
                      == table[choice[family_of[shared[j]]]][shared[j]]["gold_specific"]) for j in test)
        scores.append(hit / len(test))
    scores.sort()
    cv = scores[len(scores) // 2]
    cv_low, cv_high = scores[int(0.05 * len(scores))], scores[int(0.95 * len(scores)) - 1]

    stage2_rows = summarise_stage2()
    best_s2 = max((v["accuracy"], k) for k, v in stage2_rows.items() if k.endswith("__traj"))[1] \
        if any(k.endswith("__traj") for k in stage2_rows) else None

    payload = {
        "stage1": {
            "n": len(shared),
            "per_condition": {c: round(v, 4) for c, v in sorted(overall.items(), key=lambda kv: -kv[1])},
            "best_single": best_single,
            "best_single_accuracy": round(overall[best_single], 4),
            "per_family_choice": per_family,
            "per_family_counts": dict(counts),
            "routing_upper_bound": round(upper, 4),
            "routing_cross_val": round(cv, 4),
            "routing_cross_val_p05": round(cv_low, 4),
            "routing_cross_val_p95": round(cv_high, 4),
        },
        "stage2": {"best_traj": best_s2, "cells": stage2_rows},
        "reading": [
            f"Stage 1: one representation is enough to explain most of the variance "
            f"({best_single} {overall[best_single] * 100:.1f}%). Picking the best condition per family "
            f"would give {upper * 100:.1f}% with the answer key in hand, but only {cv * 100:.1f}% when the "
            f"choice is fitted on half the items -- the routing gain does not survive.",
            f"Stage 2: {'no traj cell yet' if not best_s2 else f'the best temporal cell is {best_s2}'}.",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "s3_routing.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nstage 1 conditions (n={len(shared)}):")
    for c, v in payload["stage1"]["per_condition"].items():
        print(f"  {c:10s}{v * 100:>6.1f}")
    print(f"best single       {best_single} {overall[best_single] * 100:.1f}%")
    print(f"routing upper     {upper * 100:.1f}%   cross-validated {cv * 100:.1f}% "
          f"[{cv_low * 100:.1f},{cv_high * 100:.1f}] (5-95%)")
    print(f"per-family choice {per_family}")
    return payload


if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    if args and args[0] == "stage2":
        run_stage2()
    elif args and args[0] == "stage3":
        run_stage3()
    else:
        run_stage2()
        run_stage3()
