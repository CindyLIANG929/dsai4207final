#!/usr/bin/env python3
"""Derive the hybrid from `direct` rows and the rule, without new calls.

Why offline: the hybrid is a *fusion rule*, not a second opinion. Asking the model
"do you agree with the checker?" invites sycophancy -- in an earlier run it kept
every layout answer on one condition and overrode every one on another, which is
a prompt artefact, not a capability. The rule below is deterministic:

    layout    the rule owns it. Its positional accuracy beats the model's, so the
              hybrid never contradicts the checker's layout.
    specificity the model owns it. If the model's predicate falls in the checker's
              layout, keep it (this is the "add"); if it falls outside, fall back
              to the checker's generic word (this is the "don't lose").

So the hybrid can only add specificity on top of the rule, and cannot throw away
a layout the rule got right. Costs nothing: it is computed from existing rows.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import coord_only, stage1  # noqa: E402

S1 = ROOT / "results/stage1"


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def dedupe(rows: list[dict]) -> dict[str, dict]:
    latest = {}
    for row in rows:
        key = row["item_id"]
        if row.get("error") and key in latest and not latest[key].get("error"):
            continue
        latest[key] = row
    return latest


def main() -> int:
    knn = coord_only.predict_map()
    # join against the rule rows themselves so the coarse hybrid is identical to
    # the rule by construction, instead of differing by a re-derivation artefact
    rule_by_item = {}
    for path in S1.glob("*__*__rule.jsonl"):
        for row in load(path):
            if not row.get("error"):
                rule_by_item[row["item_id"]] = row
    total = Counter()
    for task in ("coarse", "fine", "semantic"):
        for path in sorted(S1.glob(f"{task}__*__direct.jsonl")):
            condition = path.stem.split("__")[1]
            if condition.endswith("_img") or condition == "labels":
                continue  # the rule cannot read an image, and labels carry no geometry
            rows = dedupe(load(path)).values()
            out = []
            for row in rows:
                if row.get("error"):
                    continue
                item = {
                    "scene_id": row["scene_id"], "subject": row["subject"], "object": row["object"],
                    "gold_fine": row["gold_fine"], "gold_coarse": row["gold_coarse"],
                    "gold_semantic": row.get("gold_semantic"), "task": task,
                }
                known = rule_by_item.get(row["item_id"])
                checker = (known["pred"] if known else None) or \
                    knn.get((row["scene_id"], row["subject"], row["object"])) or row["checker"]
                generic = stage1.GENERIC_ANSWER.get(checker, "unknown")
                llm = row.get("pred")
                row["checker"] = checker

                if task == "semantic":
                    final, decision = llm, "add_action"
                elif task == "coarse":
                    # same answer space, and the rule is the better reader here
                    final = checker
                    decision = "keep" if llm == checker else "keep_over_model"
                else:
                    if llm and stage1.COARSE.get(llm) == checker:
                        final, decision = llm, ("refine" if llm != generic else "keep")
                    else:
                        final, decision = generic, "keep_over_model"

                row.update(pred=final, decision=decision, llm_pred=llm, method="hybrid",
                           rule_pred=generic if task != "coarse" else checker)
                if task == "coarse":
                    row["correct"] = final == item["gold_coarse"]
                elif task == "semantic":
                    row["correct"] = final == item["gold_semantic"]
                else:
                    row["level"] = stage1.level(item["gold_fine"], final)
                    row["correct"] = row["level"] == "exact"
                out.append(row)
                total[decision] += 1

            dest = S1 / f"{task}__{condition}__hybrid.jsonl"
            dest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
            print(f"{task:9s} {condition:9s} n={len(out):3d} {dict(Counter(r['decision'] for r in out))}")

    print("\ndecisions:", dict(total))
    print("hybrid is derived, not queried: zero model calls")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
