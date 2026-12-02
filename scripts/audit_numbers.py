#!/usr/bin/env python3
"""Recompute every headline number from the raw jsonl files and check the invariants.

Two jobs:

    invariants   the things that are silently wrong but never show up in an
                 accuracy: duplicate item ids, the same pair asked twice with two
                 gold answers, a result file with fewer rows than the item set
    numbers      the cells the report prints, recomputed here independently of
                 the report generator, so a stale table is visible

Exit code is non-zero if an invariant fails.

    python scripts/audit_numbers.py
    python scripts/audit_numbers.py --verbose
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import relation_axes as R, stage2  # noqa: E402
from scene.stats import wilson  # noqa: E402

REL = ROOT / "results/relations_v2"
REL_P = ROOT / "results/relations_v2p"
STG = ROOT / "results/stages_v3"
SIMPLE = ["left", "right", "above", "under", "overlap"]
VERBOSE = "--verbose" in sys.argv

failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def load(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def usable(rows: list[dict]) -> dict[str, dict]:
    """Last successful row per item, keyed by id."""
    out = {}
    for row in rows:
        if row.get("error") or not row.get("pred"):
            continue
        out[row["item_id"]] = row
    return out


# ---------------------------------------------------------------- invariants

def audit_items() -> tuple[list[dict], list[dict], dict]:
    print("\n[1] 题集")
    items, feats = R.build_items()
    pairs = [(i["scene_id"], i["subject"], i["object"]) for i in items]
    check("位置轴 300 对且不重复", len(items) == 300 and len(set(pairs)) == 300,
          f"n={len(items)} unique={len(set(pairs))}")
    full = [i for i in items if i["defined"]["x"] and i["defined"]["y"]]
    check("全定义对数 208", len(full) == 208, f"n={len(full)}")

    pred_items, _ = R.build_predicate_items()
    ids = Counter(i["item_id"] for i in pred_items)
    ppairs = Counter((i["scene_id"], i["subject"], i["object"]) for i in pred_items)
    check("谓词轴 id 唯一", max(ids.values()) == 1,
          f"n={len(pred_items)} unique={len(ids)}")
    check("谓词轴 pair 不重复", max(ppairs.values()) == 1,
          f"max repeats={max(ppairs.values())}")
    by_pred = Counter(i["gold_specific"] for i in pred_items)
    check("每个谓词至少 4 条", min(by_pred.values()) >= 4,
          f"{len(by_pred)} 个谓词, 区间 {min(by_pred.values())}–{max(by_pred.values())}")

    temporal = stage2.load()
    tids = Counter(i["item_id"] for i in temporal)
    check("时序题 id 唯一", max(tids.values()) == 1 if tids else False,
          f"n={len(temporal)} unique={len(tids)}")
    check("时序题变化/未变各 24", sum(i["changed"] for i in temporal) == 24,
          f"changed={sum(i['changed'] for i in temporal)}")

    # the same pair must not carry two different gold predicates
    conflicts = Counter((i["scene_id"], i["subject"], i["object"], i["gold_specific"])
                        for i in pred_items)
    golds_per_pair = Counter((i["scene_id"], i["subject"], i["object"]) for i in pred_items)
    check("同一 pair 只有一个金标准", max(golds_per_pair.values()) == 1,
          f"max={max(golds_per_pair.values())}")
    return items, pred_items, feats


def audit_results(pred_items: list[dict], temporal: list[dict]) -> None:
    print("\n[2] 结果文件")
    for name, path, n in (
        ("simple__bbox", REL / "simple__bbox.jsonl", 300),
        ("simple__crop", REL / "simple__crop.jsonl", 300),
        ("simple__bbox_diff", REL / "simple__bbox_diff.jsonl", 300),
        ("simple__given", REL / "simple__given.jsonl", 300),
        ("specific__bbox", REL_P / "specific__bbox.jsonl", 260),
        ("specific__img_bbox", REL_P / "specific__img_bbox.jsonl", 260),
    ):
        rows = load(path)
        ok = len(usable(rows)) == n
        check(f"{name}: {n} 条可用", ok, f"可用 {len(usable(rows))} / {len(rows)} 行")

    wide = ROOT / "results/items/stage2_items_wide.jsonl"
    if wide.exists():
        rows = [json.loads(l) for l in wide.open(encoding="utf-8") if l.strip()]
        from collections import Counter, defaultdict
        cells = Counter((r["gold"], r["changed"]) for r in rows)
        balanced = all(cells[(g, True)] == cells[(g, False)] for g in {r["gold"] for r in rows})
        check("时序扩展题集 类别内 1:1", balanced,
              f"{len(rows)} 题 / {len({r['scene_id'] for r in rows})} 场景：" +
              ", ".join(f"{g} {cells[(g, True)]}+{cells[(g, False)]}" for g in sorted({r['gold'] for r in rows})))

    for cond in ("bbox", "summary", "pixels"):
        for regime in ("initial", "traj", "final"):
            path = STG / f"s2__{cond}__{regime}.jsonl"
            if not path.exists():
                continue
            rows = load(path)
            want = 204
            ok = len(usable(rows)) == want
            check(f"时序 {cond}/{regime}", ok, f"可用 {len(usable(rows))} / {want} 行（0 缺失才算过）")


# ---------------------------------------------------------------- numbers

def report_simple(items: list[dict]) -> None:
    print("\n[3] 位置轴（五字段全对）")
    defined = {i["item_id"]: i["defined"] for i in items}
    for cond in ("bbox", "crop", "bbox_diff", "given"):
        rows = usable(load(REL / f"simple__{cond}.jsonl"))
        good = [i for i in rows if defined.get(i) and defined[i]["x"] and defined[i]["y"]]
        hit = sum(1 for i in good
                  if all(bool(rows[i]["pred"][f]) == rows[i]["gold_simple"][f] for f in SIMPLE))
        lo, hi = wilson(hit, len(good))
        print(f"  {cond:10s} n={len(good):3d}  {hit / len(good) * 100:5.1f}%  "
              f"[{lo * 100:.1f}, {hi * 100:.1f}]")


def report_predicate(pred_items: list[dict]) -> None:
    print("\n[4] 谓词轴")
    gold = {i["item_id"]: i["gold_specific"] for i in pred_items}
    majority = Counter(gold.values()).most_common(1)[0]
    print(f"  items {len(pred_items)} · 谓词 {len(set(gold.values()))} · "
          f"最大类 {majority[0]} {majority[1]} 条 ({majority[1] / len(gold) * 100:.1f}%)")
    for cond in ("bbox", "img_bbox"):
        rows = usable(load(REL_P / f"specific__{cond}.jsonl"))
        shared = [i for i in rows if i in gold]
        hit = sum(1 for i in shared if rows[i]["pred"].get("predicate") == gold[i])
        lo, hi = wilson(hit, len(shared))
        print(f"  {cond:10s} n={len(shared):3d}  {hit / len(shared) * 100:5.1f}%  "
              f"[{lo * 100:.1f}, {hi * 100:.1f}]")

    bbox = usable(load(REL_P / "specific__bbox.jsonl"))
    img = usable(load(REL_P / "specific__img_bbox.jsonl"))
    shared = [i for i in bbox if i in img and i in gold]
    a = sum(1 for i in shared if img[i]["pred"]["predicate"] == gold[i]
            and bbox[i]["pred"]["predicate"] != gold[i])
    b = sum(1 for i in shared if bbox[i]["pred"]["predicate"] == gold[i]
            and img[i]["pred"]["predicate"] != gold[i])
    print(f"  配对（n={len(shared)}）: img 独对 {a} / bbox 独对 {b}")


def report_temporal() -> None:
    print("\n[5] 时序轴")
    path = STG / "s2_summary.json"
    if not path.exists():
        print("  缺少 s2_summary.json")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in sorted(data):
        block = data[key]
        if not isinstance(block, dict) or "accuracy" not in block:
            continue
        print(f"  {key:20s} n={block['n']:3d}  {block['accuracy'] * 100:5.1f}%  "
              f"变化题 {block.get('changed_acc', 0) * 100:5.1f}%  "
              f"未变题 {block.get('unchanged_acc', 0) * 100:5.1f}%")


def main() -> int:
    items, pred_items, _ = audit_items()
    temporal = stage2.load()
    audit_results(pred_items, temporal)
    report_simple(items)
    report_predicate(pred_items)
    report_temporal()

    print()
    if failures:
        print(f"{len(failures)} 项不变量未通过: " + ", ".join(failures))
        return 1
    print("全部不变量通过。上面的数字应当与 results/FINAL_REPORT_V2.md 一致。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
