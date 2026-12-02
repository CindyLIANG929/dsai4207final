#!/usr/bin/env python3
"""One-command reproduction: features -> items -> oracle+model -> analysis -> report.

    python scripts/run_all.py --limit 8      # quick pass
    python scripts/run_all.py                # full 232 items x 4 conditions

Steps that already have outputs are skipped unless --force is given, so this is
safe to re-run after an interruption.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def step(label: str, args: list[str], force: bool = False, guard: Path | None = None) -> None:
    if guard and guard.exists() and not force:
        print(f"[skip] {label} ({guard.name} exists)")
        return
    print(f"[run ] {label}")
    result = subprocess.run([PY, *args], cwd=ROOT, env={"PYTHONPATH": "src", **__import__("os").environ})
    if result.returncode != 0:
        raise SystemExit(f"step failed: {label}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--conditions", nargs="+", default=["bbox", "mask", "summary", "pixels"])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    step("features", ["-c", "import sys;sys.path.insert(0,'src');from scene.data import build_all;build_all()"],
         force=args.force, guard=ROOT / "data/features.json")
    step("items", ["-c", "import sys;sys.path.insert(0,'src');from scene.items import write_items;print(write_items())"],
         force=args.force, guard=ROOT / "results/items/items.jsonl")
    step("temporal items",
         ["-c", "import sys;sys.path.insert(0,'src');from scene.temporal import write;print(write())"],
         force=args.force, guard=ROOT / "results/items/temporal_items.jsonl")

    run_args = ["scripts/run.py", "--conditions", *args.conditions]
    if args.limit:
        run_args += ["--limit", str(args.limit)]
    step("experiment", run_args, force=True)
    step("analysis", ["scripts/analyze.py"], force=True)
    step("report", ["scripts/make_report.py"], force=True)
    print("\nDone. Open results/report.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
