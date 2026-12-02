#!/usr/bin/env python3
"""Run stages 2 and 3. Stage 1 lives in scripts/run_relation_axes.py.

    python scripts/run_stages.py stage2
    python scripts/run_stages.py stage3
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import pipeline  # noqa: E402


def main() -> int:
    args = sys.argv[1:] or ["stage2", "stage3"]
    if "stage2" in args:
        pipeline.run_stage2()
    if "stage3" in args:
        pipeline.run_stage3()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
