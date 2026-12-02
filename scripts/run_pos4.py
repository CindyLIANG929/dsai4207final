#!/usr/bin/env python3
"""The simplified positional task: one four-way answer per pair.

    python scripts/run_pos4.py                  # bbox, crop, overlay
    python scripts/run_pos4.py crop overlay     # a subset

Gold is the dominant direction between the two box centres, so a rule is exact by
construction. The question is whether the model can get close when the evidence is
made easy enough.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import relation_axes as R  # noqa: E402


def main() -> int:
    args = [a for a in sys.argv[1:] if a in R.CONDITIONS + ["overlay"]]
    return 0 if R.run_pos4(args or ["bbox", "crop", "overlay"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
