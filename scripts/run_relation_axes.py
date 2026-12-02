#!/usr/bin/env python3
"""Run the two relation axes on the same object pairs."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import relation_axes  # noqa: E402


def main() -> int:
    argv = sys.argv[1:]
    per_class = relation_axes.PER_CLASS
    if "--per-class" in argv:
        i = argv.index("--per-class")
        per_class = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2:]
    args = [a for a in argv if a in relation_axes.CONDITIONS + relation_axes.CONTROL
            or a.endswith("_swap")]
    return relation_axes.run(args or relation_axes.CONDITIONS, per_class=per_class)


if __name__ == "__main__":
    raise SystemExit(main())
