#!/usr/bin/env python3
"""Label-free self-check: does swapping A and B predict correctness?"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scene import selfcheck  # noqa: E402


def main() -> int:
    selfcheck.analyse(sys.argv[1] if len(sys.argv) > 1 else "bbox")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
