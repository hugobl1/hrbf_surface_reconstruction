#!/usr/bin/env python3
"""Run the official Tanks and Temples training-set evaluation toolbox.

The bundled toolbox adapts mesh input and Open3D registration. This wrapper
passes all arguments directly to its entry point.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_EVALUATOR = (
    ROOT / "third_party" / "tanks_and_temples_evaluation" / "run.py"
)


def main() -> None:
    if not OFFICIAL_EVALUATOR.is_file():
        raise SystemExit(
            "Official Tanks and Temples evaluator not found at "
            f"{OFFICIAL_EVALUATOR}"
        )
    os.execv(
        sys.executable,
        [sys.executable, str(OFFICIAL_EVALUATOR), *sys.argv[1:]],
    )


if __name__ == "__main__":
    main()
