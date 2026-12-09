#!/usr/bin/env python
"""Entry point for the LSTID drivers-preprocessing stage.

Usage (from the repo root):
    python scripts/drivers_preprocessing.py                      # all sources
    python scripts/drivers_preprocessing.py --sources omni gfz_ap30
    python scripts/drivers_preprocessing.py --config alt.yaml
"""

import sys
from pathlib import Path

# Make the `src/` packages importable without an editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drivers_preprocessing.preprocess import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
