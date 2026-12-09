#!/usr/bin/env python
"""Entry point for the LSTID drivers-download stage.

Usage (from the repo root):
    python scripts/run_download.py                       # all sources
    python scripts/run_download.py --sources omni gfz    # a subset
    python scripts/run_download.py --config myconfig.yaml
"""

import sys
from pathlib import Path

# Make the `src/` packages importable without an editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drivers_download.download import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
