"""Build the 15-min forecast dataset for the logistic baselines.

    python scripts/drivers_features.py
    python scripts/drivers_features.py --config my.yaml

Writes data/processed/forecast_dataset.parquet (target `y`, climatology terms,
driver views) and forecast_columns.json (which columns are climatology vs drivers).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from drivers_features.build import build_dataset, feature_columns  # noqa: E402
from drivers_features.config import load_config  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None,
                        help="path to drivers_features.yaml")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    df = build_dataset(cfg)
    cfg.out_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(cfg.out_path)

    cols = feature_columns(cfg)
    sidecar = cfg.out_path.with_name("forecast_columns.json")
    with open(sidecar, "w", encoding="utf-8") as fh:
        json.dump(cols, fh, indent=2)

    n, n_pos = df.height, int(df["y"].sum())
    print(f"Built {n} rows on a {cfg.grid_minutes}-min grid, "
          f"{n_pos} active ({n_pos / n:.2%})")
    print(f"Saved -> {cfg.out_path}")
    print(f"Saved -> {sidecar}")


if __name__ == "__main__":
    main()
