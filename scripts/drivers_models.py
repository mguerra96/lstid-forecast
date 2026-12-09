"""Logistic baselines (climatology; climatology + drivers) for the LSTID warning.

    python scripts/drivers_models.py --fwd 3 6                 # paper baselines
    python scripts/drivers_models.py --fwd 3 6 --nowcast 15 60 # + detector state

--fwd: P(>=1 LSTID in [t, t+H]) for each H, rolling-origin CV. Writes
data/models/fwd_occurrence_leadtime.csv and logistic_predictions_fwd.parquet.
--nowcast MIN: climatology + drivers + the LSTID state a real-time detector would
report MIN minutes late (latest, 3 h and 6 h active fraction); writes
logistic_predictions_fwd_now<MIN>.parquet.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from drivers_features.config import load_config as load_feature_config  # noqa: E402
from drivers_features.density import add_fwd_occurrence_target, nowcast_state  # noqa: E402
from drivers_models.config import load_config  # noqa: E402
from drivers_models.occurrence import load_dataset, run_cv, summarize  # noqa: E402


def _print(df: pl.DataFrame):
    print(df.to_pandas().to_string(index=False, float_format=lambda v: f"{v:.4f}"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fwd", type=float, nargs="+", required=True, metavar="H",
                        help="warning horizons in hours")
    parser.add_argument("--nowcast", type=int, nargs="*", default=None, metavar="MIN",
                        help="add the detector state reported MIN minutes late")
    args = parser.parse_args(argv)

    cfg, feat_cfg = load_config(None), load_feature_config(None)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    df, cols = load_dataset(cfg)

    if args.nowcast:
        variant = "climatology_plus_drivers_plus_nowcast"
        ncfg = replace(cfg, variants={variant: ["climatology", "drivers", "nowcast"]})
        for lat in args.nowcast:
            st = nowcast_state(feat_cfg.roi_pkl, df["time"], feat_cfg.grid_minutes, lat)
            dfn = df.with_columns([pl.Series(k, v) for k, v in st.items()])
            colsn = {**cols, "nowcast": list(st)}
            preds = []
            for h in args.fwd:
                out = run_cv(ncfg, add_fwd_occurrence_target(feat_cfg, dfn, h), colsn)
                preds.append(out["predictions"].with_columns(pl.lit(h).alias("horizon_h")))
                print(f"detector state {lat} min late, H={h} h:")
                _print(summarize(out["results"]))
            pl.concat(preds).write_parquet(cfg.out_dir / f"logistic_predictions_fwd_now{lat}.parquet")
        return

    rows, preds = [], []
    for h in args.fwd:
        out = run_cv(cfg, add_fwd_occurrence_target(feat_cfg, df, h), cols)
        rows.append(summarize(out["results"]).with_columns(pl.lit(h).alias("horizon_h")))
        preds.append(out["predictions"].with_columns(pl.lit(h).alias("horizon_h")))
    pl.concat(preds).write_parquet(cfg.out_dir / "logistic_predictions_fwd.parquet")
    fwd = pl.concat(rows)
    fwd.write_csv(cfg.out_dir / "fwd_occurrence_leadtime.csv")
    print("\n=== Warning P(>=1 LSTID in [t, t+H]), rolling-origin, mean over folds ===")
    _print(fwd)


if __name__ == "__main__":
    main()
