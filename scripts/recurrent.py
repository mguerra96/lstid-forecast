"""GRU warning with rolling-origin cross-validation on the 15-min grid.

    python scripts/recurrent.py --fwd 3 6                 # P(>=1 LSTID in [t, t+H])
    python scripts/recurrent.py --fwd 3 --lead 1          # window [t+1 h, t+4 h]
    python scripts/recurrent.py --fwd 3 6 --nowcast 15    # + detector state 15 min late
    python scripts/recurrent.py --fwd 3 6 --add sme sym_h # driver selection (Table S4)

Writes recurrent_<kind>.csv (mean over folds), recurrent_<kind>_cv_folds.csv,
the out-of-fold predictions gru_predictions_<kind>.parquet and every fold's model
(gru_models/*.pt) to the models output directory (add_<names>/ for --add).
Setup: drivers Hp30, E_KL, IMAGE IE plus climatology, 24-h lookback (96 slots),
hidden size 48, early stopping and beta calibration on the last 15% of training.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from drivers_features.config import load_config as load_feature_config  # noqa: E402
from drivers_models.config import load_config  # noqa: E402
from drivers_models.recurrent import run_recurrent_cv  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fwd", type=float, nargs="+", required=True, metavar="H",
                   help="warning horizons in hours")
    p.add_argument("--lookback-h", type=float, default=24.0, help="lookback in hours")
    p.add_argument("--epochs", type=int, default=12, help="max; early stopping")
    p.add_argument("--lead", type=float, default=0.0,
                   help="the window starts at t + LEAD h (lead-time test)")
    p.add_argument("--nowcast", type=int, default=None, metavar="MIN",
                   help="add the LSTID state a real-time detector would report MIN "
                        "minutes late as an input")
    p.add_argument("--add", nargs="*", default=[],
                   help="extra driver columns; writes to <out_dir>/add_<names>/")
    args = p.parse_args(argv)

    cfg, fcfg = load_config(None), load_feature_config(None)
    out = cfg.out_dir / ("add_" + "_".join(args.add)) if args.add else cfg.out_dir
    model_dir = out / "gru_models"
    model_dir.mkdir(parents=True, exist_ok=True)
    kind = "fwd" if not args.lead else f"fwd_lead{args.lead:g}"
    if args.nowcast is not None:
        kind += f"_now{args.nowcast}"

    runs, preds = [], []
    for h in args.fwd:
        res, pred = run_recurrent_cv(
            cfg, fcfg.features_path, fcfg.roi_pkl, fcfg.grid_minutes, h,
            lookback=round(args.lookback_h * 60 / fcfg.grid_minutes), epochs=args.epochs,
            save_dir=model_dir, tag=f"{kind}_H{h:g}", lead_hours=args.lead,
            nowcast_min=args.nowcast, add=tuple(args.add))
        runs.append(res.with_columns(pl.lit(h).alias("horizon_h")))
        preds.append(pred.with_columns(pl.lit(h).alias("horizon_h")))
        pl.concat(preds).write_parquet(out / f"gru_predictions_{kind}.parquet")
        print(f"H={h}h:\n" + res.drop("fold").mean().to_pandas().to_string(index=False),
              flush=True)
    folds = pl.concat(runs)
    folds.write_csv(out / f"recurrent_{kind}_cv_folds.csv")
    summary = folds.drop("fold", "model").group_by("horizon_h").mean().sort("horizon_h")
    summary.write_csv(out / f"recurrent_{kind}.csv")
    print("\n=== GRU warning (mean over folds) ===\n"
          + summary.to_pandas().to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
