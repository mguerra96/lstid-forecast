"""Tabular forecast dataset for the logistic baselines.

One row per grid slot (15 min) over the catalogue span. The target y is 1 if an
LSTID train is in progress in the slot. Predictors:

  * driver views: per driver its latest value and trailing means (hours in
    driver_windows_hours), each ending at issue time t (plus any lag_hours), so
    nothing from the forecast window enters;
  * climatology terms: season (annual + semiannual) and local-time (diurnal +
    semidiurnal) harmonics, F10.7 (previous day) and SZA.

Driver columns are z-scored over the whole series only to put them on a common
scale for storage; the models refit their scalers on training folds only.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

from .config import Config


# --------------------------------------------------------------------------- #
# target                                                                        #
# --------------------------------------------------------------------------- #
def load_roi_times(pkl_path) -> list[dt.datetime]:
    from .density import load_trains
    records = load_trains(pkl_path)
    if not records:
        raise ValueError(f"No LSTID ROI records in {pkl_path}")
    return [r["ref_time"] for r in records]


def _round_to_grid(times, minutes: int) -> pl.Series:
    """Round datetimes to the nearest `minutes` (UTC), matching the convention
    used by the catalogue."""
    ts = pl.Series(times).cast(pl.Datetime("us")).dt.replace_time_zone("UTC")
    epoch_min = ts.dt.epoch(time_unit="us") / 1_000_000 / 60
    rounded_min = (epoch_min / minutes).round(0) * minutes
    return (
        (rounded_min * 60 * 1_000_000)
        .cast(pl.Int64)
        .cast(pl.Datetime("us"))
        .dt.replace_time_zone("UTC")
    )


# --------------------------------------------------------------------------- #
# driver rolling means on the grid                                              #
# --------------------------------------------------------------------------- #
def _rolling_on_grid(series: pl.DataFrame, col: str, grid: pl.Series,
                     window_hours: float) -> np.ndarray:
    """`window_hours` trailing rolling mean of series[col], sampled (nearest)
    at each timestamp in `grid`. window_hours == 0 means the last/instantaneous
    value (no averaging). Returns a numpy array aligned with `grid`."""
    step = series["time"][1] - series["time"][0]
    if window_hours <= 0:
        rolled = series.rename({col: "_roll"})
    else:
        window_n = max(1, int(round(dt.timedelta(hours=window_hours) / step)))
        rolled = series.with_columns(
            pl.col(col).rolling_mean(window_size=window_n,
                                     min_samples=1).alias("_roll")
        )
    time_dtype = rolled["time"].dtype
    grid_df = (
        pl.DataFrame({"time": grid}).sort("time")
        .with_columns(pl.col("time").cast(time_dtype))
    )
    joined = grid_df.join_asof(
        rolled.select(["time", "_roll"]), on="time", strategy="nearest"
    )
    return joined["_roll"].to_numpy()


def causal_view(features: pl.DataFrame, cols=("f107", "hp30")) -> pl.DataFrame:
    """Shift columns of the regular 1-min table so each row holds only what was
    known at that minute: F10.7 = the PREVIOUS day's flux (the daily value is
    measured near 20 UT but forward-filled from 00 UT); Hp30 = the last COMPLETED
    30-min interval (GFZ labels it at its start)."""
    shift = {"f107": 24 * 60, "hp30": 30}
    return features.sort("time").with_columns(
        [pl.col(c).shift(shift[c]) for c in cols if c in features.columns])


def _zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    mu, sd = np.nanmean(x), np.nanstd(x)
    return (x - mu) / sd if sd > 0 else x - mu


# --------------------------------------------------------------------------- #
# main build                                                                    #
# --------------------------------------------------------------------------- #
def _window_tag(w: float) -> str:
    """Column suffix for a temporal view: 0 -> 'last', N -> 'mean{N}h'."""
    return "last" if w <= 0 else f"mean{int(w)}h" if float(w).is_integer() else f"mean{w}h"


def build_dataset(cfg: Config, forecast_horizon_hours: float | None = None,
                  windows_hours: list[float] | None = None) -> pl.DataFrame:
    """Build the supervised dataset.

    forecast_horizon_hours / windows_hours override the config when set, so the
    modelling stage can regenerate the driver matrix at other horizons (for the
    lead-time curves) or window sets (for the window diagnostic) without editing
    the YAML. The target column `y` is unaffected by these.
    """
    horizon = (cfg.forecast_horizon_hours if forecast_horizon_hours is None
               else forecast_horizon_hours)
    windows = cfg.driver_windows_hours if windows_hours is None else windows_hours
    features = causal_view(pl.read_parquet(cfg.features_path))

    # --- grid + target ----------------------------------------------------- #
    # The grid spans the catalogue; y marks whether an LSTID train is in progress
    # in each slot (span [start_time, end_time]), the same activity definition
    # as the forward targets and the lag study.
    from .density import build_active_slot_mask
    roi_times = load_roi_times(cfg.roi_pkl)
    rounded = _round_to_grid(roi_times, cfg.grid_minutes)
    t_min, t_max = rounded.min(), rounded.max()
    grid = pl.datetime_range(t_min, t_max, interval=f"{cfg.grid_minutes}m",
                             time_zone="UTC", eager=True)
    grid_us = grid.cast(pl.Datetime("us")).dt.replace_time_zone("UTC")

    # span-based active mask on the (30-min) ROI slot grid, sampled onto our grid
    slot_starts, active = build_active_slot_mask(cfg.roi_pkl, cfg.grid_minutes)
    mask_df = pl.DataFrame({"time": slot_starts,
                            "_active": active.astype(np.int8)})
    y = (pl.DataFrame({"time": grid_us})
         .join(mask_df, on="time", how="left")["_active"]
         .fill_null(0).to_numpy().astype(int))

    out = pl.DataFrame({"time": grid_us, "y": y})

    # --- season / local-time harmonics (properties of the target hour) ----- #
    from .climatology import local_time_hour
    months = grid_us.dt.month().to_numpy()
    hours = local_time_hour(grid_us).to_numpy()   # fractional LT at ~10 E
    harmonic_cols: dict[str, np.ndarray] = {}
    for k in range(1, cfg.season_harmonics + 1):
        harmonic_cols[f"sin_{k}m"] = np.sin(2 * np.pi * k * months / 12)
        harmonic_cols[f"cos_{k}m"] = np.cos(2 * np.pi * k * months / 12)
    for k in range(1, cfg.localtime_harmonics + 1):
        harmonic_cols[f"sin_{k}h"] = np.sin(2 * np.pi * k * hours / 24)
        harmonic_cols[f"cos_{k}h"] = np.cos(2 * np.pi * k * hours / 24)
    out = out.with_columns([pl.Series(n, v) for n, v in harmonic_cols.items()])

    # --- F10.7 (solar-cycle level) + SZA (terminator), no lag -------------- #
    f107 = _rolling_on_grid(features.select(["time", cfg.f107_column]),
                            cfg.f107_column, grid, window_hours=1)
    sza = _rolling_on_grid(features.select(["time", cfg.sza_column]),
                           cfg.sza_column, grid, window_hours=1)
    out = out.with_columns([
        pl.Series("f107", _zscore(f107)),
        pl.Series("sza", _zscore(sza)),
    ])

    # --- driver features: each driver x each temporal view ----------------- #
    # Total lead time for a driver = its response lag + the forecast horizon.
    # We sample the driver at (grid time - total_lag) so every view uses only
    # data available `horizon` hours before the target hour.
    for d in cfg.drivers:
        col_df = features.select(["time", d.column])
        if d.transform == "abs":
            col_df = col_df.with_columns(pl.col(d.column).abs())
        # +1 min: the 1-min sample labelled t covers [t, t+1 min), not yet observed at t
        total_lag = d.lag_hours + horizon
        q_grid = grid.dt.offset_by(f"-{int(round(total_lag * 60)) + 1}m")
        for w in windows:
            vals = _rolling_on_grid(col_df, d.column, q_grid, window_hours=w)
            out = out.with_columns(
                pl.Series(f"{d.name}_{_window_tag(w)}", _zscore(vals))
            )

    return out


def feature_columns(cfg: Config, windows_hours: list[float] | None = None) -> dict[str, list[str]]:
    """Names of the model input columns, grouped, so the modelling stage can
    build climatology-only vs +drivers designs without re-deriving them."""
    windows = cfg.driver_windows_hours if windows_hours is None else windows_hours
    season = [f"{fn}_{k}m" for k in range(1, cfg.season_harmonics + 1)
              for fn in ("sin", "cos")]
    localtime = [f"{fn}_{k}h" for k in range(1, cfg.localtime_harmonics + 1)
                 for fn in ("sin", "cos")]
    driver_cols = [f"{d.name}_{_window_tag(w)}"
                   for d in cfg.drivers for w in windows]
    return {
        "climatology": season + localtime + ["f107", "sza"],
        "drivers": driver_cols,
    }
