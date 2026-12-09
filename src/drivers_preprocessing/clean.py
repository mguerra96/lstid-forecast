"""Outlier / fill-value handling on the final feature columns.

Cleaning sets bad samples to NaN rather than dropping rows, so the time grid
stays intact and downstream imputation stays a modeling choice. Returns the
cleaned frame plus a per-column count of values removed at each step.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import CleanSpec

log = logging.getLogger(__name__)


def _despike_mad(s: pd.Series, window_minutes: int, n_mad: float) -> pd.Series:
    """Flag points more than n_mad robust deviations from a rolling median."""
    win = f"{window_minutes}min"
    med = s.rolling(win, center=True, min_periods=3).median()
    abs_dev = (s - med).abs()
    # Scaled MAD (~ std for normal data): 1.4826 * median(|x - med|).
    mad = 1.4826 * abs_dev.rolling(win, center=True, min_periods=3).median()
    # Where MAD is ~0 (flat segment) we can't judge a spike -> don't flag.
    flag = (mad > 0) & (abs_dev > n_mad * mad)
    out = s.copy()
    out[flag] = np.nan
    return out


def clean_frame(df: pd.DataFrame, spec: CleanSpec) -> tuple[pd.DataFrame, dict]:
    """Apply fill-value removal, range clipping, and despiking column by column.

    Returns (cleaned_df, removed) where removed[col] = {fill, range, despike}.
    """
    df = df.copy()
    removed: dict[str, dict[str, int]] = {}

    fill_set = set(spec.fill_values)

    for col in df.columns:
        before = df[col].notna()
        stats = {"fill": 0, "range": 0, "despike": 0}

        # 1. Sentinel / fill values -> NaN.
        if fill_set:
            mask = df[col].isin(fill_set)
            stats["fill"] = int(mask.sum())
            df.loc[mask, col] = np.nan

        # 2. Physical range -> values outside bounds become NaN.
        if col in spec.ranges:
            lo, hi = spec.ranges[col]
            mask = pd.Series(False, index=df.index)
            if lo is not None:
                mask |= df[col] < lo
            if hi is not None:
                mask |= df[col] > hi
            stats["range"] = int(mask.sum())
            df.loc[mask, col] = np.nan

        # 3. Rolling-MAD despike.
        ds = spec.despike.get(col)
        if ds and ds.get("enabled", False):
            n_before = df[col].notna().sum()
            df[col] = _despike_mad(
                df[col],
                window_minutes=int(ds.get("window_minutes", 30)),
                n_mad=float(ds.get("n_mad", 10.0)),
            )
            stats["despike"] = int(n_before - df[col].notna().sum())

        total = stats["fill"] + stats["range"] + stats["despike"]
        if total:
            removed[col] = stats
            log.info("[clean] %s: removed %d (fill=%d range=%d despike=%d) of %d",
                     col, total, stats["fill"], stats["range"], stats["despike"],
                     int(before.sum()))

    return df, removed
