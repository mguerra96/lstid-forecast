"""Local time at the study longitude and the activity grid used by the lag study.

Occurrence is defined as everywhere else: an LSTID is in progress in every grid
slot its train span [start_time, end_time] covers.
"""

from __future__ import annotations

import numpy as np
import polars as pl

from .config import Config
from .density import build_active_slot_mask

# European longitude the detection is centred on (keograms are ~10 E); local
# time = UT + lon/15. Kept explicit so the LT axis is unambiguous in the paper.
CENTRE_LON_DEG = 10.0


def local_time_hour(times: pl.Series) -> pl.Series:
    """Fractional local time (h) at the detection centre longitude. Used for the
    local-time harmonics of every model and for binning."""
    ut = times.dt.hour() + times.dt.minute() / 60.0
    return (ut + CENTRE_LON_DEG / 15.0) % 24.0


def occurrence_grid(cfg: Config, slot_minutes: int | None = None) -> pl.DataFrame:
    """The activity grid (cfg.grid_minutes unless given) as a DataFrame: one row per slot with the slot
    start time, a binary `active` flag (LSTID in progress, span-based), and the
    time coordinates used for climatology binning (year, month, doy, UT hour,
    and approximate local time at the detection centre longitude)."""
    slot_starts, active = build_active_slot_mask(cfg.roi_pkl, slot_minutes or cfg.grid_minutes)
    df = pl.DataFrame({"time": slot_starts, "active": active.astype(np.int8)})
    ut_hour = df["time"].dt.hour() + df["time"].dt.minute() / 60.0
    return df.with_columns([
        df["time"].dt.year().alias("year"),
        df["time"].dt.month().alias("month"),
        df["time"].dt.ordinal_day().alias("doy"),
        ut_hour.alias("ut_hour"),
        local_time_hour(df["time"]).alias("lt_hour"),
    ])
