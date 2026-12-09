"""LSTID activity on the forecast grid: catalogue loader, slot activity mask,
forward warning targets and the simulated real-time detector state.

A slot is active if any LSTID train overlaps it; each train occupies its
interval [start_time, end_time] in the vespagram catalogue.
"""

from __future__ import annotations

import pickle

import numpy as np
import polars as pl

from .config import Config

SLOT_MINUTES = 15   # default activity bin; callers with a Config pass cfg.grid_minutes


def _epoch_us(times) -> np.ndarray:
    return (pl.Series(times).cast(pl.Datetime("us")).dt.replace_time_zone("UTC")
            .dt.epoch(time_unit="us").to_numpy().astype(np.int64))


CATALOGUE_CONFIDENCE = ("high", "medium")   # the paper's subset of the catalogue


def load_trains(path) -> list[dict]:
    """LSTID trains as records with start_time, end_time and ref_time.
    Reads the released catalogue (trains.csv, Zenodo doi:10.5281/zenodo.23496050),
    keeping CATALOGUE_CONFIDENCE, or a pickled list of such records."""
    if str(path).endswith(".pkl"):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    df = pl.read_csv(path).filter(pl.col("confidence").is_in(CATALOGUE_CONFIDENCE))
    s = df["t_start"].str.to_datetime().to_list()
    e = df["t_end"].str.to_datetime().to_list()
    # ref_time = train midpoint
    return [{"start_time": a, "end_time": b, "ref_time": a + (b - a) / 2}
            for a, b in zip(s, e)]


def _load_roi_spans(pkl_path):
    """Return (records, start_us, end_us): each train's [start_time, end_time]
    in UTC epoch microseconds."""
    records = load_trains(pkl_path)
    if not records:
        raise ValueError(f"No LSTID records in {pkl_path}")
    return (records, _epoch_us([r["start_time"] for r in records]),
            _epoch_us([r["end_time"] for r in records]))


def build_active_slot_mask(pkl_path, slot_minutes=SLOT_MINUTES):
    """Boolean activity per 30-min slot over the whole catalogue span.

    Returns (slot_starts, active) where slot_starts is a polars Datetime series
    of slot left-edges on a regular `slot_minutes` grid, and active[i] is True
    if any train's [start_time, end_time] overlaps slot i.
    """
    _, start_us, end_us = _load_roi_spans(pkl_path)

    slot_us = slot_minutes * 60 * 1_000_000
    grid_lo = (start_us.min() // slot_us) * slot_us
    grid_hi = (end_us.max() // slot_us + 1) * slot_us
    n_slots = int((grid_hi - grid_lo) // slot_us)
    active = np.zeros(n_slots, dtype=bool)

    # mark every slot each ROI interval overlaps (inclusive of both ends)
    lo_idx = np.clip((start_us - grid_lo) // slot_us, 0, n_slots - 1).astype(int)
    hi_idx = np.clip((end_us - grid_lo) // slot_us, 0, n_slots - 1).astype(int)
    for a, b in zip(lo_idx, hi_idx):
        active[a:b + 1] = True

    slot_starts = pl.Series(
        (grid_lo + np.arange(n_slots) * slot_us)
    ).cast(pl.Datetime("us")).dt.replace_time_zone("UTC")
    return slot_starts, active


def density_target_on_grid(pkl_path, grid: pl.Series, horizon_hours: float,
                           slot_minutes=SLOT_MINUTES) -> np.ndarray:
    """For each grid timestamp t, fraction of the N = horizon/slot 30-min slots
    in the FORWARD window [t, t + horizon_hours] that are active.

    The window is forward-looking (the thing we forecast); the driver features
    that predict it remain strictly in the past (lagged in build_dataset), so
    there is no leakage between predictors and target.
    """
    slot_starts, active = build_active_slot_mask(pkl_path, slot_minutes)
    slot_us = slot_minutes * 60 * 1_000_000
    base_us = slot_starts.dt.epoch(time_unit="us").to_numpy().astype(np.int64)
    grid_lo = int(base_us[0])
    n_slots = len(active)
    n_win = int(round(horizon_hours * 60 / slot_minutes))

    # cumulative active count for O(1) window sums
    cum = np.concatenate([[0], np.cumsum(active.astype(np.int64))])

    grid_us = (grid.cast(pl.Datetime("us")).dt.replace_time_zone("UTC")
               .dt.epoch(time_unit="us").to_numpy().astype(np.int64))
    # index of the slot each grid time falls in (t is the window's left edge)
    start_idx = ((grid_us - grid_lo) // slot_us).astype(int)
    out = np.full(len(grid_us), np.nan)
    for i, s in enumerate(start_idx):
        e = s + n_win
        if s < 0 or e > n_slots:      # window falls outside the ROI span
            continue
        out[i] = (cum[e] - cum[s]) / n_win
    return out


def fwd_occurrence_target_on_grid(pkl_path, grid: pl.Series, horizon_hours: float,
                                  slot_minutes=SLOT_MINUTES) -> np.ndarray:
    """Binary forward target: 1 if ANY LSTID is active anywhere in the forward
    window [t, t + horizon_hours], else 0 (NaN where the window runs off the ROI
    span). This is exactly (density_target_on_grid > 0), i.e. the operational
    "will there be >=1 LSTID in the upcoming H hours?" warning. Reusing the same
    active-slot mask keeps it consistent with the density target.
    """
    dens = density_target_on_grid(pkl_path, grid, horizon_hours, slot_minutes)
    out = np.where(np.isnan(dens), np.nan, (dens > 0).astype(float))
    return out


def add_fwd_occurrence_target(feat_cfg: Config, df: pl.DataFrame,
                              horizon_hours: float) -> pl.DataFrame:
    """Attach a `y_fwd` column (1 if >=1 LSTID anywhere in the next H hours) to a
    feature frame keyed on its `time` grid. Rows whose forward window leaves the
    ROI span get NaN and must be dropped before fitting."""
    y = fwd_occurrence_target_on_grid(feat_cfg.roi_pkl, df["time"], horizon_hours,
                                      feat_cfg.grid_minutes)
    return df.with_columns(pl.Series("y_fwd", y))


def fwd_block_target_on_grid(pkl_path, grid: pl.Series, start_hours: float,
                             end_hours: float, slot_minutes=SLOT_MINUTES) -> np.ndarray:
    """Binary target for a DISJOINT forward block: 1 if any LSTID is active in
    [t + start_hours, t + end_hours], else 0 (NaN where the block runs off the
    ROI span). Generalizes fwd_occurrence (which is the [0, H] block) so several
    non-overlapping blocks -- e.g. [0,1], [1,3], [3,6] -- each get their own
    model. Disjoint blocks have much less target autocorrelation than nested
    [0,H] windows, so the persistence baseline stops being a leaky echo.
    """
    slot_starts, active = build_active_slot_mask(pkl_path, slot_minutes)
    slot_us = slot_minutes * 60 * 1_000_000
    grid_lo = int(slot_starts.dt.epoch(time_unit="us").to_numpy().astype(np.int64)[0])
    n_slots = len(active)
    cum = np.concatenate([[0], np.cumsum(active.astype(np.int64))])

    s_off = int(round(start_hours * 60 / slot_minutes))   # block edges in slots
    e_off = int(round(end_hours * 60 / slot_minutes))
    grid_us = (grid.cast(pl.Datetime("us")).dt.replace_time_zone("UTC")
               .dt.epoch(time_unit="us").to_numpy().astype(np.int64))
    base_idx = ((grid_us - grid_lo) // slot_us).astype(int)
    out = np.full(len(grid_us), np.nan)
    for i, b in enumerate(base_idx):
        s, e = b + s_off, b + e_off
        if s < 0 or e > n_slots:      # block falls outside the ROI span
            continue
        out[i] = 1.0 if (cum[e] - cum[s]) > 0 else 0.0
    return out


def nowcast_state(roi_pkl, times, slot_minutes, latency_min, windows_h=(0, 3, 6)):
    """Simulated real-time LSTID detector: what it would have reported at each
    issue time t, given a detection delay of `latency_min`. The latest observable
    slot is the one ending at t - latency (the same state persistence uses).
    Returns {"lstid_last" (window 0) | "lstid_frac<W>h": active fraction over the
    W h ending with that slot} as float arrays; before the catalogue span = 0."""
    slots, active = build_active_slot_mask(roi_pkl, slot_minutes)
    slot_us = slot_minutes * 60 * 1_000_000
    t_us = pl.Series(times).dt.epoch("us").to_numpy()
    j = (t_us - int(slots.dt.epoch("us")[0])) // slot_us - (latency_min // slot_minutes + 1)
    ok = (j >= 0) & (j < len(active))
    csum = np.concatenate([[0.0], np.cumsum(active.astype(float))])
    jc = np.clip(j, 0, len(active) - 1)
    out = {}
    for w in windows_h:
        n = max(1, round(w * 60 / slot_minutes))
        lo = np.clip(jc - n + 1, 0, None)
        frac = (csum[jc + 1] - csum[lo]) / (jc + 1 - lo)
        out["lstid_last" if w == 0 else f"lstid_frac{w:g}h"] = np.where(ok, frac, 0.0)
    return out
