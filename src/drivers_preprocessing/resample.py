"""Place each (already cleaned) source onto the common time grid."""

from __future__ import annotations

import logging

import pandas as pd

from .config import Config, SourceSpec

log = logging.getLogger(__name__)


def build_grid(cfg: Config, frames: dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
    """Construct the common UTC time grid spanning the loaded sources."""
    if cfg.grid_start == "auto" or cfg.grid_end == "auto":
        mins = [f.index.min() for f in frames.values() if not f.empty]
        maxs = [f.index.max() for f in frames.values() if not f.empty]
        if not mins:
            raise ValueError("no data loaded from any source; cannot build grid")
        auto_start, auto_end = min(mins), max(maxs)

    start = auto_start if cfg.grid_start == "auto" else pd.Timestamp(cfg.grid_start, tz="UTC")
    end = auto_end if cfg.grid_end == "auto" else pd.Timestamp(cfg.grid_end, tz="UTC")
    grid = pd.date_range(start=start, end=end, freq=cfg.cadence, tz="UTC")
    log.info("common grid: %s .. %s @ %s (%d points)",
             grid[0], grid[-1], cfg.cadence, len(grid))
    return grid


def to_grid(df: pd.DataFrame, spec: SourceSpec, grid: pd.DatetimeIndex,
            cadence: str) -> pd.DataFrame:
    """Resample one source onto the grid per its configured method.

    "reindex": source is already at grid cadence -> align to the grid (no fill).
    "ffill":   coarse source -> forward-fill onto the grid, bounded by
               limit_minutes so a long data gap is not silently bridged.
    """
    if df.empty:
        return pd.DataFrame(index=grid, columns=spec.keep.values(), dtype="float64")

    if spec.method == "reindex":
        out = df.reindex(grid)
    elif spec.method == "ffill":
        # Union the source timestamps with the grid, ffill, then keep only grid
        # rows. After the union the spacing is the grid cadence, so we bound the
        # fill by limit_minutes expressed in GRID steps (not source steps): a
        # value is held forward at most limit_minutes past its native sample.
        union = df.index.union(grid)
        filled = df.reindex(union).ffill()
        if spec.limit_minutes is not None:
            # Null out grid points whose nearest preceding native sample is
            # older than limit_minutes (i.e. the fill bridged too long a gap).
            native = pd.Series(df.index, index=df.index).reindex(union).ffill()
            age_min = (union.to_series() - native).dt.total_seconds() / 60.0
            filled = filled.mask(age_min > spec.limit_minutes)
        out = filled.reindex(grid)
    else:
        raise ValueError(f"[{spec.name}] unknown resample method: {spec.method}")

    return out
