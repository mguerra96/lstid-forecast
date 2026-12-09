"""Merge gridded sources into one table and build a coverage/QC report."""

from __future__ import annotations

import logging

import pandas as pd

log = logging.getLogger(__name__)


def merge_sources(gridded: dict[str, pd.DataFrame],
                  grid: pd.DatetimeIndex) -> pd.DataFrame:
    """Outer-join all gridded sources on the common grid into one wide table.

    Every source has already been reindexed onto `grid`, so this is a column
    concat. Missing data stays NaN — imputation is left to downstream stages.
    """
    merged = pd.concat(gridded.values(), axis=1)
    merged = merged.reindex(grid)
    merged.index.name = "time"
    return merged


def coverage_report(merged: pd.DataFrame,
                    removed: dict[str, dict[str, int]]) -> pd.DataFrame:
    """Per-column QC: coverage, gaps, and counts removed during cleaning."""
    n = len(merged)
    rows = []
    for col in merged.columns:
        present = int(merged[col].notna().sum())
        rem = removed.get(col, {})
        first = merged[col].first_valid_index()
        last = merged[col].last_valid_index()
        rows.append({
            "feature": col,
            "n_total": n,
            "n_present": present,
            "pct_present": round(100.0 * present / n, 2) if n else 0.0,
            "first_valid": first,
            "last_valid": last,
            "removed_fill": rem.get("fill", 0),
            "removed_range": rem.get("range", 0),
            "removed_despike": rem.get("despike", 0),
        })
    report = pd.DataFrame(rows)
    return report
