"""Load raw per-source Parquet and write the merged processed table."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .config import Config, SourceSpec

log = logging.getLogger(__name__)


def load_source(cfg: Config, spec: SourceSpec) -> pd.DataFrame:
    """Load and concat all Parquet files for one source.

    Returns a frame indexed by a tz-aware UTC DatetimeIndex with the kept
    columns renamed to their final feature names. Empty frame if no files.
    """
    src_dir = cfg.input_dir / spec.dir
    files = sorted(src_dir.glob(spec.glob))
    if not files:
        log.warning("[%s] no files matching %s in %s", spec.name, spec.glob, src_dir)
        return pd.DataFrame()

    frames = [pd.read_parquet(f) for f in files]
    df = pd.concat(frames, ignore_index=True)

    if spec.drop_cols:
        df = df.drop(columns=[c for c in spec.drop_cols if c in df.columns])

    # Time -> UTC DatetimeIndex.
    df[spec.time_col] = pd.to_datetime(df[spec.time_col], utc=True)
    df = df.set_index(spec.time_col).sort_index()
    df = df[~df.index.duplicated(keep="first")]

    # Keep + rename to final feature names.
    missing = [c for c in spec.keep if c not in df.columns]
    if missing:
        log.warning("[%s] missing expected columns: %s", spec.name, missing)
    present = {raw: new for raw, new in spec.keep.items() if raw in df.columns}
    df = df[list(present)].rename(columns=present)

    log.info("[%s] loaded %d files, %d rows, %s .. %s",
             spec.name, len(files), len(df),
             df.index.min(), df.index.max())
    return df


def write_output(cfg: Config, merged: pd.DataFrame) -> None:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(cfg.output_file)
    log.info("wrote merged table: %s (%d rows, %d cols)",
             cfg.output_file, len(merged), merged.shape[1])


def write_coverage(cfg: Config, report: pd.DataFrame) -> None:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    report.to_csv(cfg.coverage_report, index=False)
    log.info("wrote coverage report: %s", cfg.coverage_report)
