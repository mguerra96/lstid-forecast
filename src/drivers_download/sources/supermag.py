"""SuperMAG indices (SME, SML, SMU, SMR) at native 1-minute cadence.

Uses the official JHU/APL `supermag-api` package
(`SuperMAGGetIndices`). A registered SuperMAG userid is required.

Data are requested in <=14-day chunks (the indices endpoint limits the
extent per request) but assembled and written one Parquet file per calendar
YEAR into data/raw/supermag/. Native cadence (1 min) is preserved.
"""

from __future__ import annotations

import time
from datetime import date, timedelta

import pandas as pd

from ..config import Config, supermag_userid_is_set
from ..utils import already_done, log

SOURCE = "supermag"
# The indices endpoint rejects extents near a month; 14 days is safely under
# the limit (a month at 31 days returns status=0).
MAX_CHUNK_DAYS = 14
# A chunk can fail transiently (status=0); retry a few times before giving up
# on the whole year.
CHUNK_RETRIES = 4
CHUNK_BACKOFF_S = 8.0


def _year_chunks(year: int, start: date, end: date):
    """Yield (chunk_start_date, n_days) of <=MAX_CHUNK_DAYS within the year,
    clamped to [start, end]."""
    y_start = max(start, date(year, 1, 1))
    y_end = min(end, date(year, 12, 31))
    cur = y_start
    while cur <= y_end:
        chunk_end = min(cur + timedelta(days=MAX_CHUNK_DAYS - 1), y_end)
        n_days = (chunk_end - cur).days + 1
        yield cur, n_days
        cur = chunk_end + timedelta(days=1)


def download(cfg: Config) -> None:
    if not supermag_userid_is_set(cfg):
        log.error(
            "[supermag] userid not set — fill `supermag.userid` in config.yaml "
            "or set the SUPERMAG_USERID env var. Skipping SuperMAG."
        )
        return

    try:
        # SuperMAGGetIndices lives in the supermag_api.supermag_api submodule;
        # it is NOT re-exported at the package top level.
        from supermag_api.supermag_api import SuperMAGGetIndices
    except ImportError:
        log.error(
            "[supermag] `supermag-api` not installed. "
            "Install with: pip install supermag-api. Skipping SuperMAG."
        )
        return

    out_dir = cfg.source_dir(SOURCE)
    # Flags string for the indices endpoint: request the configured indices.
    # The API accepts a comma-joined list of index keys (e.g. 'sme,sml,smu,smr').
    indices_arg = ",".join(cfg.supermag_indices)

    for year in cfg.years:
        out = out_dir / f"supermag_indices_{year:04d}.parquet"
        if already_done(out):
            log.info("[supermag] %s exists — skipping", out.name)
            continue

        # The indices endpoint rejects extents of ~a month (status=0); ~14 days
        # works. Fetch the year in <=MAX_CHUNK_DAYS windows and concatenate.
        log.info("[supermag] fetching %04d", year)
        frames = []
        failed = False
        for chunk_start, n_days in _year_chunks(year, cfg.start, cfg.end):
            start_list = [chunk_start.year, chunk_start.month,
                          chunk_start.day, 0, 0]
            extent = n_days * 86400

            # Retry transient chunk failures (status=0) before abandoning the
            # whole year — one flaky window shouldn't cost the entire year.
            status, data = 0, None
            for attempt in range(1, CHUNK_RETRIES + 1):
                status, data = SuperMAGGetIndices(
                    cfg.supermag_userid, start_list, extent, indices_arg,
                    FORMAT="dataframe",
                )
                if status == 1:
                    break
                log.warning("[supermag] chunk %s (+%d days) status=%s "
                            "(attempt %d/%d)", chunk_start.isoformat(), n_days,
                            status, attempt, CHUNK_RETRIES)
                if attempt < CHUNK_RETRIES:
                    time.sleep(CHUNK_BACKOFF_S * attempt)

            if status != 1:
                log.error("[supermag] giving up on %04d: chunk %s (+%d days) "
                          "failed after %d attempts (status=%s)", year,
                          chunk_start.isoformat(), n_days, CHUNK_RETRIES, status)
                failed = True
                break
            part = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
            if not part.empty:
                frames.append(part)

        if failed or not frames:
            if not frames:
                log.warning("[supermag] no data for %04d", year)
            continue

        df = pd.concat(frames, ignore_index=True)
        # Normalise the SuperMAG 'tval' (Unix epoch seconds) to a UTC 'time'
        # column for consistency with the other sources.
        if "tval" in df.columns:
            df.insert(0, "time", pd.to_datetime(df["tval"], unit="s", utc=True))
        df.to_parquet(out, index=False)
        log.info("[supermag] wrote %s (%d rows)", out.name, len(df))
