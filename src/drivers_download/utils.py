"""Shared helpers for source downloaders: chunking, caching, HTTP, logging."""

from __future__ import annotations

import logging
import time
from datetime import date
from pathlib import Path

import requests

log = logging.getLogger("lstid")


def fmt_deg(value: float) -> str:
    """Format a latitude/altitude for use in a column name.

    Whole numbers render without a decimal (47.0 -> '47'); fractional values
    keep the decimal with '.' replaced by 'p' so it's a safe identifier
    (47.5 -> '47p5'). Avoids silently truncating 47.5 to 47 via int().
    """
    if float(value).is_integer():
        return str(int(value))
    return ("%g" % value).replace(".", "p")


def yearly_chunks(start: date, end: date):
    """Yield (chunk_start, chunk_end) date pairs, one per calendar year,
    clamped to [start, end] (both inclusive)."""
    for year in range(start.year, end.year + 1):
        c_start = max(start, date(year, 1, 1))
        c_end = min(end, date(year, 12, 31))
        yield c_start, c_end


def http_get(url, params=None, *, retries=4, timeout=120, backoff=5.0, **kwargs):
    """GET with simple exponential backoff retry. Returns the Response."""
    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=timeout, **kwargs)
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:  # noqa: PERF203
            last_exc = exc
            wait = backoff * attempt
            log.warning("GET failed (attempt %d/%d): %s — retrying in %.0fs",
                        attempt, retries, exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"GET {url} failed after {retries} attempts") from last_exc


def already_done(path: Path) -> bool:
    """True if a non-empty output file already exists (resume support)."""
    return path.exists() and path.stat().st_size > 0
