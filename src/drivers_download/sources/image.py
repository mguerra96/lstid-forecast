"""IMAGE (FMI) European-sector electrojet indices IL / IU / IE.

The IMAGE magnetometer network (Fennoscandia/Europe) provides a ready-made,
geographically-fixed regional electrojet index — the European analogue of
AE/AL/AU — via FMI's data_download.php service (format=ie-index). This is used
instead of a custom SuperMAG regional index.

Definition: IL = min over stations of dX, IU = max, IE = IU - IL.
The service's native cadence is 10 s. We request output at the pipeline-wide
finest accepted resolution (config `min_resolution_seconds`, e.g. 60 s) via the
service's `sample_rate` parameter, never finer than the 10 s native floor, to
cap data volume over 11 years. The service caps `length` at 14400 min (~10 days)
per request, so we fetch in <=10-day windows but assemble and write one Parquet
file per calendar YEAR into data/raw/image/.
"""

from __future__ import annotations

import io
from datetime import date, timedelta

import pandas as pd

from ..config import Config
from ..utils import already_done, http_get, log

SOURCE = "image"
URL = "https://space.fmi.fi/image/www/data_download.php"
MAX_CHUNK_DAYS = 10  # length cap is 14400 min ~= 10 days
NATIVE_RATE_S = 10   # finest cadence the service offers

# Data columns after the 6 date/time integers.
VALUE_COLS = ["IL", "IU", "IE", "ref1", "ref2", "ref3", "ref4"]


def _parse(text: str) -> pd.DataFrame:
    """Parse an ie-index text response into a DataFrame; ignore % header."""
    rows = []
    for line in text.splitlines():
        if not line or line.startswith("%"):
            continue
        parts = line.split()
        if len(parts) < 6 + 3:  # need at least date+time + IL,IU,IE
            continue
        rows.append(parts)
    if not rows:
        return pd.DataFrame(columns=["time", *VALUE_COLS])

    df = pd.DataFrame(rows)
    # First 6 columns are Y M D h m s; remaining are values.
    n_vals = df.shape[1] - 6
    cols = VALUE_COLS[:n_vals]
    df.columns = ["Y", "M", "D", "h", "m", "s", *cols]

    time = pd.to_datetime(
        df["Y"] + "-" + df["M"] + "-" + df["D"] + " "
        + df["h"] + ":" + df["m"] + ":" + df["s"],
        utc=True, format="%Y-%m-%d %H:%M:%S",
    )
    out = pd.DataFrame({"time": time})
    for c in cols:
        out[c] = pd.to_numeric(df[c], errors="coerce")
    # IMAGE marks missing index values with large 9999xx fills.
    for c in ("IL", "IU", "IE"):
        if c in out:
            out.loc[out[c].abs() > 99990, c] = pd.NA
    return out


def _year_windows(year: int, start: date, end: date):
    """Yield <=10-day (chunk_start_date, length_minutes) spanning the year,
    clamped to [start, end]."""
    y_start = max(start, date(year, 1, 1))
    y_end = min(end, date(year, 12, 31))
    cur = y_start
    while cur <= y_end:
        chunk_end = min(cur + timedelta(days=MAX_CHUNK_DAYS - 1), y_end)
        length_min = ((chunk_end - cur).days + 1) * 1440
        yield cur, length_min
        cur = chunk_end + timedelta(days=1)


def download(cfg: Config) -> None:
    out_dir = cfg.source_dir(SOURCE)
    sample_rate = max(cfg.min_resolution_s, NATIVE_RATE_S)
    log.info("[image] sample_rate=%ds (min_resolution_seconds=%d, native floor=%d)",
             sample_rate, cfg.min_resolution_s, NATIVE_RATE_S)
    for year in cfg.years:
        out = out_dir / f"image_ie_{year:04d}.parquet"
        if already_done(out):
            log.info("[image] %s exists — skipping", out.name)
            continue

        frames = []
        for chunk_start, length_min in _year_windows(year, cfg.start, cfg.end):
            log.info("[image] fetching %s +%d min",
                     chunk_start.isoformat(), length_min)
            resp = http_get(URL, params={
                "starttime": chunk_start.strftime("%Y%m%d"),
                "length": str(length_min),
                "format": "ie-index",
                "sample_rate": str(sample_rate),
            }, timeout=300)
            part = _parse(resp.text)
            if not part.empty:
                frames.append(part)

        if frames:
            df = pd.concat(frames, ignore_index=True)
            df.to_parquet(out, index=False)
            log.info("[image] wrote %s (%d rows)", out.name, len(df))
        else:
            log.warning("[image] no data for %04d", year)
