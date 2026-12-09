"""F10.7 solar radio flux at native daily cadence.

Fetched from the GFZ Kp/Hpo JSON web service (same endpoint as Hp30/ap30),
which serves daily F10.7 as 'Fobs' (observed) and 'Fadj' (adjusted to 1 AU).
Which variants are saved is set by config (f107.keys, default just 'Fadj').
One Parquet file per calendar year into data/raw/f107/.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from ..config import Config
from ..utils import already_done, http_get, log, yearly_chunks

SOURCE = "f107"
JSON_URL = "https://kp.gfz.de/app/json/"


def _fetch(c_start: date, c_end: date, keys: list[str]) -> pd.DataFrame:
    frames = {}
    times = None
    for key in keys:
        params = {
            "start": f"{c_start.isoformat()}T00:00:00Z",
            "end": f"{c_end.isoformat()}T23:59:59Z",
            "index": key,
        }
        resp = http_get(JSON_URL, params=params, timeout=120)
        payload = resp.json()
        if times is None:
            times = pd.to_datetime(payload.get("datetime", []), utc=True)
        frames[key] = payload.get(key, [])

    df = pd.DataFrame({"time": times, **frames})
    for key in keys:
        df.loc[df[key] < 0, key] = pd.NA  # -1 = no data
    return df


def download(cfg: Config) -> None:
    out_dir = cfg.source_dir(SOURCE)
    keys = cfg.f107_keys or ["Fadj"]
    for c_start, c_end in yearly_chunks(cfg.start, cfg.end):
        out = out_dir / f"f107_daily_{c_start.year:04d}.parquet"
        if already_done(out):
            log.info("[f107] %s exists — skipping", out.name)
            continue
        log.info("[f107] fetching %d (keys=%s)", c_start.year, keys)
        df = _fetch(c_start, c_end, keys)
        if df.empty:
            log.warning("[f107] empty response for %d", c_start.year)
            continue
        df.to_parquet(out, index=False)
        log.info("[f107] wrote %s (%d rows)", out.name, len(df))
