"""GFZ Hp30 / ap30 geomagnetic indices at native 30-minute cadence.

Fetched from the GFZ Kp/Hpo JSON web service (https://kp.gfz.de/app/json/).
One Parquet file per index per calendar year is written into data/raw/gfz/.
The service returns the indices at 30-minute cadence; cadence is preserved.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from ..config import Config
from ..utils import already_done, http_get, log, yearly_chunks

SOURCE = "gfz"
JSON_URL = "https://kp.gfz.de/app/json/"


def _fetch(index: str, c_start: date, c_end: date) -> pd.DataFrame:
    params = {
        "start": f"{c_start.isoformat()}T00:00:00Z",
        "end": f"{c_end.isoformat()}T23:59:59Z",
        "index": index,
    }
    resp = http_get(JSON_URL, params=params, timeout=120)
    payload = resp.json()
    # Service returns parallel arrays: 'datetime' and the index key.
    times = payload.get("datetime", [])
    values = payload.get(index, [])
    df = pd.DataFrame({"time": pd.to_datetime(times, utc=True), index: values})
    # GFZ uses -1 as a fill/no-data marker for missing index values.
    df.loc[df[index] < 0, index] = pd.NA
    return df


def download(cfg: Config) -> None:
    out_dir = cfg.source_dir(SOURCE)
    for index in cfg.gfz_indices:
        for c_start, c_end in yearly_chunks(cfg.start, cfg.end):
            out = out_dir / f"gfz_{index.lower()}_{c_start.year:04d}.parquet"
            if already_done(out):
                log.info("[gfz] %s exists — skipping", out.name)
                continue
            log.info("[gfz] fetching %s %d", index, c_start.year)
            df = _fetch(index, c_start, c_end)
            if df.empty:
                log.warning("[gfz] empty response for %s %d", index, c_start.year)
                continue
            df.to_parquet(out, index=False)
            log.info("[gfz] wrote %s (%d rows)", out.name, len(df))
