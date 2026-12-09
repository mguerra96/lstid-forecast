"""OMNI 1-minute (HRO) solar wind, IMF and ring-current/auroral indices.

Fetched from the CDAWeb HAPI server (dataset OMNI_HRO_1MIN) as CSV via plain
HTTP — no cdflib/hapiclient dependency. One Parquet file per calendar year is
written into data/raw/omni/. Native cadence (1 min) is preserved.

The requested parameters cover:
  - Solar wind:  flow_speed, proton_density, Pressure
  - IMF:         F (|B|), BY_GSE, BY_GSM, BZ_GSM
  - Indices:     SYM_H
  - E-field:     E (OMNI-provided -V x B)
These also serve as inputs for the derived Newell and Kan-Lee E_KL features
(flow_speed, BY_GSM, BZ_GSM).
"""

from __future__ import annotations

import io
from datetime import date

import numpy as np
import pandas as pd

from ..config import Config
from ..utils import already_done, http_get, log, yearly_chunks

SOURCE = "omni"
HAPI_DATA = "https://cdaweb.gsfc.nasa.gov/hapi/data"
DATASET = "OMNI_HRO_1MIN"

# Parameter name -> fill value (mapped to NaN on load). Time is implicit.
# NOTE: the HAPI server requires `parameters` in the SAME order as the dataset
# definition (else error 1411 "Parameter out of order"), so this dict MUST keep
# the canonical OMNI_HRO_1MIN ordering below.
PARAMS = {
    "F": 9999.99,
    "BY_GSE": 9999.99,
    "BY_GSM": 9999.99,
    "BZ_GSM": 9999.99,
    "flow_speed": 99999.9,
    "proton_density": 999.99,
    "Pressure": 99.99,
    "E": 999.99,
    "SYM_H": 99999.0,
}


def _fetch_year(c_start: date, c_end: date) -> pd.DataFrame:
    # HAPI stop time is exclusive; use start of the day after the chunk end.
    stop = (pd.Timestamp(c_end) + pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z")
    params = {
        "id": DATASET,
        "parameters": ",".join(PARAMS.keys()),
        "time.min": f"{c_start.isoformat()}T00:00:00Z",
        "time.max": stop,
        "format": "csv",
    }
    resp = http_get(HAPI_DATA, params=params, timeout=300)
    cols = ["time", *PARAMS.keys()]
    df = pd.read_csv(io.StringIO(resp.text), header=None, names=cols)
    # HAPI ISO-8601 timestamps, e.g. 2020-01-01T00:00:00.000Z
    df["time"] = pd.to_datetime(df["time"], utc=True, format="ISO8601")

    # Replace fill values with NaN.
    for name, fill in PARAMS.items():
        df.loc[np.isclose(df[name], fill), name] = np.nan
    return df


def download(cfg: Config) -> None:
    out_dir = cfg.source_dir(SOURCE)
    for c_start, c_end in yearly_chunks(cfg.start, cfg.end):
        out = out_dir / f"omni_hro_1min_{c_start.year:04d}.parquet"
        if already_done(out):
            log.info("[omni] %s exists — skipping", out.name)
            continue
        log.info("[omni] fetching %d", c_start.year)
        df = _fetch_year(c_start, c_end)
        if df.empty:
            log.warning("[omni] empty response for %d", c_start.year)
            continue
        df.to_parquet(out, index=False)
        log.info("[omni] wrote %s (%d rows)", out.name, len(df))
