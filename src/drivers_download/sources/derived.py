"""Derived solar-wind/IMF coupling functions, computed from OMNI 1-min raw.

  * Newell coupling function  dPhi/dt = V^(4/3) * Bt^(2/3) * sin^(8/3)(theta_c/2)
  * Kan-Lee merging E-field    E_KL    = V * Bt * sin^2(theta_c/2)

where
  V       = solar wind speed (km/s, from OMNI flow_speed)
  Bt      = transverse IMF in the GSM y-z plane = sqrt(BY_GSM^2 + BZ_GSM^2) (nT)
  theta_c = IMF clock angle = atan2(BY_GSM, BZ_GSM)

This module depends on the OMNI raw files (data/raw/omni/) already existing,
so it is run AFTER the omni source. Output: one Parquet per year in
data/raw/derived/, at the same native 1-min cadence as OMNI.

Units / conventions:
  dPhi/dt is given in the customary mixed units (km/s)^(4/3) (nT)^(2/3),
  commonly reported in Wb/s after scaling; we keep the raw combination and
  document it, leaving any scaling to preprocessing.
  E_KL: V[km/s]*Bt[nT] = 1e-3 mV/m, so E_KL is reported in mV/m.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Config
from ..utils import already_done, log

SOURCE = "derived"
OMNI_SOURCE = "omni"


def _compute(df: pd.DataFrame) -> pd.DataFrame:
    v = df["flow_speed"].to_numpy(dtype=float)         # km/s
    by = df["BY_GSM"].to_numpy(dtype=float)            # nT
    bz = df["BZ_GSM"].to_numpy(dtype=float)            # nT

    bt = np.sqrt(by**2 + bz**2)                         # nT
    theta_c = np.arctan2(by, bz)                        # rad, clock angle
    sin_half = np.sin(theta_c / 2.0)

    newell = (np.abs(v) ** (4.0 / 3.0)
              * bt ** (2.0 / 3.0)
              * np.abs(sin_half) ** (8.0 / 3.0))

    # E_KL in mV/m: (km/s * nT) * 1e-3
    e_kl = v * bt * sin_half**2 * 1e-3

    return pd.DataFrame({
        "time": df["time"].to_numpy(),
        "newell_dphi_dt": newell,
        "e_kl_mV_m": e_kl,
        "clock_angle_rad": theta_c,
        "bt_nT": bt,
    })


def download(cfg: Config) -> None:
    omni_dir = cfg.output_dir / OMNI_SOURCE
    out_dir = cfg.source_dir(SOURCE)

    omni_files = sorted(omni_dir.glob("omni_hro_1min_*.parquet"))
    if not omni_files:
        log.error("[derived] no OMNI raw files found in %s — run omni first. "
                  "Skipping derived features.", omni_dir)
        return

    for omni_file in omni_files:
        year = omni_file.stem.split("_")[-1]
        out = out_dir / f"derived_coupling_{year}.parquet"
        if already_done(out):
            log.info("[derived] %s exists — skipping", out.name)
            continue
        log.info("[derived] computing coupling functions for %s", year)
        df = pd.read_parquet(omni_file, columns=["time", "flow_speed",
                                                 "BY_GSM", "BZ_GSM"])
        result = _compute(df)
        result.to_parquet(out, index=False)
        log.info("[derived] wrote %s (%d rows)", out.name, len(result))
