"""Solar zenith angle (SZA) at the reference location(s).

Computed (not downloaded) at lon = config.longitude (10E) and each of
config.latitudes (40, 50, 60N) using the NOAA solar-position algorithm,
vectorised with numpy. No external dependency.

Cadence: 1 minute, to align with the OMNI/SuperMAG 1-min streams. One Parquet
file per calendar year is written into data/raw/sza/, with columns:
  time, plus sza_lat<LAT> per configured latitude (degrees from local zenith).
Fractional latitudes use 'p' for the decimal point, e.g. 47.5 -> sza_lat47p5.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from ..config import Config
from ..utils import already_done, fmt_deg, log

SOURCE = "sza"


def _solar_zenith(times: pd.DatetimeIndex, lat_deg: float, lon_deg: float) -> np.ndarray:
    """Return solar zenith angle (deg) for a UTC DatetimeIndex at (lat, lon).

    Implements the NOAA Solar Calculator algorithm (Meeus, low-precision form).
    """
    # Julian day from the Unix epoch (UTC). Force nanosecond resolution before
    # taking the integer count: a bare `.astype("int64")` returns whatever the
    # index resolution is (pandas now defaults tz-aware indexes to microseconds),
    # which would silently mis-scale the Julian day by 1000x. Dropping the tz
    # and casting to datetime64[ns] gives a stable ns count across pandas
    # versions.
    epoch_ns = (times.tz_convert("UTC").tz_localize(None)
                .to_numpy(dtype="datetime64[ns]").astype("int64"))
    jd = epoch_ns / 86400.0e9 + 2440587.5
    jc = (jd - 2451545.0) / 36525.0  # Julian centuries since J2000.0

    # Geometric mean longitude and anomaly of the Sun (deg).
    gml = (280.46646 + jc * (36000.76983 + jc * 0.0003032)) % 360.0
    gma = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    gma_r = np.radians(gma)

    # Sun's equation of centre.
    eoc = (np.sin(gma_r) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
           + np.sin(2 * gma_r) * (0.019993 - 0.000101 * jc)
           + np.sin(3 * gma_r) * 0.000289)
    true_lon = gml + eoc  # deg

    # Apparent longitude (corrected for nutation/aberration).
    omega = 125.04 - 1934.136 * jc
    app_lon = true_lon - 0.00569 - 0.00478 * np.sin(np.radians(omega))

    # Mean obliquity of the ecliptic + correction.
    seconds = 21.448 - jc * (46.8150 + jc * (0.00059 - jc * 0.001813))
    mean_obliq = 23.0 + (26.0 + seconds / 60.0) / 60.0
    obliq = mean_obliq + 0.00256 * np.cos(np.radians(omega))

    # Declination.
    decl = np.degrees(np.arcsin(np.sin(np.radians(obliq))
                                * np.sin(np.radians(app_lon))))

    # Equation of time (minutes).
    y = np.tan(np.radians(obliq / 2.0)) ** 2
    gml_r = np.radians(gml)
    eccent = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)
    eot = 4.0 * np.degrees(
        y * np.sin(2 * gml_r)
        - 2 * eccent * np.sin(gma_r)
        + 4 * eccent * y * np.sin(gma_r) * np.cos(2 * gml_r)
        - 0.5 * y * y * np.sin(4 * gml_r)
        - 1.25 * eccent * eccent * np.sin(2 * gma_r)
    )

    # True solar time (minutes) -> hour angle (deg).
    minutes_utc = (times.hour * 60 + times.minute
                   + times.second / 60.0).to_numpy(dtype=float)
    true_solar_time = (minutes_utc + eot + 4.0 * lon_deg) % 1440.0
    hour_angle = true_solar_time / 4.0 - 180.0  # deg

    lat_r = np.radians(lat_deg)
    decl_r = np.radians(decl)
    ha_r = np.radians(hour_angle)
    cos_zenith = (np.sin(lat_r) * np.sin(decl_r)
                  + np.cos(lat_r) * np.cos(decl_r) * np.cos(ha_r))
    cos_zenith = np.clip(cos_zenith, -1.0, 1.0)
    return np.degrees(np.arccos(cos_zenith))


def _year_frame(year: int, c_start: date, c_end: date,
                lon: float, lats: list[float]) -> pd.DataFrame:
    end_excl = pd.Timestamp(c_end) + pd.Timedelta(days=1)
    times = pd.date_range(start=pd.Timestamp(c_start), end=end_excl,
                          freq="1min", inclusive="left", tz="UTC")
    out = {"time": times}
    for lat in lats:
        out[f"sza_lat{fmt_deg(lat)}"] = _solar_zenith(times, lat, lon)
    return pd.DataFrame(out)


def download(cfg: Config) -> None:
    out_dir = cfg.source_dir(SOURCE)
    for year in cfg.years:
        c_start = max(cfg.start, date(year, 1, 1))
        c_end = min(cfg.end, date(year, 12, 31))
        out = out_dir / f"sza_1min_{year:04d}.parquet"
        if already_done(out):
            log.info("[sza] %s exists — skipping", out.name)
            continue
        log.info("[sza] computing %d at lon=%.1f lats=%s",
                 year, cfg.longitude, cfg.latitudes)
        df = _year_frame(year, c_start, c_end, cfg.longitude, cfg.latitudes)
        df.to_parquet(out, index=False)
        log.info("[sza] wrote %s (%d rows)", out.name, len(df))
