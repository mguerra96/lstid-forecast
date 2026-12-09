"""Load the forecasting feature-build configuration.

Reads config/drivers_features.yaml into lightweight dataclasses. Relative paths
in the YAML are resolved against the repo root (matching drivers_preprocessing).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "drivers_features.yaml"


@dataclass
class DriverSpec:
    name: str            # short driver label used as the feature column name
    column: str          # source column in features.parquet
    lag_hours: int       # trailing window ends this many hours before the target
    transform: str | None  # None (identity) or "abs" (rectify wrapped angle)


@dataclass
class Config:
    features_path: Path
    roi_pkl: Path
    out_path: Path
    grid_minutes: int
    driver_windows_hours: list[float]   # temporal views per driver (0 = last value)
    forecast_horizon_hours: float       # extra lead time added to every driver lag
    drivers: list[DriverSpec]
    f107_column: str
    sza_column: str
    season_harmonics: int
    localtime_harmonics: int
    raw: dict = field(default_factory=dict)


def _resolve(p: str | os.PathLike) -> Path:
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path


def load_config(path: str | os.PathLike | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    drivers: list[DriverSpec] = []
    for name, spec in raw.get("drivers", {}).items():
        column, lag, transform = spec
        drivers.append(
            DriverSpec(name=name, column=column, lag_hours=int(lag),
                       transform=transform)
        )

    return Config(
        features_path=_resolve(raw["features_path"]),
        roi_pkl=_resolve(raw.get("catalogue") or raw["roi_pkl"]),
        out_path=_resolve(raw["out_path"]),
        grid_minutes=int(raw.get("grid_minutes", 60)),
        driver_windows_hours=[float(w) for w in
                              raw.get("driver_windows_hours", [0, 3, 6])],
        forecast_horizon_hours=float(raw.get("forecast_horizon_hours", 0)),
        drivers=drivers,
        f107_column=str(raw.get("f107_column", "f107")),
        sza_column=str(raw.get("sza_column", "sza")),
        season_harmonics=int(raw.get("season_harmonics", 2)),
        localtime_harmonics=int(raw.get("localtime_harmonics", 2)),
        raw=raw,
    )
