"""Load and validate the pipeline configuration (config.yaml)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
# Per-stage YAML configs live in the top-level config/ folder.
# (Repo-root-relative paths inside, e.g. output_dir, resolve against REPO_ROOT.)
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "drivers_download.yaml"

# Allow the SuperMAG userid to come from the environment instead of the file.
SUPERMAG_USERID_ENV = "SUPERMAG_USERID"
_USERID_PLACEHOLDER = "PUT_YOUR_SUPERMAG_USERID_HERE"


@dataclass
class Config:
    start: date
    end: date
    longitude: float
    latitudes: list[float]
    output_dir: Path
    supermag_userid: str
    supermag_indices: list[str]
    omni_cadence: str
    min_resolution_s: int  # finest temporal resolution accepted (seconds);
                           # sources with finer native cadence are downsampled
                           # to this at download time to limit data volume.
    gfz_indices: list[str]
    f107_cadence: str
    f107_keys: list[str]
    raw: dict = field(default_factory=dict)

    @property
    def years(self) -> list[int]:
        """Calendar years spanned by the time range (inclusive)."""
        return list(range(self.start.year, self.end.year + 1))

    def source_dir(self, source: str) -> Path:
        """Output directory for a given source, created on demand."""
        d = self.output_dir / source
        d.mkdir(parents=True, exist_ok=True)
        return d


def _parse_date(value) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    return datetime.strptime(str(value), "%Y-%m-%d").date()


def load_config(path: str | os.PathLike | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    tr = raw["time_range"]
    loc = raw["location"]

    start = _parse_date(tr["start"])
    end = _parse_date(tr["end"])
    if end < start:
        raise ValueError(f"time_range.end ({end}) is before start ({start})")

    output_dir = Path(raw.get("output_dir", "data/raw"))
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir

    # SuperMAG userid: env var overrides config file value.
    userid = os.environ.get(SUPERMAG_USERID_ENV) or raw.get("supermag", {}).get(
        "userid", ""
    )

    return Config(
        start=start,
        end=end,
        longitude=float(loc["longitude"]),
        latitudes=[float(x) for x in loc["latitudes"]],
        output_dir=output_dir,
        supermag_userid=str(userid),
        supermag_indices=list(raw.get("supermag", {}).get("indices", [])),
        omni_cadence=raw.get("omni", {}).get("cadence", "min1"),
        min_resolution_s=int(raw.get("min_resolution_seconds", 60)),
        gfz_indices=list(raw.get("gfz", {}).get("indices", ["Hp30", "ap30"])),
        f107_cadence=raw.get("f107", {}).get("cadence", "daily"),
        f107_keys=list(raw.get("f107", {}).get("keys", ["Fadj"])),
        raw=raw,
    )


def supermag_userid_is_set(cfg: Config) -> bool:
    return bool(cfg.supermag_userid) and cfg.supermag_userid != _USERID_PLACEHOLDER
