"""Load and validate the preprocessing configuration.

Reads config/drivers_preprocessing.yaml into lightweight dataclasses. Paths that
are relative in the YAML are resolved against the repo root.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "drivers_preprocessing.yaml"


@dataclass
class SourceSpec:
    name: str
    dir: str
    glob: str
    time_col: str
    keep: dict[str, str]              # raw column -> final feature name
    method: str                       # "reindex" | "ffill"
    drop_cols: list[str] = field(default_factory=list)
    limit_minutes: int | None = None  # max span a single ffill may bridge
    baseline_correction: dict | None = None  # IE jump-correction spec


@dataclass
class CleanSpec:
    fill_values: list[float]
    ranges: dict[str, tuple[float | None, float | None]]
    despike: dict[str, dict]          # feature -> {window_minutes, n_mad, enabled}


@dataclass
class Config:
    input_dir: Path
    output_dir: Path
    output_file: Path                 # absolute path to the merged table
    coverage_report: Path             # absolute path to the QC report
    cadence: str
    grid_start: str                   # "auto" or ISO date
    grid_end: str                     # "auto" or ISO date
    sources: list[SourceSpec]
    clean: CleanSpec
    raw: dict = field(default_factory=dict)


def _resolve(p: str | os.PathLike) -> Path:
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path


def load_config(path: str | os.PathLike | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    input_dir = _resolve(raw.get("input_dir", "data/raw"))
    output_dir = _resolve(raw.get("output_dir", "data/processed"))

    sources: list[SourceSpec] = []
    for name, s in raw.get("sources", {}).items():
        rs = s.get("resample", {})
        sources.append(
            SourceSpec(
                name=name,
                dir=s["dir"],
                glob=s["glob"],
                time_col=s.get("time_col", "time"),
                keep=dict(s["keep"]),
                method=rs.get("method", "reindex"),
                drop_cols=list(s.get("drop_cols", [])),
                limit_minutes=rs.get("limit_minutes"),
                baseline_correction=s.get("baseline_correction"),
            )
        )

    clean_raw = raw.get("clean", {})
    ranges = {
        col: (bounds[0], bounds[1])
        for col, bounds in clean_raw.get("range", {}).items()
    }
    clean = CleanSpec(
        fill_values=[float(x) for x in clean_raw.get("fill_values", [])],
        ranges=ranges,
        despike=dict(clean_raw.get("despike", {})),
    )

    grid = raw.get("grid", {})
    return Config(
        input_dir=input_dir,
        output_dir=output_dir,
        output_file=output_dir / raw.get("output_file", "features.parquet"),
        coverage_report=output_dir / raw.get("coverage_report", "coverage_report.csv"),
        cadence=str(grid.get("cadence", "1min")),
        grid_start=str(grid.get("start", "auto")),
        grid_end=str(grid.get("end", "auto")),
        sources=sources,
        clean=clean,
        raw=raw,
    )
