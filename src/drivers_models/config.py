"""Load the model configuration (config/drivers_models.yaml)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "drivers_models.yaml"


@dataclass
class Fold:
    train_end: int          # inclusive last training year
    test: list[int]         # test year(s)


@dataclass
class Config:
    dataset_path: Path
    columns_json: Path
    out_dir: Path
    cv_folds: list[Fold]
    model: dict
    variants: dict[str, list[str]]
    raw: dict = field(default_factory=dict)


def _resolve(p: str | os.PathLike) -> Path:
    path = Path(p)
    return path if path.is_absolute() else REPO_ROOT / path


def load_config(path: str | os.PathLike | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    folds = [Fold(train_end=int(f["train_end"]), test=[int(y) for y in f["test"]])
             for f in raw.get("cv_folds", [])]
    return Config(
        dataset_path=_resolve(raw["dataset_path"]),
        columns_json=_resolve(raw["columns_json"]),
        out_dir=_resolve(raw.get("out_dir", "data/models")),
        cv_folds=folds,
        model=dict(raw.get("model", {})),
        variants={k: list(v) for k, v in raw.get("variants", {}).items()},
        raw=raw,
    )
