"""Logistic baselines for the LSTID warning (the forecaster is the GRU in
recurrent.py).

Rolling-origin CV: each fold trains on all years up to `train_end` and scores the
test year. Imputer, scaler, model and calibrator are fit on training rows only:
the model on the first 85% of the time-ordered training rows, the beta
calibration on the last 15%, exactly as for the GRU.

Variants (config/drivers_models.yaml):
  * climatology               season/local-time harmonics + F10.7 + SZA
  * climatology_plus_drivers  plus the driver views (latest value, 3 h and 6 h means)
"""

from __future__ import annotations

import json

import numpy as np
import polars as pl
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import Config


def load_dataset(cfg: Config) -> tuple[pl.DataFrame, dict[str, list[str]]]:
    df = pl.read_parquet(cfg.dataset_path).sort("time")
    with open(cfg.columns_json, "r", encoding="utf-8") as fh:
        cols = json.load(fh)
    return df, cols


def variant_columns(cfg: Config, cols: dict[str, list[str]], variant: str) -> list[str]:
    out: list[str] = []
    for group in cfg.variants[variant]:
        out.extend(cols[group])
    return out


def _base_estimator(model_kw: dict):
    """Median-impute + scale + class-weighted L2 logistic."""
    clf = LogisticRegression(
        l1_ratio=0,                       # L2 only (sklearn >= 1.8 spelling)
        C=model_kw.get("C", 1.0),
        class_weight=model_kw.get("class_weight", "balanced"),
        max_iter=model_kw.get("max_iter", 500),
    )
    return Pipeline([("impute", SimpleImputer(strategy="median")),
                     ("scale", StandardScaler()),
                     ("clf", clf)])


def _fit_predict(train, test, feat_cols, model_kw, target_col="y"):
    """Fit on the first 85% of the time-ordered training rows, beta-calibrate on
    the last 15%, and return the calibrated test probabilities."""
    from .recurrent import BetaCalibration
    train = train.sort("time")
    X_tr = train.select(feat_cols).to_numpy()
    X_te = test.select(feat_cols).to_numpy()
    y_tr = train[target_col].to_numpy()
    est = _base_estimator(model_kw)
    cut = int(len(y_tr) * 0.85)            # same inner tail as the GRU
    est.fit(X_tr[:cut], y_tr[:cut])
    cal = BetaCalibration().fit(est.predict_proba(X_tr[cut:])[:, 1], y_tr[cut:])
    return cal.predict(est.predict_proba(X_te)[:, 1])


def _metrics(y, p) -> dict[str, float]:
    return {"pr_auc": float(average_precision_score(y, p)),
            "roc_auc": float(roc_auc_score(y, p)),
            "brier": float(brier_score_loss(y, p))}


def run_cv(cfg: Config, df: pl.DataFrame, cols: dict, target_col: str = "y_fwd") -> dict:
    """Rolling-origin CV of every variant. Rows with an undefined target (the
    forward window leaves the catalogue) are dropped. Returns per-fold metrics
    and the out-of-fold predictions (time, variant, y, p)."""
    df = df.with_columns(df["time"].dt.year().alias("_year"))
    df = df.filter(pl.col(target_col).is_not_null() & pl.col(target_col).is_not_nan())
    rows, preds = [], []
    for fold in cfg.cv_folds:
        train = df.filter(pl.col("_year") <= fold.train_end)
        test = df.filter(pl.col("_year").is_in(fold.test))
        y_te = test[target_col].to_numpy()
        fold_tag = f"<= {fold.train_end} -> {'/'.join(map(str, fold.test))}"
        for variant in cfg.variants:
            p = _fit_predict(train, test, variant_columns(cfg, cols, variant), cfg.model,
                             target_col)
            preds.append(pl.DataFrame({"time": test["time"], "variant": variant,
                                       "y": y_te.astype(np.float32),
                                       "p": p.astype(np.float32)}))
            rows.append({**_metrics(y_te, p), "fold": fold_tag, "variant": variant,
                         "n_test": len(y_te), "n_pos": int(y_te.sum()),
                         "base_rate": float(y_te.mean())})
    return {"results": pl.DataFrame(rows), "predictions": pl.concat(preds)}


def summarize(results: pl.DataFrame) -> pl.DataFrame:
    """Mean over folds per variant."""
    return (results.group_by("variant")
            .agg(pl.col("roc_auc", "pr_auc", "brier", "base_rate").mean())
            .sort("variant"))
