"""Driver lag study (paper Section 3).

Question: which geomagnetic drivers relate to LSTID occurrence, and at what
LEAD TIME? The lag at which a driver is most informative is its causal delay to
the ionospheric response; the ordering of those delays traces the
solar-wind -> magnetosphere -> ionosphere -> LSTID chain and sets how far ahead
we can forecast.

Method (per driver):
  * put the driver on the occurrence grid (cfg.grid_minutes, 15 min) (mean of the 1-min series over
    each slot), z-scored;
  * slide a lag tau from 0 to LAG_MAX_H hours (one-slot steps): the driver value at
    t - tau is paired with the occurrence label at t;
  * at each tau measure association with the SPAN-based occurrence target (the
    same definition as the forecast targets): Spearman correlation AND a climatology-ADJUSTED
    single-driver AUC (logistic on [driver, season/LT harmonics, F10.7, SZA] so
    the driver's skill is over and above the climatology, not just riding it).

Peak-|skill| lag = the driver's response delay. We report the full lag curves
(for the lead-time figure) and a ranking table at each driver's own best lag.

Everything is univariate per driver (this is an association/lag study, not the
multivariate forecast). Occurrence target and grid come from
density.build_active_slot_mask / climatology.occurrence_grid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from .config import Config
from .climatology import occurrence_grid

LAG_MAX_H = 12.0
PLATEAU = 0.005   # AUC tolerance defining the width of a lag peak

# drivers to analyse: column in features table -> short label + physical layer.
# One representative per layer plus the collinear set, so the lag ORDERING
# (the causal-chain result) is visible.
DRIVERS = [
    ("e_kl",            "E_KL",      "solar-wind coupling"),
    ("newell_dphi_dt",  "Newell",    "solar-wind coupling"),
    ("imf_bz_gsm",      "Bz",        "solar-wind IMF"),
    ("sw_pressure",     "Pressure",  "solar-wind dynamic pressure"),
    ("hp30",            "Hp30",      "planetary response"),
    ("sme",             "SME",       "auroral electrojet (global)"),
    ("sml",             "SML",       "auroral electrojet (global)"),
    ("smu",             "SMU",       "auroral electrojet (global)"),
    ("image_ie",        "IMAGE_IE",  "auroral electrojet (regional)"),
    ("sym_h",           "SymH",      "ring current"),
]


@dataclass
class LagResult:
    lags: np.ndarray            # tau grid (hours)
    spearman: np.ndarray        # signed Spearman r vs occurrence at each lag
    auc_adj: np.ndarray         # climatology-adjusted single-driver AUC
    best_lag_auc: float         # lag maximising AUC
    best_auc: float
    best_lag_corr: float        # lag maximising |Spearman|
    best_corr: float
    auc_clim: float = np.nan    # climatology-only AUC on the same rows (reference)
    plateau: tuple = (np.nan, np.nan)   # lags whose AUC is within PLATEAU of the best


def _driver_on_grid(features: pl.DataFrame, col: str,
                    grid_time: pl.Series, slot_minutes: int) -> np.ndarray:
    """Mean of the 1-min driver `col` over each slot, aligned to
    grid_time (slot left-edges). Returns a z-scored array (NaN preserved)."""
    slot_us = slot_minutes * 60 * 1_000_000
    f = (features.select(["time", col])
         .with_columns((pl.col("time").dt.epoch("us") // slot_us * slot_us)
                       .cast(pl.Datetime("us")).dt.replace_time_zone("UTC")
                       .alias("_slot")))
    agg = f.group_by("_slot").agg(pl.col(col).mean().alias("_v")).sort("_slot")
    joined = (pl.DataFrame({"_slot": grid_time})
              .join(agg, on="_slot", how="left"))
    v = joined["_v"].to_numpy().astype(float)
    mu, sd = np.nanmean(v), np.nanstd(v)
    return (v - mu) / sd if sd > 0 else v - mu


def _climatology_matrix(grid: pl.DataFrame, features_path, f107_col, sza_col,
                        slot_minutes) -> np.ndarray:
    """Season (annual+semiannual) + local-time (diurnal+semidiurnal) harmonics
    plus F10.7 and SZA, on the occurrence grid -- the adjustment covariates so a
    driver's AUC is skill ABOVE climatology."""
    month = grid["month"].to_numpy()
    lt = grid["lt_hour"].to_numpy()
    cols = [np.sin(2*np.pi*month/12), np.cos(2*np.pi*month/12),
            np.sin(4*np.pi*month/12), np.cos(4*np.pi*month/12),
            np.sin(2*np.pi*lt/24), np.cos(2*np.pi*lt/24),
            np.sin(4*np.pi*lt/24), np.cos(4*np.pi*lt/24)]
    slot_us = slot_minutes * 60 * 1_000_000
    from .build import causal_view
    feats = causal_view(pl.read_parquet(features_path, columns=["time", f107_col, sza_col]),
                        (f107_col,))
    feats = (feats.with_columns((pl.col("time").dt.epoch("us") // slot_us * slot_us)
                                .cast(pl.Datetime("us")).dt.replace_time_zone("UTC")
                                .alias("_slot"))
             .group_by("_slot").agg(pl.col(f107_col).mean(),
                                    pl.col(sza_col).mean()).sort("_slot"))
    j = pl.DataFrame({"_slot": grid["time"]}).join(feats, on="_slot", how="left")
    for c in (f107_col, sza_col):
        x = j[c].to_numpy().astype(float)
        x = np.nan_to_num(x, nan=np.nanmean(x))
        cols.append((x - x.mean()) / (x.std() + 1e-9))
    return np.column_stack(cols)


def _fit_auc(X, y):
    clf = LogisticRegression(max_iter=200, class_weight="balanced").fit(X, y)
    return roc_auc_score(y, clf.predict_proba(X)[:, 1])


def _curve(d0, y, C, n_lags, n_shift, rows=None):
    """Spearman and [driver | climatology] in-sample AUC at each lag step.
    `rows` (bool) restricts the sample, e.g. to one year."""
    sp, au = [], []
    for k in range(n_lags):
        shift = k * n_shift
        d = np.concatenate([np.full(shift, np.nan), d0])[:len(d0)] if shift else d0
        m = ~np.isnan(d) if rows is None else (~np.isnan(d) & rows)
        if m.sum() < 1000 or y[m].min() == y[m].max():
            sp.append(np.nan); au.append(np.nan); continue
        sp.append(spearmanr(d[m], y[m]).correlation)
        au.append(_fit_auc(np.column_stack([d[m], C[m]]), y[m]))
    return np.array(sp), np.array(au)


def _setup(cfg, slot_minutes, lag_max_h, lag_step_h):
    slot_minutes = slot_minutes or cfg.grid_minutes
    lag_step_h = lag_step_h or slot_minutes / 60
    grid = occurrence_grid(cfg, slot_minutes)
    lags = np.arange(0, lag_max_h + 1e-9, lag_step_h)
    n_shift = int(round(lag_step_h * 60 / slot_minutes))
    C = _climatology_matrix(grid, cfg.features_path, cfg.f107_column,
                            cfg.sza_column, slot_minutes)
    from .build import causal_view
    features = causal_view(pl.read_parquet(cfg.features_path), ("hp30",))
    return grid, lags, n_shift, C, features, slot_minutes


def lag_scan(cfg: Config, slot_minutes: int | None = None,
             lag_max_h: float = LAG_MAX_H, lag_step_h: float | None = None,
             drivers=DRIVERS) -> dict[str, LagResult]:
    """Full lag scan for every driver on the cfg.grid_minutes grid, one-slot lag
    steps by default. Hp30 enters only once its 30-min interval is complete
    (causal_view), so lag 0 reads intervals that ended inside the slot.
    The AUC is an in-sample COMBINED [driver + climatology] AUC; `auc_clim` is
    the climatology-only AUC on the same rows, the reference it must beat."""
    grid, lags, n_shift, C, features, slot_minutes = _setup(cfg, slot_minutes,
                                                            lag_max_h, lag_step_h)
    y = grid["active"].to_numpy().astype(int)
    out: dict[str, LagResult] = {}
    for col, label, _layer in drivers:
        d0 = _driver_on_grid(features, col, grid["time"], slot_minutes)
        sp, au = _curve(d0, y, C, len(lags), n_shift)
        ia = int(np.nanargmax(au)); ic = int(np.nanargmax(np.abs(sp)))
        near = lags[au >= au[ia] - PLATEAU]
        m = ~np.isnan(d0)
        out[label] = LagResult(lags, sp, au, float(lags[ia]), float(au[ia]),
                               float(lags[ic]), float(sp[ic]),
                               float(_fit_auc(C[m], y[m])),
                               (float(near.min()), float(near.max())))
    return out


def lag_scan_by_year(cfg: Config, drivers=DRIVERS, slot_minutes=None,
                     lag_max_h: float = 6.0) -> pl.DataFrame:
    """Best lag of each driver fitted on each calendar year alone: how stable is
    the lag ordering? Lags 0..lag_max_h (the peaks all sit well inside 6 h)."""
    grid, lags, n_shift, C, features, slot_minutes = _setup(cfg, slot_minutes,
                                                            lag_max_h, None)
    y = grid["active"].to_numpy().astype(int)
    year = grid["time"].dt.year().to_numpy()
    rows = []
    for col, label, _layer in drivers:
        d0 = _driver_on_grid(features, col, grid["time"], slot_minutes)
        for yr in np.unique(year):
            _, au = _curve(d0, y, C, len(lags), n_shift, rows=year == yr)
            if np.all(np.isnan(au)):
                continue
            ia = int(np.nanargmax(au))
            rows.append({"driver": label, "year": int(yr),
                         "best_lag_h": float(lags[ia]), "auc_adj": float(au[ia])})
    return pl.DataFrame(rows)


def superposed_epoch(cfg: Config, cols, quiet_h: float = 3.0, before_h: float = 12.0,
                     after_h: float = 6.0, n_boot: int = 500, seed: int = 0,
                     slot_minutes=None) -> tuple[pl.DataFrame, int]:
    """Superposed-epoch mean of each z-scored driver around LSTID ONSETS (first
    active slot after >= quiet_h hours with none). Returns a long frame
    (driver, offset_h, mean, lo, hi; 95% bootstrap over onsets) and the number
    of onsets. Tests each driver's lead directly, without the persistence of the
    occurrence state that broadens lag-correlation peaks."""
    grid, _, _, _, features, slot_minutes = _setup(cfg, slot_minutes, 0, None)
    a = grid["active"].to_numpy().astype(bool)
    q = int(round(quiet_h * 60 / slot_minutes))
    nb, na = int(round(before_h * 60 / slot_minutes)), int(round(after_h * 60 / slot_minutes))
    cs = np.concatenate([[0], np.cumsum(a.astype(int))])
    idx = np.arange(q, len(a))
    onset = idx[a[idx] & (cs[idx] - cs[idx - q] == 0)]     # active at i, none in [i-q, i)
    onset = onset[(onset >= nb) & (onset + na < len(a))]
    offs = np.arange(-nb, na + 1)
    rng = np.random.default_rng(seed)
    boot = rng.integers(0, len(onset), (n_boot, len(onset)))
    rows = []
    for col in cols:
        d = _driver_on_grid(features, col, grid["time"], slot_minutes)
        M = d[onset[:, None] + offs[None, :]]                       # (onsets, offsets)
        mean = np.nanmean(M, axis=0)
        bm = np.stack([np.nanmean(M[b], axis=0) for b in boot])
        lo, hi = np.nanpercentile(bm, [2.5, 97.5], axis=0)
        for o, m_, l_, h_ in zip(offs, mean, lo, hi):
            rows.append({"driver": col, "offset_h": o * slot_minutes / 60,
                         "mean": float(m_), "lo": float(l_), "hi": float(h_)})
    return pl.DataFrame(rows), int(len(onset))


def rise_times(sea: pl.DataFrame, base=(-12.0, -9.0)) -> pl.DataFrame:
    """Per driver: the offset (h, <= 0) from which the epoch mean stays beyond
    half its change from the [-12, -9] h baseline to the value at onset."""
    rows = []
    for (col,), g in sea.group_by("driver", maintain_order=True):
        g = g.sort("offset_h")
        x, m = g["offset_h"].to_numpy(), g["mean"].to_numpy()
        b = float(np.nanmean(m[(x >= base[0]) & (x <= base[1])]))
        top = float(m[x == 0][0])
        half = b + 0.5 * (top - b)
        xs, ms = x[x <= 0], m[x <= 0]
        beyond = np.sign(top - b) * (ms - half) >= 0
        k = len(beyond) - int(np.argmin(beyond[::-1])) if not beyond.all() else 0
        rows.append({"driver": col, "baseline": b, "at_onset": top,
                     "half_rise_h": float(xs[min(k, len(xs) - 1)])})
    return pl.DataFrame(rows)


def ranking_table(results: dict[str, LagResult], drivers=DRIVERS) -> pl.DataFrame:
    """Driver ranking at each driver's own best lag (by adjusted AUC)."""
    layer = {label: lyr for _c, label, lyr in drivers}
    rows = [{"driver": lab, "layer": layer.get(lab, ""),
             "best_lag_h": r.best_lag_auc, "auc_adj": r.best_auc,
             "auc_clim": r.auc_clim, "plateau_lo_h": r.plateau[0],
             "plateau_hi_h": r.plateau[1],
             "spearman_at_bestcorr": r.best_corr, "best_lag_corr_h": r.best_lag_corr}
            for lab, r in results.items()]
    return pl.DataFrame(rows).sort("auc_adj", descending=True)


def coverage(cfg: Config, drivers=DRIVERS) -> pl.DataFrame:
    """Data availability of each driver: fraction of the full 1-min feature-table
    span where the driver column is non-null. The OMNI (bow-shock-shifted)
    solar-wind drivers (E_KL, Newell, Bz, pressure) are only present when the
    upstream solar wind is being measured (~75%), whereas the ground indices
    (Hp30, SME, SymH...) are ~100%, so their AUCs are computed on different
    samples."""
    feats = pl.read_parquet(cfg.features_path)
    n = feats.height
    rows = []
    for col, label, _layer in drivers:
        if col in feats.columns:
            pct = 100.0 * feats[col].is_not_null().sum() / n
        else:
            pct = float("nan")
        rows.append({"driver": label, "pct_present": pct})
    return pl.DataFrame(rows)
