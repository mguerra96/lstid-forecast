"""Scores of the GRU warning and its baselines (paper Section 4; Tables 1, 2, S1;
Figures 2, 3), from the out-of-fold predictions.

    python scripts/gru_analysis.py            # reads data/models/gru_predictions_fwd.parquet

1. reliability diagrams per horizon (+ forecast-probability histogram)
2. skill split by the state OBSERVABLE at issue time (past only): an LSTID in
   [t - 30 min, t) vs none; and the stricter "none in the last 3 h" (onsets)
3. skill and mean forecast vs observed frequency by season and local time
4. baselines on the same slots: climatology and logistic+drivers (from
   scripts/drivers_models.py --fwd) and PERSISTENCE (the activity state observed
   L minutes before t, L = detection latency; P(y | state) fitted on the
   training years of each fold)
5. day-block bootstrap (95%) of every score and of the GRU's margins, per test
   year and for the 2021-2025 fold mean
6. lead-time curve: GRU on windows [t + L, t + L + 3 h] (recurrent.py --lead L)
   against persistence and the base rate
7. Table S1: GRU, logistic, persistence and GRU + detector state on the same
   activity-state split, scores averaged over the test years
(storm case studies with time-resolved SHAP: scripts/gru_shap.py --events)

Writes CSVs to data/models/gru_analysis/ and figures to figures/forecasting/gru/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from sklearn.metrics import (average_precision_score, brier_score_loss,  # noqa: E402
                             roc_auc_score)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from drivers_features.climatology import local_time_hour  # noqa: E402
from drivers_features.config import load_config as load_feature_config  # noqa: E402
from drivers_features.density import build_active_slot_mask  # noqa: E402
import figstyle as S  # noqa: E402

SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM",
           6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def _metrics(y, p) -> dict:
    """ROC/PR/Brier plus Brier skill vs the subset's own base rate (a constant
    forecast of the observed frequency); NaN where a class is missing."""
    y, p = np.asarray(y), np.asarray(p)
    two = 0 < y.sum() < len(y)
    br = float(y.mean()) if len(y) else np.nan
    bs = float(brier_score_loss(y, p)) if len(y) else np.nan
    ref = br * (1 - br)
    return {"n": len(y), "base_rate": br, "mean_p": float(p.mean()) if len(y) else np.nan,
            "roc_auc": float(roc_auc_score(y, p)) if two else np.nan,
            "pr_auc": float(average_precision_score(y, p)) if two else np.nan,
            "brier": bs, "bss_vs_base_rate": 1 - bs / ref if ref > 0 else np.nan}


def _by(pred: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    rows = []
    for k, g in pred.group_by(keys, maintain_order=True):
        rows.append({**dict(zip(keys, k)), **_metrics(g["y"], g["p"])})
    return pl.DataFrame(rows).sort(keys)


def add_context(pred: pl.DataFrame, roi_pkl, slot_minutes) -> pl.DataFrame:
    """Attach month/season/LT and the activity state OBSERVABLE at issue time t
    (slots before t only): a_prev = any active slot in [t - 30 min, t);
    quiet3h = none in [t - 3 h, t)."""
    slots, active = build_active_slot_mask(roi_pkl, slot_minutes)
    k, k3 = max(1, 30 // slot_minutes), 180 // slot_minutes
    act = pl.DataFrame({"time": slots, "a": active.astype(np.int8)}).with_columns(
        pl.col("a").rolling_max(k, min_samples=1).shift(1).fill_null(0).alias("a_prev"),
        pl.col("a").rolling_max(k3, min_samples=1).shift(1).fill_null(0).alias("a_prev3h"))
    pred = pred.join(act.select("time", "a_prev", "a_prev3h"), on="time", how="left").with_columns(
        pl.col("a_prev").fill_null(0), pl.col("a_prev3h").fill_null(0))
    return pred.with_columns(
        pl.col("time").dt.month().replace_strict(SEASONS).alias("season"),
        (local_time_hour(pred["time"]) // 3 * 3).cast(pl.Int8).alias("lt_bin"),
        pl.when(pl.col("a_prev") == 1).then(pl.lit("LSTID in last 30 min"))
        .otherwise(pl.lit("none in last 30 min")).alias("state"))


# --------------------------------------------------------------------------- #
def reliability(pred, out_csv, out_png, n_bins=10):
    """All horizons on one reliability diagram, forecast histograms below."""
    S.apply()
    hs = sorted(pred["horizon_h"].unique().to_list())
    fig, (ax, axh) = plt.subplots(2, 1, figsize=(3.6, 4.6), sharex=True, layout="constrained",
                                  gridspec_kw={"height_ratios": [3, 1.1]})
    rows = []
    edges = np.linspace(0, 1, n_bins + 1)
    # reading aid: which side of the diagonal means under- vs over-forecast
    ax.fill_between([0, 1], [0, 1], 1, color="#e4eef8", lw=0, zorder=0)
    ax.fill_between([0, 1], 0, [0, 1], color="#fbeadf", lw=0, zorder=0)
    for x, y, txt in ((0.30, 0.62, "under-forecast\n(observed > forecast)"),
                      (0.70, 0.36, "over-forecast\n(observed < forecast)")):
        ax.text(x, y, txt, ha="center", va="center", rotation=45, rotation_mode="anchor",
                fontsize=6.5, color=S.INK2, linespacing=1.1)
    ax.plot([0, 1], [0, 1], color=S.MUTED, lw=0.8, ls=(0, (4, 3)))
    ax.text(0.97, 0.9, "perfect", rotation=45, ha="right", va="top", fontsize=6.5,
            color=S.INK2, rotation_mode="anchor", transform=ax.transData)
    for h in hs:
        g = pred.filter(pl.col("horizon_h") == h)
        p, y = g["p"].to_numpy(), g["y"].to_numpy()
        b = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
        for k in range(n_bins):
            m = b == k
            if m.any():
                rows.append({"horizon_h": h, "bin_lo": edges[k], "bin_hi": edges[k + 1],
                             "n": int(m.sum()), "mean_p": float(p[m].mean()),
                             "obs_freq": float(y[m].mean())})
        r = pl.DataFrame([x for x in rows if x["horizon_h"] == h])
        c = S.HORIZON.get(h, S.INK2)
        ax.plot(r["mean_p"], r["obs_freq"], "-o", color=c, ms=4, mec="white", mew=0.7,
                label=f"{h:g} h  (Brier {brier_score_loss(y, p):.3f})")
        axh.hist(p, bins=edges, histtype="step", color=c, lw=1.4)
    ax.set(xlim=(0, 1), ylim=(0, 1), ylabel="observed frequency", aspect="equal")
    ax.legend(loc="upper left", title="warning horizon", title_fontsize=7.5,
              alignment="left")
    S.title(ax, "a", "Reliability")
    axh.set_yscale("log")
    axh.set(xlabel="forecast probability", ylabel="slots (log)")
    axh.grid(False, axis="x")
    S.title(axh, "b", "Forecast distribution")
    fig.savefig(out_png); plt.close(fig)
    pl.DataFrame(rows).write_csv(out_csv)


def state_skill(pred, out_csv):
    onset = _by(pred.filter(pl.col("a_prev3h") == 0), ["horizon_h"]).with_columns(
        pl.lit("none in last 3 h").alias("state"))
    t = pl.concat([_by(pred, ["horizon_h"]).with_columns(pl.lit("all").alias("state")),
                   _by(pred, ["horizon_h", "state"]), onset], how="diagonal")
    t.sort("horizon_h", "state").write_csv(out_csv)
    return t


def season_lt(pred, out_csv_season, out_csv_lt, out_png):
    s = _by(pred, ["horizon_h", "season"])
    lt = _by(pred, ["horizon_h", "lt_bin"])
    s.write_csv(out_csv_season); lt.write_csv(out_csv_lt)
    S.apply()
    hs = sorted(pred["horizon_h"].unique().to_list())
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), layout="constrained",
                             gridspec_kw={"width_ratios": [1.15, 1.15, 0.8]})
    order = ["DJF", "MAM", "JJA", "SON"]
    mk = dict(ms=3.5, mec="white", mew=0.6)
    for h in hs:
        c = S.HORIZON.get(h, S.INK2)
        a = lt.filter(pl.col("horizon_h") == h).sort("lt_bin")
        x = a["lt_bin"].to_numpy() + 1.5
        axes[0].plot(x, a["base_rate"], "-o", color=c, **mk, label=f"{h:g} h")
        axes[0].plot(x, a["mean_p"], color=c, lw=1.1, ls=(0, (3, 2)))
        axes[1].plot(x, a["roc_auc"], "-o", color=c, **mk)
        b = s.filter(pl.col("horizon_h") == h)
        axes[2].plot(order, [b.filter(pl.col("season") == o)["roc_auc"][0] for o in order],
                     "-o", color=c, **mk)
    axes[0].plot([], [], color=S.INK2, lw=1.1, ls=(0, (3, 2)), label="forecast mean")
    axes[0].plot([], [], "-o", color=S.INK2, **mk, label="observed")
    axes[0].set(xlabel="local time (h, 10° E)", ylabel="P(≥1 LSTID in window)", ylim=(0, None))
    axes[1].set(xlabel="local time (h, 10° E)", ylabel="ROC AUC")
    axes[2].set(ylabel="ROC AUC")
    axes[2].grid(False, axis="x")
    S.title(axes[0], "a", "Frequency by local time")
    S.title(axes[1], "b", "Skill by local time")
    S.title(axes[2], "c", "Skill by season")
    for ax in axes[:2]:
        ax.set_xticks(range(0, 25, 6)); ax.set_xlim(0, 24)
    lo = min(axes[1].get_ylim()[0], axes[2].get_ylim()[0])
    hi = max(axes[1].get_ylim()[1], axes[2].get_ylim()[1])
    axes[1].set_ylim(lo, hi); axes[2].set_ylim(lo, hi)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=5)
    fig.savefig(out_png); plt.close(fig)



# --------------------------------------------------------------------------- #
# baselines on the same slots + bootstrap                                       #
# --------------------------------------------------------------------------- #
LATENCIES_MIN = (15, 60)            # latencies of the persistence baseline
FOLDS = [(2020, 2021), (2021, 2022), (2022, 2023), (2023, 2024), (2024, 2025)]


def persistence(pred, roi_pkl, slot_minutes, start_h=0.0, latencies=LATENCIES_MIN):
    """Persistence forecasts for the rows of `pred` (one horizon, one lead): the
    state s = activity in the latest slot observable at t (the slot ending L min
    before t), mapped to P(y | s) estimated on the fold's training years over the
    full catalogue grid. Adds columns p_pers<L>."""
    from drivers_features.density import fwd_block_target_on_grid
    h = float(pred["horizon_h"][0])
    slots, active = build_active_slot_mask(roi_pkl, slot_minutes)
    y_all = fwd_block_target_on_grid(roi_pkl, slots, start_h, start_h + h,
                                     slot_minutes=slot_minutes)
    yr_all = slots.dt.year().to_numpy()
    idx = np.searchsorted(slots.to_numpy(), pred["time"].to_numpy())
    out = pred
    for lat in latencies:
        k = lat // slot_minutes                       # slot ending at t - lat starts k+1 slots back
        s_all = np.concatenate([np.zeros(k + 1, bool), active[:-(k + 1)]])
        p = np.full(len(pred), np.nan)
        for train_end, test in FOLDS:
            tr = (yr_all <= train_end) & ~np.isnan(y_all)
            rate = {v: float(y_all[tr & (s_all == v)].mean()) for v in (False, True)}
            te = (pred["test_year"] == test).to_numpy()
            p[te] = np.where(s_all[idx[te]], rate[True], rate[False])
        out = out.with_columns(pl.Series(f"p_pers{lat}", p))
    return out


def _scores(y, p, p_ref):
    bs, bref = brier_score_loss(y, p), brier_score_loss(y, p_ref)
    return np.array([roc_auc_score(y, p), average_precision_score(y, p), bs, 1 - bs / bref])


SCORES = ["roc_auc", "pr_auc", "brier", "bss_clim"]


def bootstrap(df, models, ref="p_clim", n_boot=500, seed=0):
    """Day-block bootstrap within each test year. Returns per (year | 'mean') and
    model the point score and 95% interval, plus the GRU's margin over every
    other model. The fold mean averages the per-year scores of one resample."""
    rng = np.random.default_rng(seed)
    years = sorted(df["test_year"].unique().to_list())
    data = {}
    for yr in years:
        g = df.filter(pl.col("test_year") == yr)
        day = g["time"].dt.date().to_physical().to_numpy()
        _, inv = np.unique(day, return_inverse=True)
        rows_of = [np.where(inv == d)[0] for d in range(inv.max() + 1)]
        data[yr] = (g["y"].to_numpy(), {m: g[m].to_numpy() for m in models + [ref]}, rows_of)
    point = {yr: {m: _scores(y, P[m], P[ref]) for m in models} for yr, (y, P, _) in data.items()}
    boots = {yr: {m: [] for m in models} for yr in years}
    for _ in range(n_boot):
        for yr, (y, P, rows_of) in data.items():
            r = np.concatenate([rows_of[i] for i in rng.integers(0, len(rows_of), len(rows_of))])
            for m in models:
                boots[yr][m].append(_scores(y[r], P[m][r], P[ref][r]))
    out = []
    for key in years + ["mean"]:
        pt = {m: (np.mean([point[y][m] for y in years], 0) if key == "mean" else point[key][m])
              for m in models}
        bt = {m: (np.mean([np.array(boots[y][m]) for y in years], 0) if key == "mean"
                  else np.array(boots[key][m])) for m in models}
        for m in models:
            for i, sc in enumerate(SCORES):
                lo, hi = np.percentile(bt[m][:, i], [2.5, 97.5])
                out.append({"year": str(key), "model": m, "score": sc, "value": pt[m][i],
                            "lo": lo, "hi": hi})
                if m != "p":
                    d = bt["p"][:, i] - bt[m][:, i]
                    lo, hi = np.percentile(d, [2.5, 97.5])
                    out.append({"year": str(key), "model": f"gru_minus_{m}", "score": sc,
                                "value": pt["p"][i] - pt[m][i], "lo": lo, "hi": hi})
    return pl.DataFrame(out)


def _load_extra(name, path):
    """Predictions of another model as (time, horizon_h, <name>); a logistic file
    holds one variant."""
    d = pl.read_parquet(path)
    return d.select("time", "horizon_h", pl.col("p").alias(name))


def baselines_and_ci(pred, logit_path, roi_pkl, slot_minutes, out_csv, n_boot, extra=()):
    """GRU vs climatology, logistic+drivers and persistence on the same slots.
    `extra` = (name, path) of further models (the simulated-nowcast runs)."""
    lg = (pl.read_parquet(logit_path)
          .with_columns(pl.col("time").cast(pred["time"].dtype))
          .pivot(on="variant", index=["time", "horizon_h"], values="p")
          .rename({"climatology": "p_clim", "climatology_plus_drivers": "p_logit"}))
    rows = []
    for (h,), g in pred.group_by("horizon_h", maintain_order=True):
        g = persistence(g, roi_pkl, slot_minutes).join(lg, on=["time", "horizon_h"], how="inner")
        for name, path in extra:
            g = g.join(_load_extra(name, path).with_columns(pl.col("time").cast(g["time"].dtype)),
                       on=["time", "horizon_h"], how="inner")
        models = (["p", "p_logit", "p_clim"] + [f"p_pers{l}" for l in LATENCIES_MIN]
                  + [n for n, _ in extra])
        rows.append(bootstrap(g, models, n_boot=n_boot).with_columns(pl.lit(h).alias("horizon_h"),
                                                                    pl.lit(g.height).alias("n")))
        # persistence and GRU on the onset subset (past-only quiet 3 h)
        q = g.filter(pl.col("a_prev3h") == 0)
        for m in models:
            rows.append(pl.DataFrame([{"year": "onsets", "model": m, "score": sc, "value": v,
                                       "lo": np.nan, "hi": np.nan, "horizon_h": h, "n": q.height}
                                      for sc, v in zip(SCORES, _scores(q["y"].to_numpy(),
                                                                       q[m].to_numpy(),
                                                                       q["p_clim"].to_numpy()))]))
    t = pl.concat(rows, how="diagonal_relaxed").sort("horizon_h", "year", "model", "score")
    t.write_csv(out_csv)
    return t


def state_skill_models(pred, logit_path, nowcast_path, roi_pkl, slot_minutes, out_csv):
    """Table S1: GRU, logistic, persistence (15 min) and GRU + detector state (15 min)
    on the issue times split by the activity observable before t. Scores are means
    over the test years; n, base rate and mean forecast are pooled."""
    lg = (pl.read_parquet(logit_path).with_columns(pl.col("time").cast(pred["time"].dtype))
          .pivot(on="variant", index=["time", "horizon_h"], values="p")
          .select("time", "horizon_h", pl.col("climatology_plus_drivers").alias("p_logit")))
    now = _load_extra("p_now15", nowcast_path).with_columns(pl.col("time").cast(pred["time"].dtype))
    models = {"p": "GRU", "p_logit": "Logistic", "p_pers15": "Persistence (15-min delay)",
              "p_now15": "GRU + detector state (15-min delay)"}
    rows = []
    for (h,), g in pred.group_by("horizon_h", maintain_order=True):
        g = (persistence(g, roi_pkl, slot_minutes, latencies=(15,))
             .join(lg, on=["time", "horizon_h"]).join(now, on=["time", "horizon_h"]))
        for state, sub in (("LSTID in last 30 min", g.filter(pl.col("a_prev") == 1)),
                           ("none in last 3 h", g.filter(pl.col("a_prev3h") == 0))):
            for m, name in models.items():
                per = [_metrics(s["y"], s[m]) for _, s in sub.group_by("test_year")]
                rows.append({"horizon_h": h, "state": state, "model": name, "n": sub.height,
                             "base_rate": float(sub["y"].mean()), "mean_p": float(sub[m].mean()),
                             **{k: float(np.nanmean([d[k] for d in per]))
                                for k in ("roc_auc", "pr_auc", "brier")}})
    t = pl.DataFrame(rows)
    t.write_csv(out_csv)
    return t


def lead_curve(pred_paths, roi_pkl, slot_minutes, out_csv, n_boot):
    """GRU on windows [t+L, t+L+H] vs persistence (and the base-rate BSS)."""
    rows = []
    for lead, path in pred_paths:
        g = add_context(pl.read_parquet(path).filter(pl.col("horizon_h") == 3.0),
                        roi_pkl, slot_minutes)
        g = persistence(g, roi_pkl, slot_minutes, start_h=lead)
        # climatological reference for the BSS: each test year's own base rate
        g = g.with_columns(pl.col("y").mean().over("test_year").alias("p_base"))
        b = bootstrap(g, ["p"] + [f"p_pers{l}" for l in LATENCIES_MIN], ref="p_base", n_boot=n_boot)
        rows.append(b.filter(pl.col("year") == "mean").with_columns(pl.lit(float(lead)).alias("lead_h")))
    t = pl.concat(rows).with_columns(pl.col("score").str.replace("bss_clim", "bss_base_rate"))
    t.write_csv(out_csv)
    return t


YEAR_MODELS = [("p", "GRU", "#2e2380"), ("p_logit", "Logistic + drivers", "#a397f0"),
               ("p_pers15", "Persistence, 15 min", "#1baf7a"), ("p_clim", "Climatology", S.OTHER)]


def skill_by_year_figure(ci, pred, out_png):
    """ROC-AUC per test year with 95% bootstrap intervals (top) and the GRU's
    margin over the logistic baseline (bottom), one column per horizon."""
    S.apply()
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex="col", layout="constrained",
                            gridspec_kw={"height_ratios": [1.6, 1]})
    years = sorted(int(y) for y in ci["year"].unique() if y.isdigit())
    base = pred.group_by("horizon_h", "test_year").agg(pl.col("y").mean())
    for j, h in enumerate((3.0, 6.0)):
        top, bot = axs[0, j], axs[1, j]
        for k, (m, lab, col) in enumerate(YEAR_MODELS):
            g = (ci.filter((pl.col("model") == m) & (pl.col("score") == "roc_auc")
                           & (pl.col("horizon_h") == h) & pl.col("year").is_in([str(y) for y in years]))
                 .with_columns(pl.col("year").cast(pl.Int32)).sort("year"))
            x = g["year"].to_numpy() + (k - 1.5) * 0.08
            v = g["value"].to_numpy()
            top.errorbar(x, v, yerr=[v - g["lo"].to_numpy(), g["hi"].to_numpy() - v], color=col,
                         marker="o", ms=4, lw=1.4 if m == "p" else 1.0, capsize=0, label=lab,
                         zorder=3 if m == "p" else 2)
        top.set(ylim=(0.55, 0.95), ylabel="ROC-AUC" if j == 0 else None)
        S.title(top, "ab"[j], f"Skill by test year, {h:g} h")
        g = (ci.filter((pl.col("model") == "gru_minus_p_logit") & (pl.col("score") == "roc_auc")
                       & (pl.col("horizon_h") == h) & pl.col("year").is_in([str(y) for y in years]))
             .with_columns(pl.col("year").cast(pl.Int32)).sort("year"))
        v = g["value"].to_numpy()
        # light bar so the dark bootstrap whiskers stay visible inside it
        bot.bar(g["year"].to_numpy(), v, width=0.55, color="#c9c3f5", edgecolor="#2e2380", lw=0.8)
        bot.errorbar(g["year"].to_numpy(), v, yerr=[v - g["lo"].to_numpy(), g["hi"].to_numpy() - v],
                     fmt="none", ecolor=S.INK, lw=1.3, capsize=3, capthick=1.3)
        bot.axhline(0, color=S.MUTED, lw=0.8)
        bot.set(ylim=(-0.015, 0.085), ylabel="GRU − logistic" if j == 0 else None)
        S.title(bot, "cd"[j], "GRU margin over the logistic baseline")
        br = {r["test_year"]: r["y"] for r in base.filter(pl.col("horizon_h") == h).iter_rows(named=True)}
        bot.set_xticks(years, [f"{y}\n{100 * br[y]:.0f}%" for y in years])
    axs[0, 0].legend(loc="lower left", fontsize=6.5, ncol=2)
    fig.supxlabel("test year (base rate)", fontsize=8)
    fig.savefig(out_png); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred", type=Path,
                    default=REPO_ROOT / "data/models/gru_predictions_fwd.parquet")
    ap.add_argument("--logit", type=Path,
                    default=REPO_ROOT / "data/models/logistic_predictions_fwd.parquet")
    ap.add_argument("--leads", type=float, nargs="*", default=[1, 3],
                    help="leads with gru_predictions_fwd_lead<L>.parquet (L=0 is --pred, H=3)")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--nowcast", type=int, nargs="*", default=[15, 60],
                    help="delays (min) whose *_fwd_now<MIN>.parquet runs are scored too")
    args = ap.parse_args(argv)

    fcfg = load_feature_config(None)
    out_csv = REPO_ROOT / "data/models/gru_analysis"
    out_fig = REPO_ROOT / "figures/forecasting/gru"
    out_csv.mkdir(parents=True, exist_ok=True); out_fig.mkdir(parents=True, exist_ok=True)

    pred = add_context(pl.read_parquet(args.pred), fcfg.roi_pkl, fcfg.grid_minutes)
    reliability(pred, out_csv / "reliability.csv", out_fig / "reliability.png")
    st = state_skill(pred, out_csv / "skill_by_state.csv")
    season_lt(pred, out_csv / "skill_by_season.csv", out_csv / "skill_by_lt.csv",
              out_fig / "skill_season_lt.png")

    md = REPO_ROOT / "data/models"
    extra = [(f"p_{m}_now{L}", md / f"{m2}_predictions_fwd_now{L}.parquet")
             for L in args.nowcast for m, m2 in (("gru", "gru"), ("logit", "logistic"))]
    extra = [(n, f) for n, f in extra if f.exists()]
    ci = baselines_and_ci(pred, args.logit, fcfg.roi_pkl, fcfg.grid_minutes,
                          out_csv / "skill_ci.csv", args.n_boot, extra)
    skill_by_year_figure(ci, pred, out_fig / "skill_by_year.png")
    now15 = md / "gru_predictions_fwd_now15.parquet"
    if now15.exists():
        state_skill_models(pred, args.logit, now15, fcfg.roi_pkl, fcfg.grid_minutes,
                           out_csv / "skill_by_state_models.csv")
    print(ci.filter(pl.col("year").is_in(["mean", "onsets"])).to_pandas().round(3)
          .to_string(index=False))
    leads = [(0.0, args.pred)] + [(L, REPO_ROOT / f"data/models/gru_predictions_fwd_lead{L:g}.parquet")
                                  for L in args.leads]
    leads = [(L, p) for L, p in leads if p.exists()]
    if leads:
        lc = lead_curve([(L, p) for L, p in leads], fcfg.roi_pkl, fcfg.grid_minutes,
                        out_csv / "lead_curve.csv", args.n_boot)
        print(lc.to_pandas().round(3).to_string(index=False))
    print(st.select("horizon_h", "state", "n", "base_rate", "roc_auc", "pr_auc", "brier",
                    "bss_vs_base_rate").to_pandas().round(3).to_string(index=False))
    print(f"Saved -> {out_csv}  and  {out_fig}")


if __name__ == "__main__":
    main()
