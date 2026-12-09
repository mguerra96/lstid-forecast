"""Driver lag study: Figure 1 and Table S3 of the paper.

    python scripts/driver_lag.py

Figure: (a, b) combined [driver + climatology] AUC vs lag, OMNI solar wind
(time-shifted to the bow shock) and ground indices, with the climatology-only AUC
as reference; (c) ranking at each driver's best lag with the peak width; (d)
superposed-epoch means of the GRU drivers around LSTID onsets. Plus CSV tables
(curves, ranking, per-year best lags, superposed epoch, rise times).

Writes figures/lag/ and data/processed/driver_lag_*.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from drivers_features.config import load_config          # noqa: E402
from drivers_features import driver_lag as L             # noqa: E402
import figstyle as S                                      # noqa: E402

# Split the drivers by DATA SOURCE: OMNI solar-wind INPUTS (measured at L1,
# time-shifted by OMNI to the bow-shock nose) vs GROUND magnetometer RESPONSE
# indices. Plotting them in separate
# panels keeps each readable and shows the input->response lag offset.
L1_DRIVERS = {"E_KL", "Newell", "Bz", "Pressure"}
GROUND_DRIVERS = {"Hp30", "SME", "SMU", "SML", "IMAGE_IE", "SymH"}
# candidates the GRU does not use: grey, told apart by dash pattern + legend
GREY_DASH = {"Newell": (0, (4, 2)), "Bz": (0, (1, 1.5)), "Pressure": (0, (6, 2, 1, 2)),
             "SMU": (0, (4, 2)), "SML": (0, (1, 1.5))}

# the five GRU drivers keep their colour from every other figure; the other
# candidates are grey and labelled directly
GRU_KEY = {"Hp30": "hp30", "E_KL": "e_kl", "SME": "sme", "IMAGE_IE": "image_ie",
           "SymH": "sym_h"}
DRIVER_COLOR = {lab: S.DRIVER[k] for lab, k in GRU_KEY.items()}
NICE = {**{lab: S.LABEL[k] for lab, k in GRU_KEY.items()},
        "AkasofuEps": "Akasofu ε", "IMAGE_onset": "IMAGE onset", "Pressure": "P$_{dyn}$",
        "Bz": "B$_z$", "Bs": "B$_s$"}


def _color(lab):
    return DRIVER_COLOR.get(lab, S.OTHER)


def _load_saved(csv_dir):
    """Results of a previous run, restricted to the current L.DRIVERS (each
    driver is scanned on its own, so dropping one does not change the others)."""
    keep = [lab for _c, lab, _l in L.DRIVERS]
    cur = pl.read_csv(csv_dir / "driver_lag_curves.csv").filter(pl.col("driver").is_in(keep))
    ranking = (pl.read_csv(csv_dir / "driver_lag_ranking.csv")
               .filter(pl.col("driver").is_in(keep)).sort("auc_adj", descending=True))
    res = {}
    for r in ranking.iter_rows(named=True):
        c = cur.filter(pl.col("driver") == r["driver"]).sort("lag_h")
        res[r["driver"]] = L.LagResult(
            c["lag_h"].to_numpy(), c["spearman"].to_numpy(), c["auc_adj"].to_numpy(),
            r["best_lag_h"], r["auc_adj"], r["best_lag_corr_h"], r["spearman_at_bestcorr"],
            r["auc_clim"], (r["plateau_lo_h"], r["plateau_hi_h"]))
    sea = pl.read_csv(csv_dir / "driver_sea.csv")
    rise = pl.read_csv(csv_dir / "driver_sea_rise.csv")
    return res, ranking, sea, rise, int(rise["n_onsets"][0])


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replot", action="store_true", help="redraw from the saved CSVs")
    args = ap.parse_args()
    cfg = load_config()
    fig_dir = REPO_ROOT / "figures" / "lag"
    csv_dir = REPO_ROOT / "data" / "processed"
    fig_dir.mkdir(parents=True, exist_ok=True)
    sea_cols = list(GRU_KEY.values())
    if args.replot:
        res, ranking, sea, rise, n_onsets = _load_saved(csv_dir)
    else:
        res, ranking, sea, rise, n_onsets = _compute(cfg, csv_dir, sea_cols)
    _plot(cfg, res, ranking, sea, rise, n_onsets, sea_cols, fig_dir, csv_dir)


def _compute(cfg, csv_dir, sea_cols):
    res = L.lag_scan(cfg)
    layer = {label: lyr for _c, label, lyr in L.DRIVERS}

    # tidy long-form lag curves -> CSV
    rows = []
    for lab, r in res.items():
        for lag, sp, au in zip(r.lags, r.spearman, r.auc_adj):
            rows.append({"driver": lab, "layer": layer[lab], "lag_h": lag,
                         "spearman": sp, "auc_adj": au})
    pl.DataFrame(rows).write_csv(csv_dir / "driver_lag_curves.csv")
    ranking = L.ranking_table(res)
    by_year = L.lag_scan_by_year(cfg)
    by_year.write_csv(csv_dir / "driver_lag_by_year.csv")
    yr = by_year.group_by("driver").agg(
        pl.col("best_lag_h").median().alias("year_lag_median_h"),
        pl.col("best_lag_h").quantile(0.25).alias("year_lag_q25_h"),
        pl.col("best_lag_h").quantile(0.75).alias("year_lag_q75_h"))
    ranking = ranking.join(yr, on="driver", how="left").sort("auc_adj", descending=True)
    ranking.write_csv(csv_dir / "driver_lag_ranking.csv")
    sea, n_onsets = L.superposed_epoch(cfg, sea_cols)
    sea.write_csv(csv_dir / "driver_sea.csv")
    rise = L.rise_times(sea).with_columns(pl.lit(n_onsets).alias("n_onsets"))
    rise.write_csv(csv_dir / "driver_sea_rise.csv")
    return res, ranking, sea, rise, n_onsets


def _plot(cfg, res, ranking, sea, rise, n_onsets, sea_cols, fig_dir, csv_dir):

    # top row: the two lag panels (L1 | ground), shared y;
    # bottom row: ranking | coverage, sharing the driver axis
    S.apply()
    fig = plt.figure(figsize=(7.2, 6.6), layout="constrained")
    gs = fig.add_gridspec(2, 2)          # four equal panels
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1], sharey=ax1)
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    def _lag_panel(ax, keep, letter, title):
        order = sorted((l for l in keep if l in res), key=lambda l: -res[l].best_auc)
        for lab in order:
            r = res[lab]
            gru = lab in DRIVER_COLOR
            ax.plot(r.lags, r.auc_adj, color=_color(lab), lw=2.0 if gru else 1.2,
                    ls="-" if gru else GREY_DASH.get(lab, "-"), zorder=3 if gru else 2,
                    label=NICE.get(lab, lab))
            ax.plot(r.best_lag_auc, r.best_auc, "o", ms=4.5, color=_color(lab),
                    mec="white", mew=0.8, zorder=4)
        ax.legend(loc="upper right", fontsize=6.5, handlelength=2.6)
        ref = np.median([res[l].auc_clim for l in keep if l in res])
        ax.axhline(ref, color=S.INK2, lw=0.9, ls=(0, (1, 1.5)), zorder=1)
        ax.text(0.2, ref + 0.002, "climatology only", fontsize=6.5, color=S.INK2, va="bottom")
        ax.set_xlim(0, 12)
        ax.set_xticks(range(0, 13, 2))
        ax.set_xlabel("driver lag τ (h)")
        S.title(ax, letter, title)

    _lag_panel(ax1, L1_DRIVERS, "a", "Solar wind (OMNI, at the bow shock)")
    ax1.set_ylabel("AUC, driver + climatology")
    _lag_panel(ax2, GROUND_DRIVERS, "b", "Ground magnetometer indices")
    ax2.tick_params(labelleft=False)

    # (c) ranking at own best lag (horizontal bars) -------------------------- #
    rk = ranking.sort("auc_adj")
    labs = rk["driver"].to_list()
    aucs = rk["auc_adj"].to_numpy()
    lags = rk["best_lag_h"].to_numpy()
    plo, phi = rk["plateau_lo_h"].to_numpy(), rk["plateau_hi_h"].to_numpy()
    ypos = np.arange(len(labs))
    lo = 0.75
    ax3.barh(ypos, aucs - lo, left=lo, height=0.7, color=[_color(l) for l in labs])
    ax3.set_yticks(ypos, [NICE.get(l, l) for l in labs])
    ax3.set_xlim(lo, 0.95)
    ax3.set_xlabel("AUC · best lag (lags within 0.005 of the best AUC)")
    for y, a, lg, l0, l1 in zip(ypos, aucs, lags, plo, phi):
        ax3.text(a + 0.002, y, f"{a:.3f} · {lg:g} h ({l0:g}–{l1:g})", va="center",
                 fontsize=6.5, color=S.INK2)
    ax3.grid(False, axis="y")
    ax3.tick_params(axis="y", length=0)
    S.title(ax3, "c", "Ranking")

    # (d) superposed epoch around LSTID onsets (>= 3 h quiet before) --------- #
    for k in sea_cols:
        g = sea.filter(pl.col("driver") == k).sort("offset_h")
        x = g["offset_h"].to_numpy()
        ax4.fill_between(x, g["lo"].to_numpy(), g["hi"].to_numpy(), color=S.DRIVER[k],
                         alpha=0.18, lw=0)
        hr = rise.filter(pl.col("driver") == k)["half_rise_h"][0]
        ax4.plot(x, g["mean"].to_numpy(), color=S.DRIVER[k], lw=1.4,
                 label=f"{S.LABEL[k]}  ({hr:+g} h)".replace("-", "−"))
        ax4.plot(hr, g.filter(pl.col("offset_h") == hr)["mean"][0], "o", ms=5,
                 color=S.DRIVER[k], mec="white", mew=0.8, zorder=4)
    ax4.axvline(0, color=S.MUTED, lw=0.8, ls=(0, (2, 2)))
    ax4.set(xlim=(-12, 6), xlabel="time from LSTID onset (h)", ylabel="mean driver (z)")
    ax4.set_xticks(range(-12, 7, 3))
    ax4.legend(loc="upper left", fontsize=6.5, handlelength=1.2,
               title="half-rise before onset", title_fontsize=6.5, alignment="left")
    S.title(ax4, "d", f"Around {n_onsets} onsets")
    cov = L.coverage(cfg)
    cov.write_csv(csv_dir / "driver_lag_coverage.csv")

    out = fig_dir / "driver_lag_overview.png"
    fig.savefig(out)
    print("Ranking (adjusted AUC, own best lag):")
    print(ranking.to_pandas().to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nSaved -> {out}")
    print(rise.to_pandas().to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"Saved CSV -> {csv_dir}/driver_lag_*.csv, driver_sea*.csv")


if __name__ == "__main__":
    main()
