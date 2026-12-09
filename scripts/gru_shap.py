"""SHAP explanations of the saved GRU fold models (paper Section 5; Figures 4-7).

    python scripts/gru_shap.py --horizons 3 6              # global (Figures 4, 5)
    python scripts/gru_shap.py --horizons 3 6 --events     # event studies (Figures 6, 7)

Explains the CALIBRATED logit (the GRU logit passed through the fold's beta
calibration, which is differentiable), so exp(SHAP) multiplies the odds of the
probability actually issued. Uses shap.GradientExplainer (expected gradients), with a
random sample of the fold's training period as background.

Global mode: a random sample of each fold's test-year slots.
  * global importance: mean |SHAP| per input channel, summed over time steps
  * temporal profile: mean |SHAP| per channel and per lag (0 = slot ending at t)
    -> the lag at which the model draws on each driver (compare with the lag study)

Events mode (--events [DAY ...]): every slot from day-1 to day+2 is
explained with the fold model whose test year is the event's year (so every
case is out-of-sample). The figure gets a band-passed TEC keogram panel when
data/models/gru_shap/keogram_<day>.npz exists (scripts/event_keograms.py). Default cases: the deepest-SymH 2025 storm
(2025-11-12, Hp30 9.33) and a moderate day after a quiet one (2025-10-07: max Hp30 4.67, previous day 2.67). Per slot, the signed
contribution of each driver (summed over lags, its missing-data mask included)
and of the climatology channels together. Per storm and driver: time of the
peak positive contribution and of its first rise above half that peak, to test
whether solar wind (E_KL) leads the geomagnetic indices.

Writes data/models/gru_shap/ (CSVs, parquet, raw .npz) and figures/forecasting/gru/.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from drivers_features.config import load_config as load_feature_config  # noqa: E402
from drivers_features.density import build_active_slot_mask  # noqa: E402
from drivers_models import recurrent as R  # noqa: E402

import figstyle as S  # noqa: E402

DRIVER_LABELS = {k: S.LABEL[k] for k in R.DRIVERS}
GROUP_COLORS = S.DRIVER
CHANNEL_LABELS = {**DRIVER_LABELS, "f107": "F10.7", "sza": "SZA",
                  **{f"{f}_{k}{u}": f"{'LT' if u == 'h' else 'month'} {f} ({p})"
                     for f in ("sin", "cos") for k, u, p in
                     (("1", "h", "24 h"), ("2", "h", "12 h"), ("1", "m", "12 mo"), ("2", "m", "6 mo"))}}


def channel_names(ck) -> list[str]:
    cols = list(ck["feat_cols"])
    return cols + [f"{cols[g]}_observed" for g in ck["stats"]["gappy"]]


def channel_group(name: str) -> str:
    """Driver a channel belongs to (its mask included); everything else is climatology."""
    base = name.removesuffix("_observed")
    return base if base in DRIVER_LABELS else "climatology"


def explain(path, frame, ex_t, n_background, rng):
    """SHAP values (n, L, C) of the fold model's logit at the slots `ex_t`,
    plus the calibrated probability there."""
    import shap
    import torch

    net, ck = R.load_fold(path)

    cal = ck["calibrator"]
    if cal is not None and not isinstance(cal, R.BetaCalibration):
        raise ValueError("SHAP on the calibrated logit needs beta calibration")
    w = (torch.zeros(2) if cal is None else
         torch.zeros(2).index_put_((torch.tensor(cal.cols),),
                                   torch.tensor(cal.lr.coef_[0], dtype=torch.float32)))
    b = 0.0 if cal is None else float(cal.lr.intercept_[0])

    class Logit2D(torch.nn.Module):   # GradientExplainer wants (n, outputs)
        def __init__(self, m):
            super().__init__(); self.m = m

        def forward(self, x):
            z = self.m(x)
            if cal is None:
                return z.unsqueeze(-1)
            # beta map on [ln p, -ln(1-p)] = [logsigmoid(z), softplus(z)]
            f = torch.stack([torch.nn.functional.logsigmoid(z),
                             torch.nn.functional.softplus(z)], -1)
            return (f @ w + b).unsqueeze(-1)

    usable = frame["time"][ck["lookback"] - 1:]
    train_t = usable.filter(usable.dt.year() <= ck["train_end"])
    bg_t = train_t.gather(rng.choice(len(train_t), min(n_background, len(train_t)),
                                     replace=False))
    bg = torch.tensor(R.fold_sequences(ck, frame, bg_t))
    ex = torch.tensor(R.fold_sequences(ck, frame, ex_t))
    sv = shap.GradientExplainer(Logit2D(net), bg).shap_values(ex)
    sv = np.asarray(sv[0] if isinstance(sv, list) else sv)
    if sv.ndim == 4:                      # (n, L, F, outputs)
        sv = sv[..., 0]
    with torch.no_grad():
        p = torch.sigmoid(net(ex)).numpy()
    if ck["calibrator"] is not None:
        p = ck["calibrator"].predict(p)
    return sv, p, ck


# --------------------------------------------------------------------------- #
def memory_lags(prof: pl.DataFrame) -> pl.DataFrame:
    """Per driver and horizon, the lag within which 50% / 90% of its mean |SHAP|
    is accumulated (the GRU's profile always peaks at lag 0, so the peak lag
    says nothing; these say how far back the model reaches)."""
    rows = []
    for (h, c), d in (prof.filter(pl.col("channel").is_in(list(DRIVER_LABELS)))
                      .sort("lag_h").group_by("horizon_h", "channel", maintain_order=True)):
        cs = np.cumsum(d["mean_abs_shap"].to_numpy()); cs /= cs[-1]
        lag = d["lag_h"].to_numpy()
        rows.append({"horizon_h": h, "channel": c, "lag50_h": float(lag[np.argmax(cs >= 0.5)]),
                     "lag90_h": float(lag[np.argmax(cs >= 0.9)])})
    return pl.DataFrame(rows).sort("horizon_h", "channel")


def run_global(args, frame, preds, step_h, rng, out_csv, out_fig):
    imp_rows, prof_rows = [], []
    for h in args.horizons:
        paths = sorted(args.model_dir.glob(f"{args.kind}_H{h:g}_test*.pt"))
        if not paths:
            raise FileNotFoundError(f"no models for H={h:g} in {args.model_dir}")
        pred_h = preds.filter(pl.col("horizon_h") == h)
        all_sv, all_t = [], []
        for p in paths:
            test_year = int(p.stem.rsplit("test", 1)[1])
            test_t = pred_h.filter(pl.col("test_year") == test_year)["time"]
            ex_t = test_t.gather(np.sort(rng.choice(
                len(test_t), min(args.n_explain, len(test_t)), replace=False)))
            sv, _, ck = explain(p, frame, ex_t, args.n_background, rng)
            all_sv.append((sv, channel_names(ck))); all_t.append(ex_t)
            print(f"H={h:g} h {p.name}: explained {len(ex_t)} slots", flush=True)
        # folds can differ in mask channels (a feature is 'gappy' only if its TRAIN
        # missing rate is high); a channel a fold lacks contributes 0 there
        names = list(dict.fromkeys(c for _, cs in all_sv for c in cs))
        sv = np.concatenate([np.stack([s[..., cs.index(c)] if c in cs else np.zeros(s.shape[:2])
                                       for c in names], axis=-1) for s, cs in all_sv])
        np.savez_compressed(out_csv / f"shap_{args.kind}_H{h:g}.npz", shap=sv,
                            time=pl.concat(all_t).cast(pl.Int64).to_numpy(),
                            channels=np.array(names))
        L = sv.shape[1]
        lags = (L - 1 - np.arange(L)) * step_h          # step k ends at t - lag
        glob = np.abs(sv.sum(axis=1)).mean(axis=0)       # net contribution per channel
        for c, v in zip(names, glob):
            imp_rows.append({"horizon_h": h, "channel": c, "mean_abs_shap": float(v)})
        prof = np.abs(sv).mean(axis=0)                   # (L, C)
        for k in range(L):
            for j, c in enumerate(names):
                prof_rows.append({"horizon_h": h, "channel": c, "lag_h": float(lags[k]),
                                  "mean_abs_shap": float(prof[k, j])})

    imp = pl.DataFrame(imp_rows).sort("horizon_h", "mean_abs_shap", descending=[False, True])
    prof = pl.DataFrame(prof_rows)
    imp.write_csv(out_csv / f"shap_importance_{args.kind}.csv")
    prof.write_csv(out_csv / f"shap_temporal_{args.kind}.csv")

    peaks = memory_lags(prof)
    peaks.write_csv(out_csv / f"shap_memory_{args.kind}.csv")
    plot_global(imp, prof, list(args.horizons), out_fig / f"shap_{args.kind}.png")
    plot_climatology(out_csv, frame, load_feature_config(None).roi_pkl, round(step_h * 60), args.kind, list(args.horizons),
                     out_fig / f"shap_climatology_{args.kind}.png")

    print(imp.to_pandas().round(4).to_string(index=False))
    print(peaks.to_pandas().to_string(index=False))
    print(f"Saved -> {out_csv}  and  {out_fig / f'shap_{args.kind}.png'}")


def plot_climatology(out_csv, frame, roi_pkl, slot_minutes, kind, hs, out_png):
    """Local time at fixed forcing: (a) observed occurrence by LT for Hp30 classes
    (data, 2015-2025, model-free); (b) the local-time SHAP of the GRU as an odds
    factor over all test slots (model). Reads the saved .npz."""
    from drivers_features.climatology import local_time_hour
    S.apply()
    fig, (axd, axm) = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained")
    mk = dict(ms=3, mec="white", mew=0.5)

    slots, active = build_active_slot_mask(roi_pkl, slot_minutes)
    occ = (pl.DataFrame({"time": slots, "a": active.astype(np.float64)})
           .join(frame.select("time", "hp30"), on="time").drop_nulls("hp30")
           .with_columns(lt=local_time_hour(pl.col("time")).floor(),
                         cls=pl.when(pl.col("hp30") < 2).then(pl.lit("Hp30 < 2"))
                         .when(pl.col("hp30") < 4).then(pl.lit("2 ≤ Hp30 < 4"))
                         .otherwise(pl.lit("Hp30 ≥ 4"))))
    for cls, c in (("Hp30 ≥ 4", S.INK), ("2 ≤ Hp30 < 4", S.INK2), ("Hp30 < 2", S.MUTED)):
        a = occ.filter(pl.col("cls") == cls).group_by("lt").agg(pl.col("a").mean()).sort("lt")
        axd.plot(a["lt"] + 0.5, 100 * a["a"], "-o", color=c, **mk, label=cls)
    axd.set(xlabel="local time (h, 10° E)", ylabel="slots with an LSTID (%)", ylim=(0, None))
    axd.legend(loc="upper left", title="forcing at t", title_fontsize=7.5, alignment="left")
    S.title(axd, "a", "Observed, by forcing class")

    for h in hs:
        z = np.load(out_csv / f"shap_{kind}_H{h:g}.npz")
        names = list(z["channels"])
        s_lt = z["shap"].sum(axis=1)[:, [names.index(c) for c in
                                         ("sin_1h", "cos_1h", "sin_2h", "cos_2h")]].sum(axis=1)
        t = pl.Series("time", z["time"]).cast(pl.Datetime("us", "UTC"))
        d = (pl.DataFrame({"time": t, "s": s_lt, "lt": local_time_hour(t).floor()})
             .join(frame.select("time", "hp30"), on="time", how="left"))
        col = S.HORIZON.get(h, S.INK2)
        a = d.group_by("lt").agg(pl.col("s").mean()).sort("lt")
        axm.plot(a["lt"] + 0.5, a["s"], "-o", color=col, **mk, label=f"{h:g} h warning")
    axm.axhline(0, color=S.MUTED, lw=0.7)
    axm.set(xlabel="local time (h, 10° E)", ylabel="odds factor from local time")
    S.odds_axis(axm)
    axm.legend(loc="upper left", fontsize=7)
    S.title(axm, "b", "Learned by the GRU (SHAP)")
    for ax in (axd, axm):
        ax.set_xticks(range(0, 25, 6)); ax.set_xlim(0, 24)
    fig.savefig(out_png); plt.close(fig)
    print(f"Saved -> {out_png}")


def plot_global(imp, prof, hs, out_png):
    """(a) dot plot of mean |SHAP| per channel, one dot per horizon;
    (b-d) per-horizon temporal profile of the five drivers."""
    imp = imp.filter(~pl.col("channel").str.ends_with("_observed"))  # masks: ~0, not all folds
    S.apply()
    fig = plt.figure(figsize=(7.2, 4.6), layout="constrained")
    gs = fig.add_gridspec(len(hs), 2, width_ratios=[1.1, 1])
    ax = fig.add_subplot(gs[:, 0])
    order = (imp.group_by("channel").agg(pl.col("mean_abs_shap").mean())
             .sort("mean_abs_shap")["channel"].to_list())
    y = {c: i for i, c in enumerate(order)}
    for c in order:
        v = imp.filter(pl.col("channel") == c)["mean_abs_shap"].to_numpy()
        ax.plot([v.min(), v.max()], [y[c]] * 2, color=S.GRID, lw=3, solid_capstyle="round", zorder=1)
    for h in hs:
        a = imp.filter(pl.col("horizon_h") == h)
        ax.plot(a["mean_abs_shap"], [y[c] for c in a["channel"]], "o", ms=5, mec="white", mew=0.7,
                color=S.HORIZON.get(h, S.INK2), label=f"{h:g} h", zorder=3)
    ax.set_yticks(range(len(order)), [CHANNEL_LABELS.get(c, c) for c in order])
    for c, tl in zip(order, ax.get_yticklabels()):
        if c in DRIVER_LABELS:     # identity swatch next to each driver
            tl.set_fontweight("bold")
            ax.plot(-0.035, y[c], "s", ms=5, color=GROUP_COLORS[c], transform=ax.get_yaxis_transform(),
                    clip_on=False)
    ax.tick_params(axis="y", length=0, pad=12)
    ax.grid(False, axis="y")
    ax.set_xlim(0, None)
    S.odds_axis(ax, "x")
    ax.set_xlabel("typical odds factor, exp(mean |SHAP|)")
    ax.legend(title="warning horizon", loc="lower right", title_fontsize=7.5, alignment="left")
    S.title(ax, "a", "Global importance")

    share = None
    for j, h in enumerate(hs):
        axp = fig.add_subplot(gs[j, 1], sharex=share, sharey=share)
        share = share or axp
        tot = prof.filter(pl.col("horizon_h") == h)["mean_abs_shap"].sum() / 100
        for c in DRIVER_LABELS:
            d = prof.filter((pl.col("horizon_h") == h) & (pl.col("channel") == c)).sort("lag_h")
            axp.plot(d["lag_h"], d["mean_abs_shap"] / tot, color=GROUP_COLORS[c], lw=1.5,
                     label=DRIVER_LABELS[c])
        axp.set_xlim(0, 12)
        axp.set_ylim(0, None)
        axp.text(0.98, 0.92, f"{h:g} h warning", transform=axp.transAxes, ha="right", va="top",
                 fontsize=7.5, color=S.INK2)
        if j < len(hs) - 1:
            axp.tick_params(labelbottom=False)
        if j == 0:
            S.title(axp, "b", "Attribution vs lag")
            axp.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.45, 0.88), fontsize=7,
                       columnspacing=1.0, handlelength=1.2)
        if j == len(hs) // 2:
            axp.set_ylabel(f"% of all attribution per {60 * np.diff(np.unique(prof['lag_h'].to_numpy()))[0]:g}-min step")
    tot = prof.group_by("horizon_h").agg(pl.col("mean_abs_shap").sum().alias("tot") / 100)
    drv = prof.filter(pl.col("channel").is_in(list(DRIVER_LABELS))).join(tot, on="horizon_h")
    share.set_ylim(0, 1.05 * (drv["mean_abs_shap"] / drv["tot"]).max())
    axp.set_xlabel("lag before issue time t (h)")
    fig.savefig(out_png); plt.close(fig)


# --------------------------------------------------------------------------- #
def rise_times(times, contrib: dict) -> list[dict]:
    """Per group: time of the peak positive contribution and of the upward
    crossing of half that peak that leads into it (None when never positive)."""
    rows = []
    for g, c in contrib.items():
        k = int(np.argmax(c))
        if c[k] <= 0:
            rows.append({"group": g, "peak": float(c[k]), "t_peak": None, "t_half_rise": None})
            continue
        below = np.flatnonzero(c[:k] < c[k] / 2)         # last dip before the peak
        half = int(below[-1]) + 1 if len(below) else 0
        rows.append({"group": g, "peak": float(c[k]), "t_peak": times[k],
                     "t_half_rise": times[half]})
    return rows


PLOT_WINDOWS = {"2025-11-12": ("2025-11-11T12:00", "2025-11-14T00:00"),   # paper Figure 6
                "2025-10-07": ("2025-10-06T06:00", "2025-10-08T06:00")}   # paper Figure 7


def run_events(args, frame, fcfg, rng, out_csv, out_fig):
    slots, active = build_active_slot_mask(fcfg.roi_pkl, fcfg.grid_minutes)
    act = pl.DataFrame({"time": slots, "a": active})
    hs = list(args.horizons)
    groups = ["e_kl", "image_ie", "hp30", "climatology"]
    shap_rows, rise_rows = [], []
    saved = pl.read_parquet(out_csv / f"events_shap_{args.kind}.parquet") if args.replot else None
    for day in [dt.date.fromisoformat(d) for d in args.events]:
        t0 = dt.datetime.combine(day, dt.time(), tzinfo=dt.timezone.utc) - dt.timedelta(days=1)
        t1 = t0 + dt.timedelta(days=3)
        win = lambda df: df.filter((pl.col("time") >= t0) & (pl.col("time") < t1))
        f = win(frame)
        symh, hpmax = f["sym_h"].min(), f["hp30"].max()
        ex_t = f["time"]
        res = {}
        for h in hs:
            if saved is not None:   # --replot: reuse the saved per-slot contributions
                d = saved.filter((pl.col("storm") == str(day)) & (pl.col("horizon_h") == h))
                res[h] = (d.filter(pl.col("group") == groups[0])["p"].to_numpy(),
                          {g: d.filter(pl.col("group") == g)["shap"].to_numpy() for g in groups})
                continue
            path = args.model_dir / f"{args.kind}_H{h:g}_test{day.year}.pt"
            sv, p, ck = explain(path, frame, ex_t, args.n_background, rng)
            net = sv.sum(axis=1)                         # (n, C) signed, summed over lags
            gid = np.array([channel_group(c) for c in channel_names(ck)])
            contrib = {g: net[:, gid == g].sum(axis=1) for g in groups}
            res[h] = (p, contrib)
            times = ex_t.to_list()
            for g, c in contrib.items():
                shap_rows.append(pl.DataFrame({"storm": str(day), "horizon_h": h, "group": g,
                                               "time": ex_t, "shap": c, "p": p}))
            for r in rise_times(times, contrib):
                rise_rows.append({"storm": str(day), "min_symh": symh, "max_hp30": hpmax,
                                  "horizon_h": h, **r})
            print(f"{day} H={h:g} h: explained {len(ex_t)} slots", flush=True)
        keo = out_csv / f"keogram_{day}.npz"     # from scripts/event_keograms.py
        keo = dict(np.load(keo)) if keo.exists() else None
        if str(day) in PLOT_WINDOWS:             # crop the plot only; SHAP rows stay day-1..day+2
            a, b = (dt.datetime.fromisoformat(s).replace(tzinfo=dt.timezone.utc) for s in PLOT_WINDOWS[str(day)])
            m = ((f["time"] >= a) & (f["time"] < b)).to_numpy()
            f = f.filter(pl.Series(m))
            res = {h: (p[m], {g: c[m] for g, c in cs.items()}) for h, (p, cs) in res.items()}
            if keo is not None:
                k = (keo["t"] >= np.datetime64(a.replace(tzinfo=None))) & (keo["t"] < np.datetime64(b.replace(tzinfo=None)))
                keo = {**keo, "X": keo["X"][:, k], "t": keo["t"][k]}
            symh, hpmax = f["sym_h"].min(), f["hp30"].max()
        plot_event(day, symh, hpmax, f, act.filter((pl.col("time") >= f["time"][0]) & (pl.col("time") <= f["time"][-1])),
                   res, groups, out_fig / f"event_{args.kind}_{day}.png", keo=keo)

    if saved is not None:
        print(f"Replotted -> {out_fig}/event_{args.kind}_*.png")
        return
    pl.concat(shap_rows).write_parquet(out_csv / f"events_shap_{args.kind}.parquet")
    rise = pl.DataFrame(rise_rows)
    rise.write_csv(out_csv / f"events_rise_{args.kind}.csv")
    print(rise.select("storm", "horizon_h", "group", "peak", "t_half_rise", "t_peak")
          .to_pandas().round(3).to_string(index=False))
    print(f"Saved -> {out_csv}  and  {out_fig}/event_{args.kind}_*.png")


def plot_event(day, symh, hpmax, f, a, res, groups, out_png, shap_h=6.0, keo=None, keo_lim=0.15):
    """Drivers (one panel each), the band-passed GNSS TEC keogram (if `keo`),
    forecast per horizon, then the signed SHAP contributions of the `shap_h`
    horizon stacked above/below zero."""
    import matplotlib.dates as mdates
    from matplotlib.patches import Patch

    S.apply()
    hs = list(res)
    nk = int(keo is not None)                    # keogram, if any, is the top panel
    ratios = [1.3] * nk + [0.7, 0.7, 0.7, 1.1, 1.5]
    fig, axes = plt.subplots(len(ratios), 1, figsize=(7.2, 6.8 + 1.3 * (keo is not None)),
                             sharex=True, layout="constrained", gridspec_kw={"height_ratios": ratios})
    axp, axs = axes[-2], axes[-1]
    t = f["time"]
    step = t[1] - t[0]
    for ts, on in a.iter_rows():
        if on:   # active slot = [ts, ts + step)
            for ax in axes:
                ax.axvspan(ts, ts + step, color=S.ACTIVE, lw=0, zorder=0)
    for ax, col, lab in zip(axes[nk:nk + 3], ("e_kl", "image_ie", "hp30"),
                            ("E$_{KL}$\n(mV/m)", "IMAGE IE\n(nT)", "Hp30")):
        ax.plot(t, f[col], color=GROUP_COLORS[col], lw=1.2)
        ax.set_ylabel(lab)
    if keo is not None:
        axk, kt = axes[0], mdates.date2num(keo["t"])
        dx = kt[1] - kt[0]
        im = axk.imshow(keo["X"], cmap="RdBu_r", vmin=-keo_lim, vmax=keo_lim, aspect="auto",
                        origin="upper", interpolation="nearest", rasterized=True, zorder=1,
                        extent=[kt[0] - dx / 2, kt[-1] + dx / 2, keo["lats"].min(), keo["lats"].max()])
        axk.set_ylabel("latitude\n(°N)")
        cb = fig.colorbar(im, cax=axk.inset_axes([1.005, 0.0, 0.01, 1.0]), ticks=[-keo_lim, 0, keo_lim])
        cb.set_label("dTEC\n(TECu)")
    for h, (p, _) in res.items():
        axp.plot(t, p, color=S.HORIZON.get(h, S.INK2), lw=1.5, label=f"{h:g} h")
    axp.set_ylim(0, 1.02)
    axp.set_ylabel("P(LSTID)")
    axp.legend(loc="lower left", bbox_to_anchor=(0, 0.98), ncol=len(hs) + 1,
               handles=[Patch(alpha=0, label="warning horizon:")]
               + axp.get_legend_handles_labels()[0], borderaxespad=0)

    tn = mdates.date2num(t.to_list())
    # stacked above/below zero; the group with the largest mean |SHAP| in the
    # window sits next to zero, the weakest on the outside
    contrib = {g: np.nan_to_num(c) for g, c in res[shap_h][1].items()}
    pos, neg = np.zeros(len(tn)), np.zeros(len(tn))
    for g in sorted(groups, key=lambda g: -np.abs(contrib[g]).mean()):
        up, dn = np.clip(contrib[g], 0, None), np.clip(contrib[g], None, 0)
        axs.fill_between(tn, pos, pos + up, color=GROUP_COLORS[g], lw=0.3, ec="white")
        axs.fill_between(tn, neg, neg + dn, color=GROUP_COLORS[g], lw=0.3, ec="white")
        pos += up; neg += dn
    axs.axhline(0, color=S.INK2, lw=0.6)
    axs.plot(tn, pos + neg, color="white", lw=2.2)      # net factor = product of all
    axs.plot(tn, pos + neg, color=S.INK, lw=1.0, label="net")
    axs.set_ylabel(f"odds factor\n({shap_h:g} h warning)")
    handles = [Patch(color=GROUP_COLORS[g], label=S.LABEL[g]) for g in groups]
    handles.append(plt.Line2D([], [], color=S.INK, lw=1.0, label="net"))
    handles.append(Patch(color=S.ACTIVE, label="observed LSTID"))
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles))
    loc = mdates.HourLocator(byhour=[0, 6, 12, 18])
    axes[-1].xaxis.set_major_locator(loc)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc, show_offset=False))
    axes[-1].set_xlabel("UT")
    axes[-1].set_xlim(tn[0], tn[-1])
    for ax in axes:
        ax.grid(False, axis="y")
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))
    if keo is not None:
        axes[0].set_yticks([40, 45, 50, 55])
    S.odds_axis(axs)
    axes[0].set_title(f"{day}   max Hp30 {hpmax:.2f},  min SYM-H {symh:.0f} nT", fontweight="bold")
    fig.savefig(out_png); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kind", default="fwd")
    ap.add_argument("--horizons", type=float, nargs="+", default=[3, 6])
    ap.add_argument("--model-dir", type=Path, default=REPO_ROOT / "data/models/gru_models")
    ap.add_argument("--pred", type=Path, default=None)
    ap.add_argument("--events", nargs="*", default=None, metavar="DAY",
                    help="event-study mode; no days = the three default cases")
    ap.add_argument("--n-explain", type=int, default=400, help="per fold (global mode)")
    ap.add_argument("--n-background", type=int, default=200, help="per fold")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--replot", action="store_true",
                    help="redraw the figures from the saved results, no SHAP")
    args = ap.parse_args(argv)

    fcfg = load_feature_config(None)
    out_csv = REPO_ROOT / "data/models/gru_shap"
    out_fig = REPO_ROOT / "figures/forecasting/gru"
    out_csv.mkdir(parents=True, exist_ok=True); out_fig.mkdir(parents=True, exist_ok=True)
    frame, _ = R.build_raw_frame_at(fcfg.features_path, fcfg.roi_pkl, fcfg.grid_minutes,
                                    R.CLIMATOLOGY_STATIC, drivers=R.DRIVERS + ["sym_h"])  # SYM-H: event-title context only
    if args.replot and args.events is None:
        plot_global(pl.read_csv(out_csv / f"shap_importance_{args.kind}.csv"),
                    pl.read_csv(out_csv / f"shap_temporal_{args.kind}.csv"),
                    list(args.horizons), out_fig / f"shap_{args.kind}.png")
        plot_climatology(out_csv, frame, fcfg.roi_pkl, fcfg.grid_minutes, args.kind, list(args.horizons),
                         out_fig / f"shap_climatology_{args.kind}.png")
        return
    rng = np.random.default_rng(args.seed)
    if args.events is not None:
        args.events = args.events or ["2025-11-12", "2025-10-07"]
        run_events(args, frame, fcfg, rng, out_csv, out_fig)
    else:
        preds = pl.read_parquet(args.pred or REPO_ROOT / f"data/models/gru_predictions_{args.kind}.parquet")
        run_global(args, frame, preds, fcfg.grid_minutes / 60.0, rng, out_csv, out_fig)


if __name__ == "__main__":
    main()
