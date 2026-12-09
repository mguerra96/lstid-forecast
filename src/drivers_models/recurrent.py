"""GRU warning of LSTID activity.

Input at issue time t: the sequence of the driver values (causal 15-min means;
Hp30 = last completed 30-min interval) and the climatology channels over the L
slots ending at t. No LSTID history is fed in. Target: y = 1 if any slot in
[t, t+H] (or [t+lead, t+lead+H]) is active.

Standardization (and NaN -> 0 after standardizing, with an "observed" mask for
gappy channels) is fit on the training rows only. Rolling-origin folds; the last
15% of each training span is held out for early stopping (on PR-AUC) and for the
beta calibration (Kull et al., 2017) of the issued probability.

torch is imported inside the functions, so the rest of the package works without it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

DRIVERS = ["hp30", "e_kl", "image_ie"]          # the paper's three drivers
CLIMATOLOGY_STATIC = ["f107", "sza"]           # non-cyclic controls read from the table
HARMONICS = ["sin_1m", "cos_1m", "sin_2m", "cos_2m", "sin_1h", "cos_1h", "sin_2h", "cos_2h"]


def _round_to_grid(times, minutes):
    ts = pl.Series(times).cast(pl.Datetime("us")).dt.replace_time_zone("UTC")
    epoch_min = ts.dt.epoch(time_unit="us") / 1_000_000 / 60
    rounded_min = (epoch_min / minutes).round(0) * minutes
    return ((rounded_min * 60 * 1_000_000).cast(pl.Int64)
            .cast(pl.Datetime("us")).dt.replace_time_zone("UTC"))


def build_raw_frame_at(features_path, roi_pkl, slot_minutes,
                       features_static, drivers=None) -> tuple[pl.DataFrame, list[str]]:
    """Driver + climatology + activity frame on a regular `slot_minutes` grid over
    the catalogue span. y = 1 if any train's [start_time, end_time] overlaps the
    slot. Drivers enter as the mean over the slot ending at t, [t - slot, t);
    f107 (previous day) and SZA are sampled at t; season and local-time (10 E)
    harmonics as in the tabular dataset."""
    drivers = DRIVERS if drivers is None else drivers
    from drivers_features.build import causal_view
    from drivers_features.climatology import local_time_hour
    from drivers_features.density import build_active_slot_mask, load_trains
    ref = [r["ref_time"] for r in load_trains(roi_pkl)]
    rounded = _round_to_grid(ref, slot_minutes)
    grid = pl.datetime_range(rounded.min(), rounded.max(), interval=f"{slot_minutes}m",
                             time_zone="UTC", eager=True).cast(pl.Datetime("us")) \
        .dt.replace_time_zone("UTC")
    slot_starts, active = build_active_slot_mask(roi_pkl, slot_minutes)
    df = (pl.DataFrame({"time": grid})
          .join(pl.DataFrame({"time": slot_starts, "y": active.astype(np.float32)}),
                on="time", how="left")
          .with_columns(pl.col("y").fill_null(0.0)).sort("time"))
    months = grid.dt.month().to_numpy()
    hours = local_time_hour(grid).to_numpy()
    df = df.with_columns([
        pl.Series("sin_1m", np.sin(2*np.pi*months/12)),
        pl.Series("cos_1m", np.cos(2*np.pi*months/12)),
        pl.Series("sin_2m", np.sin(2*np.pi*2*months/12)),
        pl.Series("cos_2m", np.cos(2*np.pi*2*months/12)),
        pl.Series("sin_1h", np.sin(2*np.pi*hours/24)),
        pl.Series("cos_1h", np.cos(2*np.pi*hours/24)),
        pl.Series("sin_2h", np.sin(2*np.pi*2*hours/24)),
        pl.Series("cos_2h", np.cos(2*np.pi*2*hours/24)),
    ])
    feats = (pl.read_parquet(features_path, columns=["time"] + drivers + features_static)
             .with_columns(pl.col("time").cast(pl.Datetime("us", "UTC"))).sort("time"))
    feats = causal_view(feats, ("f107",))   # Hp30 is made causal below
    # Window [s, s+slot) labelled at its END s+slot, so row t gets [t - slot, t).
    slot_drivers = [c for c in drivers if c != "hp30"]
    means = feats.group_by_dynamic("time", every=f"{slot_minutes}m", closed="left",
                                   label="right").agg([pl.col(c).mean() for c in slot_drivers])
    df = (df.join(means, on="time", how="left")
          .join_asof(feats.select(["time"] + features_static), on="time",
                     strategy="nearest"))
    if "hp30" in drivers:
        # GFZ labels Hp30 at its interval START and the table forward-fills it,
        # but a value is only known at the interval END. Relabel +30 min and take
        # the last COMPLETED interval at t.
        hp = (feats.select(pl.col("time") + pl.duration(minutes=30), "hp30")
              .drop_nulls())
        df = df.join_asof(hp, on="time", strategy="backward", tolerance="30m")
    return df, drivers + HARMONICS + features_static


def _make_sequences(X, y, times_year, lookback):
    """(T, F) matrix -> (n, lookback, F) sequences ending at each row, with the
    aligned targets, the target-row year and the target-row index. Rows without
    a full lookback history are dropped."""
    T, F = X.shape
    idx = np.arange(lookback - 1, T)
    seq = np.stack([X[i - lookback + 1:i + 1] for i in idx])
    return seq, y[idx], times_year[idx], idx


def _standardize(train_seq, *other_seqs, mask_threshold=0.05):
    """Per-feature mean/std from TRAIN sequences, applied to all; missing values
    become 0. A binary "observed" channel is appended for features whose TRAIN
    missing rate exceeds `mask_threshold`. Returns the transformed arrays and the
    stats dict {mu, sd, gappy} (needed to reuse a saved model, e.g. for SHAP)."""
    flat = train_seq.reshape(-1, train_seq.shape[-1])
    mu = np.nanmean(flat, axis=0)
    sd = np.nanstd(flat, axis=0)
    sd[sd == 0] = 1.0
    miss_rate = np.isnan(flat).mean(axis=0)
    gappy = np.where(miss_rate > mask_threshold)[0]

    def _apply(s):
        z = np.nan_to_num((s - mu) / sd, nan=0.0)
        if len(gappy) == 0:
            return z
        mask = (~np.isnan(s[:, :, gappy])).astype(np.float32)
        return np.concatenate([z, mask], axis=-1)
    stats = {"mu": mu, "sd": sd, "gappy": gappy}
    return (*(_apply(s) for s in (train_seq, *other_seqs)), stats)


def make_net(n_feat, hidden, arch="gru", lookback=96):
    """One-layer GRU over the input sequence; its final hidden state goes through
    a small head to one logit. `arch` and `lookback` are kept so saved
    checkpoints reload unchanged."""
    import torch.nn as nn

    class RNNNet(nn.Module):
        def __init__(self, f, h):
            super().__init__()
            self.rnn = nn.GRU(f, h, batch_first=True)
            self.head = nn.Sequential(nn.Linear(h, h // 2), nn.ReLU(),
                                      nn.Dropout(0.2), nn.Linear(h // 2, 1))

        def forward(self, x):
            hn = self.rnn(x)[1]
            return self.head(hn[-1]).squeeze(-1)

    if arch != "gru":
        raise ValueError(f"unknown arch: {arch}")
    return RNNNet(n_feat, hidden)


def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _train_gru(seq_tr, y_tr, n_feat, epochs, hidden, lr, pos_weight, seed=0,
               val=None, patience=4):
    """Train with class-weighted BCE. After each epoch score PR-AUC on `val`,
    keep the best state, and stop after `patience` epochs without improvement."""
    import copy

    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    dev = _device()

    model = make_net(n_feat, hidden, lookback=seq_tr.shape[1]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=dev))

    Xt = torch.tensor(seq_tr, dtype=torch.float32, device=dev)
    yt = torch.tensor(y_tr, dtype=torch.float32, device=dev)
    Xv = torch.tensor(val[0], dtype=torch.float32, device=dev)
    n = len(Xt)
    bs = 2048

    best_state, since_improve, best_val = None, 0, -float("inf")
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            loss = bce(model(Xt[b]), yt[b])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            p = torch.sigmoid(model(Xv)).cpu().numpy()
        v = float(average_precision_score(val[1], p))
        if v > best_val + 1e-5:
            best_val, best_state, since_improve = v, copy.deepcopy(model.state_dict()), 0
        else:
            since_improve += 1
            if since_improve >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


class BetaCalibration:
    """Beta calibration (Kull et al., 2017): logistic regression on
    [ln p, -ln(1-p)]. Three parameters, smooth, and monotone because both slopes
    are kept >= 0 (a negative one is dropped and the map refit), so it keeps the
    ranking."""

    def fit(self, p, y):
        from sklearn.linear_model import LogisticRegression
        x, self.cols = self._x(p), [0, 1]
        self.lr = LogisticRegression(C=1e6).fit(x, y)
        w = self.lr.coef_[0]
        if (w < 0).any():   # a negative slope would bend the map down: keep the other term
            self.cols = [int(np.argmax(w))]
            self.lr = LogisticRegression(C=1e6).fit(x[:, self.cols], y)
        return self

    def predict(self, p):
        return self.lr.predict_proba(self._x(p)[:, self.cols])[:, 1]

    @staticmethod
    def _x(p):
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        return np.column_stack([np.log(p), -np.log1p(-p)])


def _predict(model, seq):
    import torch
    dev = _device()
    model.eval()
    with torch.no_grad():
        x = torch.tensor(seq, dtype=torch.float32, device=dev)
        return torch.sigmoid(model(x)).cpu().numpy()


def run_recurrent_cv(cfg, features_path, roi_pkl, slot_minutes, horizon_hours,
                     lookback=96, hidden=48, epochs=12, lr=1e-3, save_dir=None,
                     tag="gru", lead_hours=0.0, nowcast_min=None, add=()):
    """Rolling-origin CV of the GRU warning P(>=1 active slot in [t+lead, t+lead+H]).
    Returns (per-fold metrics, out-of-fold predictions: time, test_year, y,
    p [calibrated], p_raw).

    save_dir: each fold's model is saved there as `<tag>_test<year>.pt` (weights,
    normalization stats, calibrator, feature names) for reuse, e.g. by SHAP.
    nowcast_min: adds the simulated real-time detector state (activity of the
    slot ending nowcast_min before t) as an input channel.
    add: extra driver columns (driver-selection runs, Table S4)."""
    from drivers_features.density import (density_target_on_grid,
                                          fwd_block_target_on_grid, nowcast_state)
    frame, feat_cols = build_raw_frame_at(features_path, roi_pkl, slot_minutes,
                                          CLIMATOLOGY_STATIC, drivers=DRIVERS + list(add))
    if nowcast_min is not None:
        st = nowcast_state(roi_pkl, frame["time"], slot_minutes, nowcast_min, windows_h=(0,))
        frame = frame.with_columns(pl.Series("lstid_state", st["lstid_last"].astype(np.float32)))
        feat_cols = feat_cols + ["lstid_state"]
    X = frame.select(feat_cols).to_numpy()
    year = frame["time"].dt.year().to_numpy()

    if lead_hours:
        y = fwd_block_target_on_grid(roi_pkl, frame["time"], lead_hours,
                                     lead_hours + horizon_hours,
                                     slot_minutes=slot_minutes).astype(np.float32)
    else:
        # active fraction of [t, t+H], binarized; NaN where the window leaves the catalogue
        y = density_target_on_grid(roi_pkl, frame["time"], horizon_hours,
                                   slot_minutes=slot_minutes).astype(np.float32)
        y = np.where(np.isnan(y), np.nan, (y > 0).astype(np.float32))

    seq, y_seq, yr_seq, idx_seq = _make_sequences(X, y, year, lookback)
    good = ~np.isnan(y_seq)
    seq, y_seq, yr_seq, idx_seq = seq[good], y_seq[good], yr_seq[good], idx_seq[good]
    times = frame["time"]

    rows, preds = [], []
    for fold in cfg.cv_folds:
        tr = yr_seq <= fold.train_end
        te = np.isin(yr_seq, fold.test)
        if te.sum() == 0 or tr.sum() == 0:
            continue
        seq_tr, seq_te, stats = _standardize(seq[tr], seq[te])
        y_tr, y_te = y_seq[tr], y_seq[te]
        n_feat = seq_tr.shape[-1]

        cut = int(len(y_tr) * 0.85)            # time-ordered inner tail
        pos_weight = float((y_tr[:cut] == 0).sum() / max(1, (y_tr[:cut] == 1).sum()))
        model = _train_gru(seq_tr[:cut], y_tr[:cut], n_feat, epochs, hidden, lr,
                           pos_weight, val=(seq_tr[cut:], y_tr[cut:]))
        p_raw = _predict(model, seq_te)
        cal = BetaCalibration().fit(_predict(model, seq_tr[cut:]), y_tr[cut:])
        p_te = cal.predict(p_raw)

        fold_tag = f"<= {fold.train_end} -> {'/'.join(map(str, fold.test))}"
        rows.append({"fold": fold_tag, "model": "gru",
                     "roc_auc": float(roc_auc_score(y_te, p_te)),
                     "pr_auc": float(average_precision_score(y_te, p_te)),
                     "brier": float(brier_score_loss(y_te, p_te)),
                     "n_pos": int(y_te.sum()), "base_rate": float(y_te.mean())})

        test_year = int(fold.test[0])
        preds.append(pl.DataFrame({
            "time": times.gather(idx_seq[te]), "test_year": test_year,
            "y": y_te.astype(np.float32), "p": np.asarray(p_te, np.float32),
            "p_raw": np.asarray(p_raw, np.float32)}))
        if save_dir is not None:
            import torch
            torch.save({"state_dict": model.state_dict(), "n_feat": n_feat,
                        "hidden": hidden, "arch": "gru", "lookback": lookback,
                        "slot_minutes": slot_minutes, "target": "fwd_occurrence",
                        "horizon_hours": horizon_hours,
                        "feat_cols": feat_cols, "stats": stats, "calibrator": cal,
                        "train_end": fold.train_end, "test_year": test_year},
                       Path(save_dir) / f"{tag}_test{test_year}.pt")
    return pl.DataFrame(rows), pl.concat(preds)


def load_fold(path):
    """Reload a fold model saved by run_recurrent_cv(save_dir=...).
    Returns (net in eval mode, checkpoint dict)."""
    import torch
    ck = torch.load(path, weights_only=False)
    net = make_net(ck["n_feat"], ck["hidden"], ck["arch"], lookback=ck["lookback"])
    net.load_state_dict(ck["state_dict"])
    return net.eval(), ck


def fold_sequences(ck, frame, times):
    """Standardized (n, lookback, n_feat) input sequences ending at `times`,
    built from `frame` (build_raw_frame_at output) exactly as in training."""
    X = frame.select(ck["feat_cols"]).to_numpy()
    rows = np.searchsorted(frame["time"].to_numpy(), pl.Series(times).to_numpy())
    L = ck["lookback"]
    if (rows < L - 1).any():
        raise ValueError("a requested time has no full lookback history")
    seq = np.stack([X[i - L + 1:i + 1] for i in rows])
    st = ck["stats"]
    z = np.nan_to_num((seq - st["mu"]) / st["sd"], nan=0.0)
    if len(st["gappy"]):
        mask = (~np.isnan(seq[:, :, st["gappy"]])).astype(np.float32)
        z = np.concatenate([z, mask], axis=-1)
    return z.astype(np.float32)
