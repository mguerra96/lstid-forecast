"""IMAGE baseline-jump correction (ported from a prior project's MATLAB logic).

IMAGE IL/IU/IE have step discontinuities — typically a station dropout or
reconfiguration — that shift the baseline by a large constant while real
minute-to-minute variation still rides on top. We split each channel on these
jumps, re-zero each inter-jump segment to its own extremum, then subtract a
rolling extremum to detrend against a slowly varying baseline.

IE (and IU) are one-sided >=0 envelopes, so the "quiet floor" is approached
from above via a rolling MINIMUM. IL is a one-sided <=0 envelope, so its
quiet floor is approached from below; we correct it by flipping sign
(operate on |IL|, then negate back) so the same min-based logic applies.

All thresholds come from config (clean.baseline_correction.jump_correction);
nothing hard-coded.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def _correct_jumps(s: pd.Series, jump_threshold: float,
                   detrend_window_minutes: int) -> tuple[pd.Series, int]:
    """Re-baseline a series around step discontinuities.

    1. Find samples where |diff| > jump_threshold — a step discontinuity,
       typically a station dropout/reconfiguration rather than real signal.
    2. Between consecutive jumps, subtract that segment's own minimum, so
       every segment starts near 0 (removes arbitrary per-segment DC offsets).
    3. Subtract a rolling minimum (window = detrend_window_minutes) from the
       whole series, so the value tracks variability above its local quiet
       floor rather than drifting with a slowly-varying baseline.

    Returns (corrected, n_jumps).
    """
    out = s.copy()
    diffs = out.diff().abs()
    jump_idx = np.flatnonzero((diffs > jump_threshold).to_numpy())

    bounds = np.concatenate([[0], jump_idx, [len(out)]])
    values = out.to_numpy(copy=True)
    for start, end in zip(bounds[:-1], bounds[1:]):
        seg = values[start:end]
        if len(seg) and np.isfinite(seg).any():
            values[start:end] = seg - np.nanmin(seg)
    out = pd.Series(values, index=out.index)

    win = f"{detrend_window_minutes}min"
    roll_min = out.rolling(win, min_periods=1).min()
    out = out - roll_min

    return out, int(len(jump_idx))


def correct_baseline(df: pd.DataFrame, spec: dict) -> tuple[pd.DataFrame, dict]:
    """Apply jump correction to one or more channels, per config `spec`.

    spec keys:
      jump_correction: {columns, jump_threshold, detrend_window_minutes}
                      `columns`: {name: "positive"|"negative"} — sign of the
                      channel's envelope (image_iu: "positive", image_il:
                      "negative"). Negative-sign columns are corrected on
                      their absolute value, then negated back. Each column:
                      re-zero every inter-jump segment to its own extremum,
                      then subtract a rolling extremum to detrend.
      recompute:      optional {target, as: "iu_minus_il", iu, il, clip_min}
                      recomputes `target` from the (now jump-corrected) iu/il
                      columns, run after jump_correction.

    Returns (corrected_df, stats) where stats[col] = minutes changed.
    """
    df = df.copy()
    stats: dict[str, int] = {}

    jc = spec.get("jump_correction")
    if jc:
        jump_threshold = float(jc.get("jump_threshold", 500.0))
        detrend_window = int(jc.get("detrend_window_minutes", 2880))
        for col, sign in jc.get("columns", {}).items():
            if col not in df.columns:
                log.warning("[baseline] jump_correction column %s not in frame; skipping", col)
                continue
            series = df[col] if sign == "positive" else -df[col]
            corrected, n_jumps = _correct_jumps(series, jump_threshold, detrend_window)
            if sign == "negative":
                corrected = -corrected
            n_changed = int(((df[col] - corrected).abs() > 1.0).sum())
            df[col] = corrected
            stats[col] = stats.get(col, 0) + n_changed
            log.info("[baseline] %s: jump-corrected (%d jumps > %.0f, %d-min detrend, sign=%s); %d min changed",
                     col, n_jumps, jump_threshold, detrend_window, sign, n_changed)

    rc = spec.get("recompute")
    if rc and rc.get("as") == "iu_minus_il":
        iu, il, target = rc["iu"], rc["il"], rc["target"]
        if iu in df.columns and il in df.columns:
            new = df[iu] - df[il]
            clip_min = rc.get("clip_min")
            if clip_min is not None:
                new = new.clip(lower=float(clip_min))
            n_changed = int(((df.get(target) - new).abs() > 1.0).sum()) if target in df.columns else len(new)
            df[target] = new
            stats[target] = n_changed
            log.info("[baseline] recomputed %s = %s - %s (clip>=%s); %d min changed",
                     target, iu, il, rc.get("clip_min"), n_changed)

    return df, stats
