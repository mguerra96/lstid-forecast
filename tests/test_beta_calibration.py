"""Beta calibration undoes the pos_weight logit shift and stays monotone."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from drivers_models.recurrent import BetaCalibration  # noqa: E402


def test_beta_undoes_pos_weight_shift():
    rng = np.random.default_rng(0)
    logit = rng.normal(-2.5, 1.5, 50_000)                 # rare events
    p_true = 1 / (1 + np.exp(-logit))
    y = (rng.random(len(p_true)) < p_true).astype(int)
    p_net = 1 / (1 + np.exp(-(logit + np.log(9))))        # pos_weight = 9 inflation
    cal = BetaCalibration().fit(p_net, y)
    grid = np.linspace(0.01, 0.99, 50)
    out = cal.predict(grid)
    assert np.all(np.diff(out) > 0)                       # ranking kept
    expect = 1 / (1 + np.exp(-(np.log(grid / (1 - grid)) - np.log(9))))
    assert np.max(np.abs(out - expect)) < 0.03
