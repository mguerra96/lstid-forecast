"""rise_times: the half-peak crossing is the one leading into the main peak,
not an earlier pre-storm bump."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gru_shap import rise_times  # noqa: E402


def test_rise_ignores_earlier_bump():
    t = list(range(10))
    c = np.array([0, 0.8, 0, 0, 0.2, 0.6, 1.0, 2.0, 1.0, 0])   # bump at 1, peak at 7
    r = {x["group"]: x for x in rise_times(t, {"a": c, "neg": -np.ones(10)})}
    assert r["a"]["t_peak"] == 7 and r["a"]["t_half_rise"] == 6
    assert r["neg"]["t_peak"] is None
