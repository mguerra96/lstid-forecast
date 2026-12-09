"""nowcast_state: delayed detector state, same slot as persistence."""
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from drivers_features import density  # noqa: E402


def test_nowcast_state(monkeypatch):
    t0 = datetime(2020, 1, 1, tzinfo=timezone.utc)
    slots = pl.datetime_range(t0, datetime(2020, 1, 2, tzinfo=timezone.utc), "15m",
                              eager=True, time_unit="us")
    active = np.zeros(len(slots), bool)
    active[8:12] = True                       # 02:00-03:00 active
    monkeypatch.setattr(density, "build_active_slot_mask", lambda p, m: (slots, active))
    times = pl.Series([datetime(2020, 1, 1, h, mi, tzinfo=timezone.utc)
                       for h, mi in [(0, 0), (2, 15), (2, 30), (3, 15), (3, 30), (6, 0)]])
    s = density.nowcast_state(None, times, 15, 15)
    # at t the detector reports the slot [t-30, t-15): 02:15 -> [01:45, 02:00) quiet
    assert s["lstid_last"].tolist() == [0, 0, 1, 1, 0, 0]
    # 3-h fraction ending with that slot: at 03:30 -> [00:15, 03:15) has 4 of 12 slots active
    assert np.isclose(s["lstid_frac3h"][4], 4 / 12)
    assert s["lstid_frac3h"][0] == 0
