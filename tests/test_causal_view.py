import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from drivers_features.build import causal_view  # noqa: E402


def test_causal_view_uses_previous_day_f107_and_completed_hp30():
    t = pl.datetime_range(pl.datetime(2025, 11, 11, time_zone="UTC"), pl.datetime(2025, 11, 12, 1, time_zone="UTC"),
                          "1m", eager=True)
    day2 = (t.dt.day() == 12).to_list()
    f = pl.DataFrame({"time": t, "f107": [160.0 if d else 164.7 for d in day2],
                      "hp30": [float(i // 30) for i in range(len(t))]})
    out = causal_view(f)
    at = out.filter(pl.col("time") == pl.datetime(2025, 11, 12, 0, 29, time_zone="UTC")).row(0, named=True)
    assert at["f107"] == 164.7                     # day 2 reads day 1's flux
    assert at["hp30"] == float((24 * 60 - 1) // 30)  # interval 23:30-00:00, the last completed
