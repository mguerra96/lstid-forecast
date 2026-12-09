"""GRU frame: drivers are causal slot means over [t-slot, t); Hp30 (labelled at
interval start, forward-filled) becomes the last COMPLETED interval; local-time
harmonics are fractional LT at 10 E."""

import pickle
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from drivers_models.recurrent import build_raw_frame_at  # noqa: E402


def test_causal_slot_means_and_lt():
    t0 = datetime(2020, 1, 1, tzinfo=timezone.utc)
    minutes = np.arange(6 * 60)                       # 6 h of 1-min data
    times = [t0 + timedelta(minutes=int(m)) for m in minutes]
    hp30 = (minutes // 30).astype(float)              # interval k holds value k
    feats = pl.DataFrame({"time": times, "sme": minutes.astype(float), "hp30": hp30,
                          "f107": np.full(len(minutes), 100.0),
                          "sza": np.zeros(len(minutes))})
    # the grid spans first..last train midpoint, so use two trains
    trains = [{"start_time": datetime(2020, 1, 1, h), "end_time": datetime(2020, 1, 1, h, 30),
               "ref_time": datetime(2020, 1, 1, h, 15)} for h in (0, 5)]
    with tempfile.TemporaryDirectory() as d:
        fp, rp = Path(d) / "f.parquet", Path(d) / "r.pkl"
        feats.write_parquet(fp)
        pickle.dump(trains, open(rp, "wb"))
        df, _ = build_raw_frame_at(fp, rp, 30, ["f107", "sza"], drivers=["sme", "hp30"])
        df15, _ = build_raw_frame_at(fp, rp, 15, ["f107", "sza"], drivers=["sme", "hp30"])
    row = df.filter(pl.col("time") == t0 + timedelta(hours=2)).row(0, named=True)
    assert row["sme"] == np.mean(np.arange(90, 120))  # minutes 01:30..01:59
    assert row["hp30"] == 3.0                         # interval [01:30, 02:00)
    lt = 2 + 10 / 15                                  # 02:00 UT at 10 E
    assert np.isclose(row["sin_1h"], np.sin(2 * np.pi * lt / 24))
    # 15-min grid: Hp30 must not read the still-open interval [02:00, 02:30)
    r15 = {r["time"]: r for r in df15.iter_rows(named=True)}
    assert r15[t0 + timedelta(hours=2, minutes=15)]["hp30"] == 3.0
    assert r15[t0 + timedelta(hours=2, minutes=30)]["hp30"] == 4.0
    assert r15[t0 + timedelta(hours=2, minutes=15)]["sme"] == np.mean(np.arange(120, 135))


if __name__ == "__main__":
    test_causal_slot_means_and_lt(); print("ok")
