"""The released catalogue CSV loads as train records with the paper's subset."""
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from drivers_features.density import build_active_slot_mask, load_trains  # noqa: E402

CSV = """date,train_id,t_start,t_end,speed_m_s,speed_lo_m_s,speed_hi_m_s,period_min,wavelength_km,amplitude,confidence_score,confidence
2015-01-01,1,2015-01-01T23:34:45,2015-01-02T00:24:45,756,713,834,48,2180,0.0164,0.106,low
2015-01-02,1,2015-01-02T15:22:45,2015-01-02T16:12:01,379,319,436,64,1460,0.042,0.211,medium
2015-01-02,2,2015-01-02T18:00:00,2015-01-02T18:20:00,600,550,650,40,1440,0.05,0.5,high
"""


def test_load_trains_csv(tmp_path):
    p = tmp_path / "trains.csv"
    p.write_text(CSV)
    r = load_trains(p)
    assert len(r) == 2                                   # the low-confidence train is dropped
    assert r[0]["ref_time"] == dt.datetime(2015, 1, 2, 15, 47, 23)  # midpoint
    slots, active = build_active_slot_mask(p, 15)
    assert slots[0].hour == 15 and slots[0].minute == 15
    assert active.sum() == 4 + 2                         # 15:15-16:00 and 18:00, 18:15
