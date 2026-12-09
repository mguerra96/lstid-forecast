"""Band-passed keograms for the event-study windows (day-1 .. day+2), stitched
from the daily grids with the catalogue's own filter (vespagram.load_and_prepare
of https://github.com/mguerra96/lstid-vespagram), cached for
scripts/gru_shap.py --events.

Run with the lstid-vespagram environment and its daily keograms, with that
repository next to this one or its path in ROI_DIR:

    ROI_DIR=../lstid-vespagram python scripts/event_keograms.py 2025-11-12 2025-10-07

Output: data/models/gru_shap/keogram_<day>.npz  (X: lat x time dTEC in TECu,
lats: deg N, row 0 = max latitude, t: UTC as datetime64[s]).
"""
import sys
import datetime as dt
from pathlib import Path

import os

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROI = Path(os.environ.get("ROI_DIR", REPO.parent / "lstid-vespagram"))  # its paths.py finds KEO_DIR
sys.path.insert(0, str(ROI))
os.chdir(ROI)
import vespagram as v                    # noqa: E402

OUT = REPO / "data/models/gru_shap"


def stitch(day):
    blocks, times = [], []
    for k in (-1, 0, 1):
        d = day + dt.timedelta(days=k)
        X, lats, t = v.load_and_prepare(v.VespaConfig(input_date=d))
        m = (t >= 0) & (t < 86400)       # padding columns belong to the neighbours
        blocks.append(X[:, m])
        times.append(np.datetime64(d, "s") + np.round(t[m]).astype("timedelta64[s]"))
    return np.concatenate(blocks, axis=1), lats, np.concatenate(times)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for s in sys.argv[1:]:
        X, lats, t = stitch(dt.date.fromisoformat(s))
        assert X.shape == (len(lats), len(t)) and np.all(np.diff(t) > np.timedelta64(0))
        np.savez_compressed(OUT / f"keogram_{s}.npz", X=X.astype(np.float32), lats=lats, t=t)
        print("wrote", OUT / f"keogram_{s}.npz", X.shape)
