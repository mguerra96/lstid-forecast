#!/bin/sh
# Regenerate every number, table and figure of the paper, in order.
# Run from the repository root with the environment of requirements.txt.
# CPU time: about 1 h per GRU run (cross-validated over 5 test years, 2 horizons);
# the whole script takes roughly a day on a laptop CPU.
set -e
export PYTHONIOENCODING=utf-8
PY=${PY:-python}

$PY -m pytest -q tests

# 0. LSTID catalogue (Guerra et al., 2026, doi:10.5281/zenodo.23496050)
mkdir -p data/catalogue
[ -s data/catalogue/trains.csv ] || \
  curl -L -o data/catalogue/trains.csv \
    "https://zenodo.org/records/23496051/files/trains.csv?download=1"

# 1. Drivers: download (OMNI, SuperMAG, IMAGE, GFZ, F10.7, derived, SZA) and
#    clean/merge them into data/processed/features.parquet.
#    SuperMAG needs a registered userid: export SUPERMAG_USERID=<yours>.
$PY scripts/drivers_download.py
$PY scripts/drivers_preprocessing.py
$PY scripts/drivers_features.py               # baseline dataset on the 15-min grid

# 2. Section 3: driver lag study (Figure 1, Table S3)
$PY scripts/driver_lag.py

# 3. Logistic baselines (climatology; climatology + drivers), with and without
#    the simulated real-time detector state
$PY scripts/drivers_models.py --fwd 3 6
$PY scripts/drivers_models.py --fwd 3 6 --nowcast 15 60

# 4. GRU warning: main run, lead-time test, detector state (Sections 4.1-4.3)
$PY scripts/recurrent.py --fwd 3 6
$PY scripts/recurrent.py --fwd 3 --lead 1
$PY scripts/recurrent.py --fwd 3 --lead 3
$PY scripts/recurrent.py --fwd 3 6 --nowcast 15
$PY scripts/recurrent.py --fwd 3 6 --nowcast 60

# 5. Driver selection (Table S4): five drivers, and without SME
$PY scripts/recurrent.py --fwd 3 6 --add sme sym_h
$PY scripts/recurrent.py --fwd 3 6 --add sym_h

# 6. Scores, intervals, reliability, state split (Tables 1, 2, S1; Figures 2, 3)
$PY scripts/gru_analysis.py

# 7. SHAP (Section 5; Figures 4-7). The event figures get a TEC keogram panel
#    when data/models/gru_shap/keogram_<day>.npz exists: take them from the
#    outputs record, or build them with scripts/event_keograms.py (needs the
#    lstid-vespagram code and its daily keograms).
$PY scripts/gru_shap.py
$PY scripts/gru_shap.py --events

echo "ALL DONE"
