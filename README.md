# lstid-forecast

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25008959.svg)](https://doi.org/10.5281/zenodo.25008959)

Code for the paper *From the Solar Wind to the European Ionosphere: Explainable
Probabilistic Forecasting of Large-Scale Traveling Ionospheric Disturbances*
(Guerra, Cesaroni, Ventriglia & Spogli, in preparation for *Space Weather*).

A GRU issues a calibrated probability that LSTID activity occurs over Europe
within the next 3 or 6 hours, from three geomagnetic drivers (the Kan–Lee
merging electric field E_KL, the IMAGE IE electrojet index and Hp30) and
climatology terms. The repository downloads the drivers, builds the 15-min
dataset, runs the lag study, trains and evaluates the GRU and the baselines with
rolling-origin cross-validation (test years 2021–2025), and explains the GRU
with SHAP. Every number, table and figure of the paper comes from
`scripts/reproduce_paper.sh`.

## Data

| Input | Source | Access |
|---|---|---|
| LSTID trains (target) | Vespagram catalogue, Guerra et al. (2026), [doi:10.5281/zenodo.23496050](https://doi.org/10.5281/zenodo.23496050) | `trains.csv`, high+medium confidence kept |
| OMNI 1-min solar wind, SYM-H | NASA SPDF / CDAWeb HAPI, [doi:10.48322/45bb-8792](https://doi.org/10.48322/45bb-8792) | open |
| Hp30 | GFZ Potsdam, [doi:10.5880/Hpo.0002](https://doi.org/10.5880/Hpo.0002) | open |
| F10.7 (adjusted) | GFZ Kp files, [doi:10.5880/Kp.0001](https://doi.org/10.5880/Kp.0001) | open |
| IMAGE IE index | Finnish Meteorological Institute | open |
| SME (lag study and Table S4 only) | SuperMAG | free registration (userid) |

The model outputs behind every table and figure (out-of-fold predictions, SHAP
values, trained GRU weights, event keograms) are archived separately:
Zenodo, [doi:10.5281/zenodo.25009348](https://doi.org/10.5281/zenodo.25009348).
Unpacked into a clone, it lets `gru_analysis.py` and `gru_shap.py` run without retraining.

## Install

Python 3.11:

```bash
python -m pip install -r requirements.txt
```

## Reproduce the paper

```bash
export SUPERMAG_USERID=<your SuperMAG userid>   # or set it in config/drivers_download.yaml
sh scripts/reproduce_paper.sh
```

The script runs the tests, fetches the catalogue, downloads and cleans the
drivers (about 3 GB), and then runs each stage in order. Each GRU run takes
about an hour on a CPU; the whole script takes roughly a day. To check the
figures without retraining, unpack the outputs record into `data/` and run only
steps 6–7 (`gru_analysis.py`, `gru_shap.py`).

| Paper item | Script | Output |
|---|---|---|
| Figure 1, Table S3 (driver lags) | `scripts/driver_lag.py` | `figures/lag/`, `data/processed/driver_lag_*.csv` |
| Table 1, Figures 2–3 (skill, reliability) | `scripts/gru_analysis.py` | `data/models/gru_analysis/skill_ci.csv`, `figures/forecasting/gru/` |
| Section 4.2 (lead-time test) | `scripts/recurrent.py --lead`, `gru_analysis.py` | `lead_curve.csv` |
| Table 2 (detector state) | `scripts/recurrent.py --nowcast`, `drivers_models.py --nowcast`, `gru_analysis.py` | `skill_ci.csv` |
| Table S1 (state split) | `scripts/gru_analysis.py` | `skill_by_state_models.csv` |
| Table S4 (driver selection) | `scripts/recurrent.py --add ...` | `data/models/add_*/recurrent_fwd_cv_folds.csv` |
| Figures 4–5 (SHAP) | `scripts/gru_shap.py` | `data/models/gru_shap/`, `figures/forecasting/gru/` |
| Figures 6–7 (event studies) | `scripts/gru_shap.py --events` | same |

## Layout

```
config/                  YAML settings for each stage
src/drivers_download/    stage 1: download each driver at its native cadence
src/drivers_preprocessing/ stage 2: clean, resample, merge into one 1-min table
src/drivers_features/    stage 3a: catalogue loader, 15-min dataset, lag study
src/drivers_models/      stage 3b: logistic baselines, GRU, calibration, CV
src/figstyle.py          shared figure style
scripts/                 one command-line entry point per step
tests/                   pytest suite
```

## Citation

If you use this code, please cite the paper and this software (see
`CITATION.cff`): Zenodo, [doi:10.5281/zenodo.25008959](https://doi.org/10.5281/zenodo.25008959)
(all versions; the paper used v1.0.0, [doi:10.5281/zenodo.25008960](https://doi.org/10.5281/zenodo.25008960)).

## License

MIT, see `LICENSE`.
