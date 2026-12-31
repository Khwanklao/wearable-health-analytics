# Wearable Health & Running Analytics

[![CI](https://github.com/Khwanklao/wearable-health-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/Khwanklao/wearable-health-analytics/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-F7931E?logo=scikitlearn&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-40%20passing-0A9EDC?logo=pytest&logoColor=white)

> **Live App:** [wearablehealthanalytics-kh.streamlit.app](https://wearablehealthanalytics-kh.streamlit.app/) · **Experiment Log:** [`docs/experiments.md`](docs/experiments.md)

I built this project to analyze **290 real running sessions** (April 2025 – December 2026) exported from my **HUAWEI Band 10**. The default Huawei Health app shows basic per-run summaries, but I wanted a way to track cumulative training load (TRIMP, Fitness/CTL, and Fatigue/ATL), watch my aerobic efficiency change across training blocks, and estimate my expected average heart rate before a run using my own history instead of generic formulas.

---

## Dashboard & Model Previews

### Training Load & Pace vs. Heart Rate
7-day KPI cards (distance, pace, average HR, and readiness score), Banister's daily TRIMP with Fitness (CTL) vs. Fatigue (ATL) curves, and a Pace vs. Avg HR scatter plot filtered by workout type.

![Home Dashboard](docs/images/home_dashboard.png)

### Aerobic Efficiency Trend & Recent Workouts
Efficiency Factor (running speed in meters/min divided by average HR) plotted with a 10-run rolling average, a Recent 90 Days vs. Earlier Runs comparison, and a recent workouts log.

![Aerobic Efficiency Trend](docs/images/aerobic_efficiency.png)

### ML Heart Rate Predictor & What-If Simulator
Ridge Regression trained with 5-Fold `TimeSeriesSplit` and 90-day time-decay weighting (`±7.71 bpm` CV MAE, `0.57` CV R² across 266 filtered training runs). Adjust target pace, distance, cadence range, and pre-run fatigue to see the predicted average HR, `±CV MAE` uncertainty range, and expected HR zone.

![ML Predictor and What-If Simulator](docs/images/ml_predictor.png)

### Model Diagnostics & Out-of-Fold Residuals
Actual vs. predicted HR, standardized +1 SD feature impacts, and out-of-fold (OOF) residuals plotted against predicted HR or date with `0` and `±CV MAE` reference bands.

![Model Diagnostics and OOF Residuals](docs/images/ml_diagnostics.png)

### Top 5 Largest Out-of-Fold Errors
The five runs with the largest OOF errors, making it easy to inspect where linear session-average predictions miss (very short/slow jogs, unusual long runs, or optical HR anomalies).

![Top 5 Largest OOF Errors](docs/images/ml_top_errors.png)

---

## Two-Layer Data Pipeline

```mermaid
flowchart TD
    A["Raw Huawei Health JSON<br/>(data/raw/, GPS stripped)"] --> B["Parser & Analytics Retention<br/>(src/parse_huawei.py)<br/>Standard: ≥ 0.5 km & ≥ 2 min<br/>OR Fast 400m Interval: ≥ 0.35 km, ≥ 1 min, pace ≤ 4.75<br/>+ avg HR ≥ 80, pace 2.5-12.0"]
    B --> C["workouts_summary.parquet<br/>(290 runs: 199 Easy, 46 Interval, 23 Tempo, 22 Long)"]
    C --> D["Streamlit Dashboard & Daily Training Load<br/>(src/metrics.py, app/Home.py)<br/>TRIMP, Fitness CTL, Fatigue ATL, TSB, Readiness, Aerobic EF"]
    C --> E["ML Quality Filter<br/>(src/model.py)<br/>distance ≥ 0.5 km & duration ≥ 2.0 min<br/>(266 clean runs)"]
    E --> F["5-Fold TimeSeriesSplit + 90d Time-Decay Ridge<br/>(StandardScaler + Ridge alpha=1.0)<br/>CV MAE: ±7.71 bpm | CV R²: 0.57"]
```

---

## Real-World Engineering Decisions & Lessons Learned

Building this against my own messy wearable exports surfaced several issues that wouldn't show up on a clean toy dataset:

### 1. Fixing Misclassified Intervals ([Issue #6](https://github.com/Khwanklao/wearable-health-analytics/issues/6))
Originally I used speed variability (`speed_cv >= 0.28`) to detect intervals. On real data, that misclassified 26 slow walks, cooldowns, and easy jogs (paces from `7:30` to `11:58 /km`, average HR `103–115 bpm`) as `"Interval"` because dividing speed standard deviation by a slow mean produces an inflated CV. I removed `speed_cv` from the classification rule (keeping it in the function signature for backward compatibility) and switched to a distance + pace rule that matches how I actually record sessions on Huawei Band 10.

### 2. Why `<= 1.5 km` and `<= 4.75 min/km` (4:45/km) for Intervals
- **Distance `<= 1.5 km`:** On track days I record individual repeats (400m, 800m, and 1km) as separate sessions. Capping intervals at `1.5 km` cleanly separates those repeats from sustained Tempo runs (`> 1.5 km`, usually 3–5 km).
- **Pace `<= 4.75 min/km`:** Whenever I come back from a running break, I rebuild my aerobic base first—running 5K by heart rate until my pace drops back near `5:00 /km`—before adding intervals back in. Early in a training cycle, my interval pace isn't down in the low `4:00 /km` range yet; it sits around `4:30–4:45 /km`. Setting the threshold at `4.75 min/km` captures both early-cycle intervals and faster mid-cycle reps consistently.

### 3. Separating Analytics Retention (290 runs) from ML Filtering (266 runs)
- **Analytics layer (`src/parse_huawei.py`):** My shortest logged track repeats are 400m, so the parser retains fast short bouts down to `0.35 km` (leaving margin for GPS drift) and `>= 1.0 min` when pace is `<= 4.75 min/km`, while still dropping slow 400m walks/cooldowns and sensor glitches. That recovered **24 historical 400m repeats** and makes sure their workload counts toward my daily TRIMP, CTL, and ATL.
- **ML layer (`src/model.py`):** Sub-500m / sub-2-min reps are noisy for heart rate modeling because tethered phone GPS takes time to settle and wrist optical HR lags behind sudden speed surges (my HR is still climbing when a 400m rep finishes). `train_hr_model()` filters those 24 short bouts out before `TimeSeriesSplit`, so the dashboard keeps the full 290-run history while the ML model trains on 266 cleaner sessions.

### 4. Deterministic Time-Series Ordering
I have 49 same-day multi-run entries (warmup, repeats, cooldown on the same date). Pandas' default `sort_values("date")` uses an unstable quicksort, which silently permuted same-day rows near `TimeSeriesSplit` boundaries when the dataset size changed. Switching to `sort_values("date", kind="mergesort")` keeps same-day ordering deterministic across runs and CV folds.

### 5. Why Ridge + 90-Day Time-Decay Weighting Won
Before settling on `StandardScaler + Ridge(alpha=1.0)` with mean-normalized 90-day exponential sample weights, I ran an ablation study (CTL decay spans, explicit detraining features, and time-decay half-lives) plus a 14-model benchmark across 9 model families (Ridge, Polynomial Ridge, Huber, Spline, SVR, Random Forest, HistGradientBoosting, and XGBoost). Unweighted Ridge started at `8.04 bpm` MAE; adding inside-fold 90-day weighting improved CV MAE by `0.30 bpm` (`7.74` before 400m TRIMP recovery, `7.71 bpm` after) and beat every tree and non-linear candidate on MAE while staying smooth and monotonic for the What-If Simulator. Full tables and error notes are in [`docs/experiments.md`](docs/experiments.md).

### 6. Hardware & Data Limitations
- **Tethered GPS:** The HUAWEI Band 10 has no built-in GPS and relies on a phone connection, which introduces slight distance variance on short track repeats.
- **Missing stopwatch-only reps:** Track intervals I time using the watch's standalone stopwatch (without starting a workout in Huawei Health) are never written to the raw JSON exports.
- **Privacy by design:** `src/parse_huawei.py` reads heart rate (`tp=h-r`) and speed (`tp=rs`) streams from `detailData` while skipping GPS coordinates (`tp=lbs`), and `data/raw/` is excluded via `.gitignore`.

---

## Features Summary

- **Workout Classification:** Rule-based labeling into `Long Run` (`>= 7.0 km`), `Interval` (`<= 1.5 km` & pace `<= 4.75`), `Tempo` (`> 1.5 km`, pace `<= 4.75` or avg HR `>= 172`), and `Easy Run`.
- **Training Load & Readiness:** Banister's TRIMP, Chronic Training Load (CTL, 42-day EWM), Acute Training Load (ATL, 7-day EWM), Form/TSB (`CTL - ATL`), and Readiness Score (`20–100`) on a continuous daily calendar.
- **Aerobic Efficiency:** Per-run Efficiency Factor (`speed / avg_hr`), 10-run rolling trendline, and Recent 90d vs. Earlier Runs comparison.
- **What-If HR Simulator:** Predicts expected average HR, `±CV MAE` range, cadence-range sensitivity, and Heart Rate Zone (flagging when the uncertainty band crosses into an adjacent zone).
- **Out-of-Fold Error Diagnostics:** Interactive OOF residual plots (`Residual vs Predicted HR` and `Residual over Time`) and Top 5 Largest OOF Errors table.

---

## Quickstart

```bash
git clone https://github.com/Khwanklao/wearable-health-analytics.git
cd wearable-health-analytics

# Create virtual environment and install dependencies
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### Run the Dashboard
The repository includes the anonymized processed dataset (`data/processed/workouts_summary.parquet`), so you can launch the app directly:

```bash
streamlit run app/Home.py
```

### Re-parse Raw Huawei Exports (Optional)
If you export your own Huawei Health data (`motion path detail data*.json`) into `data/raw/`:

```bash
python src/parse_huawei.py
```

### Run Unit Tests
All 40 `pytest` tests use self-contained synthetic data and `tmp_path` (no dependency on local exports):

```bash
pytest -v
```

---

## Project Structure

```text
wearable-health-analytics/
├── .github/
│   └── workflows/
│       └── ci.yml                          # GitHub Actions CI (py_compile + pytest)
├── app/
│   ├── Home.py                             # Training load, Pace vs. HR, Aerobic Efficiency
│   └── pages/
│       └── 1_ML_Performance_Predictor.py   # What-If simulator & OOF error diagnostics
├── data/
│   ├── raw/                                # Local Huawei Health JSON exports (.gitignored)
│   └── processed/
│       └── workouts_summary.parquet        # Anonymized 290-run dataset (GPS stripped)
├── docs/
│   ├── experiments.md                      # Ablation studies, 14-model benchmark, error analysis
│   └── images/                             # Dashboard and diagnostics screenshots
├── src/
│   ├── parse_huawei.py                     # Huawei JSON parser, cardiac drift & classification
│   ├── metrics.py                          # TRIMP, CTL/ATL, TSB, Readiness, Efficiency Factor
│   ├── model.py                            # Leakage-free Ridge pipeline & OOF evaluation
│   └── generate_mock_data.py               # Synthetic workout generator
├── tests/
│   ├── test_metrics.py                     # TRIMP, training load & temporal leakage tests
│   ├── test_model.py                       # Time-decay weights, OOF & ML filtering tests
│   └── test_parse_huawei.py                # Parser filtering, dedup & classification tests
├── pytest.ini
├── requirements.txt                        # Lean runtime deps for Streamlit Cloud
├── requirements-dev.txt                    # Dev/CI testing deps (pytest)
└── README.md
```
