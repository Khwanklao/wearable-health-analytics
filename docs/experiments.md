# ML Experiment Log — Heart Rate Prediction Pipeline

- **Dataset:** `data/processed/workouts_summary.parquet` (266 runs, 2025-04-17 to 2026-12-15)
- **Validation Scheme:** 5-Fold `TimeSeriesSplit` (strictly temporal, no shuffling)
- **Baseline Pipeline:** `StandardScaler + Ridge(alpha=1.0)` on 5 leakage-free features (`avg_pace_min_km`, `distance_km`, `cadence_spm`, `pre_run_fitness` [CTL, `ewm(span=42)`], `pre_run_fatigue` [ATL, `ewm(span=7)`])
- **Baseline Performance:** CV MAE = `8.04 bpm` (`8.0360`), CV R² = `0.559` (`0.5589`)
- **Logged:** December 2026

---

## 1. Ablation Study: Fitness Decay & Time-Decay Weighting

This study evaluated **15 configurations** in the main sweep (75 model fits across 5 folds) plus **2 follow-up validation checks** (85 fits total) to test whether tuning fitness decay, adding explicit detraining features, or weighting recent workouts improves temporal out-of-sample accuracy.

### 1.1 Experiment A — CTL Decay Sweep (`ctl_span`)

**Hypothesis:** Faster CTL decay might better reflect perceived rapid detraining during training breaks. CTL is computed via pandas `ewm(span, adjust=False)` where $\alpha = \frac{2}{\text{span} + 1}$.

| `ctl_span` | Behavior | ~7-Day Drop (TRIMP=0) | ~14-Day Drop (TRIMP=0) | CV MAE (bpm) | CV R² |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `14` | Very fast decay | ~63% | ~87% | `8.02` | `0.554` |
| `21` | Fast decay | ~49% | ~74% | `8.03` | `0.557` |
| `28` | Moderately fast | ~39% | ~63% | `8.03` | `0.559` |
| `35` | Slightly faster than default | ~33% | ~55% | `8.03` | `0.559` |
| `42` (Baseline) | Standard default | ~28% | ~49% | `8.04` | `0.559` |
| `60` | Slow decay | ~21% | ~37% | `8.06` | `0.556` |

**Decision:** **Rejected.** Across the full sweep, CV MAE varied within `±0.02 bpm` with no CV R² improvement. Kept `ctl_span = 42`.

### 1.2 Experiment B — Explicit Detraining Features

All candidate features were computed strictly using `shift(1)` on the daily calendar to prevent temporal leakage across 49 same-day multi-run entries:

- `days_since_last_run`: days since previous run (`clip(upper=21)` + `log1p`)
- `pre_run_7d_dist`: cumulative running distance over the prior 7 days
- `days_since_hard_run`: days since last Tempo or Interval session (`clip(upper=30)` + `log1p`)
- `pre_run_7d_avg_hr`: prior 7-day mean `avg_hr`, imputed inside CV via `SimpleImputer(strategy="median")`

| Configuration | CV MAE (bpm) | Δ MAE | CV R² | Δ R² |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (`ctl_span=42`, 5 features) | `8.04` | `0.00` | `0.559` | `0.000` |
| Baseline + `days_since_last_run` | `8.16` | `+0.12` | `0.547` | `-0.012` |
| Baseline + `pre_run_7d_dist` | `8.04` | `-0.00` | `0.560` | `+0.001` |
| Baseline + `days_since_hard_run` | `8.25` | `+0.21` | `0.555` | `-0.004` |
| Baseline + `pre_run_7d_avg_hr` | `8.14` | `+0.11` | `0.553` | `-0.006` |
| Baseline + all 4 features | `8.52` | `+0.49` | `0.527` | `-0.032` |
| `ctl_span=14` + all 4 features | `8.56` | `+0.52` | `0.506` | `-0.053` |

*Note: Deltas are computed against the unrounded baseline (`8.0360 bpm` / `0.5589`).*

**Decision:** **Rejected.** Adding correlated recovery and short-term volume features degraded out-of-sample error due to multicollinearity and increased variance on 266 runs.

### 1.3 Experiment C — Exponential Time-Decay Sample Weighting

Kept the 5 baseline features and `ctl_span = 42`, applying exponential time-decay sample weights (`0.5 ** (age_days / half_life_days)`) computed strictly inside each training fold (`dates.iloc[train_idx]`).

| Configuration | CV MAE (bpm) | Δ MAE | CV R² | Δ R² |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (Unweighted) | `8.04` | `0.00` | `0.559` | `0.000` |
| `half_life = 365d` | `7.92` | `-0.11` | `0.565` | `+0.006` |
| `half_life = 180d` | `7.84` | `-0.19` | `0.570` | `+0.011` |
| `half_life = 90d` (unnormalized) | `7.74` | `-0.30` | `0.578` | `+0.019` |
| **`half_life = 90d` (mean-normalized, `mean=1.0`, Selected)** | **`7.7403`** | **`-0.30`** | **`0.5752`** | **`+0.016`** |

**Follow-up validation checks:**
- **Mean-normalization sanity check** (`weights / weights.mean()`): verified that the improvement comes from recency weighting rather than inadvertently scaling Ridge's `alpha=1.0` penalty. Full-dataset weights: `mean = 1.0`, `min = 0.0627`, `max = 6.7211`.
- **Combination check** (`ctl_span = 14` + `half_life = 90d`): achieved CV MAE `7.7370 bpm` and CV R² `0.5714` — rejected in favor of keeping `ctl_span = 42`.

**Decision:** **Adopted** into `src/model.py` (`_compute_time_decay_weights`, `half_life_days=90.0`, mean-normalized) and deployed via PR on branch `feat/time-decay-weighting`.

### 1.4 Standardized Coefficient Shift (+1 SD Impact on Predicted HR)

| Feature | 90d Weighted Ridge | Unweighted Baseline |
| :--- | :---: | :---: |
| `avg_pace_min_km` (Pace) | `-12.04 bpm` | `-14.88 bpm` |
| `pre_run_fitness` (CTL) | `-0.90 bpm` | `-1.58 bpm` |
| `pre_run_fatigue` (ATL) | `-0.73 bpm` | `-0.47 bpm` |
| `distance_km` (Distance) | `+0.16 bpm` | `+1.06 bpm` |
| `cadence_spm` (Cadence) | `+0.73 bpm` | `-2.61 bpm` |

**Takeaway:** Over recent months, `distance_km` adds almost no average HR penalty (`+1.06 → +0.16 bpm`), while `cadence_spm` flips sign (`-2.61 → +0.73 bpm`), reflecting that higher cadence in recent workouts tends to accompany faster, higher-effort sessions.

---

## 2. Model Benchmark (14 Configurations across 9 Model Families)

All candidates were evaluated using the exact same `prepare_ml_dataset` pipeline (5 features), 5-Fold `TimeSeriesSplit`, and inside-fold mean-normalized 90-day time-decay weights (`_compute_time_decay_weights`). Tree hyperparameters were conservatively regularized to limit overfitting on 266 rows:

- `RandomForestRegressor(n_estimators=200, max_depth=5, min_samples_leaf=5, random_state=42)`
- `HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=100, min_samples_leaf=10, random_state=42)`
- `XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, min_child_weight=5, subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, random_state=42)`

| Rank | Model | Weighting | CV MAE (bpm) | Δ MAE vs Champion | CV R² | Δ R² vs Champion |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **1** | **`Ridge (alpha=1.0)` — Champion** | **90d weighted** | **`7.7403`** | **`0.0000`** | **`0.5752`** | **`0.0000`** |
| 2 | `Ridge (alpha=0.1)` | 90d weighted | `7.7422` | `+0.0019` | `0.5724` | `-0.0028` |
| 3 | `Poly (degree=2) + Ridge (alpha=10.0)` | 90d weighted | `7.7828` | `+0.0424` | `0.5522` | `-0.0230` |
| 4 | `HuberRegressor (epsilon=1.35, alpha=1.0)` | 90d weighted | `7.8013` | `+0.0610` | `0.5803` | `+0.0051` |
| 5 | `Ridge (alpha=10.0)` | 90d weighted | `7.8562` | `+0.1159` | `0.5811` | `+0.0059` |
| 6 | `HistGradientBoostingRegressor` | 90d weighted | `7.9688` | `+0.2285` | `0.5988` | `+0.0236` |
| 7 | `RandomForestRegressor` | 90d weighted | `8.0835` | `+0.3432` | `0.5841` | `+0.0089` |
| 8 | `HistGradientBoostingRegressor` | Unweighted | `8.1609` | `+0.4206` | `0.5899` | `+0.0147` |
| 9 | `RandomForestRegressor` | Unweighted | `8.2499` | `+0.5096` | `0.5682` | `-0.0070` |
| 10 | `XGBRegressor` | 90d weighted | `8.3755` | `+0.6352` | `0.5647` | `-0.0105` |
| 11 | `XGBRegressor` | Unweighted | `8.6665` | `+0.9261` | `0.5396` | `-0.0356` |
| 12 | `Ridge (alpha=50.0)` | 90d weighted | `8.8031` | `+1.0628` | `0.5218` | `-0.0534` |
| 13 | `Spline (n_knots=4, degree=2) + Ridge (alpha=10.0)` | 90d weighted | `8.9334` | `+1.1930` | `0.5096` | `-0.0657` |
| 14 | `SVR (rbf, C=10.0, epsilon=1.0)` | 90d weighted | `9.2825` | `+1.5422` | `0.4659` | `-0.1093` |

**Key findings:**
- **`Ridge (alpha=1.0)` with 90-day time-decay weighting remains #1 on CV MAE** (`7.7403 bpm`) while producing smooth, monotonic responses for the What-If Simulator without adding external dependencies like `xgboost`.
- **Recency weighting generalizes across model families:** 90-day weighting improved all three tree ensembles (`HistGradientBoosting`, `RandomForest`, `XGBoost`) by `0.17–0.29 bpm` MAE and `+0.009 to +0.025` R², confirming concept drift across the 20-month window.
- **`HistGradientBoostingRegressor` (90d weighted)** achieved the highest CV R² (`0.5988`, `+0.0236`) because bounded predictions soften extreme residuals under squared error, though its CV MAE was `+0.23 bpm` worse than the champion.

---

## 3. Per-Fold Breakdown (Top 2 Models, 90d Mean-Normalized)

| Fold | Train / Test Runs | Test Date Range | #1 Ridge (`alpha=1.0`) MAE | #1 R² | #2 Ridge (`alpha=0.1`) MAE | #2 R² |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: |
| 1 | 46 / 44 | 2025-07-21 – 2025-08-31 | `7.4419` | `0.4281` | `7.4786` | `0.4145` |
| 2 | 90 / 44 | 2025-09-01 – 2025-11-04 | `7.6625` | `0.5798` | `7.5951` | `0.5836` |
| 3 | 134 / 44 | 2025-11-05 – 2026-01-23 | `8.5907` | `0.5151` | `8.6117` | `0.5146` |
| 4 | 178 / 44 | 2026-01-24 – 2026-06-17 | `7.8422` | `0.6162` | `7.8571` | `0.6140` |
| 5 | 222 / 44 | 2026-06-20 – 2026-12-15 | `7.1643` | `0.7368` | `7.1687` | `0.7352` |
| **Mean** | — | — | **`7.7403`** | **`0.5752`** | **`7.7422`** | **`0.5724`** |

---

## 4. Error Analysis — Top 5 Largest Absolute OOF Errors (`Ridge(alpha=1.0)`, 90d Weighted)

*Residual = `Actual HR − Predicted HR`.*

| Fold | Date | Pace (min/km) | Distance (km) | Actual HR (bpm) | Predicted HR (bpm) | Residual (bpm) | Context |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 5 | 2026-11-26 | `8.32` | `0.52` | `163.0` | `119.7` | `+43.3` | Easy Run, 173 spm (very short/slow linear pace under-prediction) |
| 2 | 2025-10-31 | `6.69` | `4.04` | `112.0` | `152.7` | `-40.7` | Easy Run, 152 spm (unusually low recorded HR) |
| 1 | 2025-08-31 | `6.37` | `19.15` | `147.0` | `181.9` | `-34.9` | Long Run, 161 spm (linear distance extrapolation on 19 km run) |
| 2 | 2025-09-21 | `7.13` | `6.31` | `178.0` | `148.2` | `+29.8` | Interval, 123 spm (slow avg pace/cadence from rest intervals vs high HR) |
| 4 | 2026-02-04 | `8.97` | `0.87` | `141.0` | `111.2` | `+29.8` | Easy Run, 157 spm (very short/slow jog linear pace under-prediction) |

**Takeaway:** The largest out-of-fold residuals stem from session-average feature and data-regime limits—very short/slow `< 1 km` runs, `19+ km` linear distance extrapolation, interval sessions with walking recoveries, and occasional optical HR anomalies—rather than insufficient model capacity.
