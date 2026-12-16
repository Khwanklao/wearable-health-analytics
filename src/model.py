import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "avg_pace_min_km",
    "distance_km",
    "cadence_spm",
    "pre_run_fitness",
    "pre_run_fatigue",
]

FEATURE_LABELS = {
    "avg_pace_min_km": "Pace (min/km)",
    "distance_km": "Distance (km)",
    "cadence_spm": "Cadence (spm)",
    "pre_run_fitness": "Pre-run Fitness (CTL)",
    "pre_run_fatigue": "Pre-run Fatigue (ATL)",
}


def prepare_ml_dataset(workouts: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """Merge workouts with previous-day Fitness/Fatigue to prevent data leakage."""
    daily_shifted = daily[["date", "fitness_ctl", "fatigue_atl"]].copy()
    daily_shifted["pre_run_fitness"] = daily_shifted["fitness_ctl"].shift(1).fillna(0.0)
    daily_shifted["pre_run_fatigue"] = daily_shifted["fatigue_atl"].shift(1).fillna(0.0)

    ml_df = workouts.merge(
        daily_shifted[["date", "pre_run_fitness", "pre_run_fatigue"]],
        on="date",
        how="left",
    ).sort_values("date").reset_index(drop=True)

    return ml_df


def train_hr_model(workouts: pd.DataFrame, daily: pd.DataFrame) -> dict:
    """Train a Ridge Regression pipeline with TimeSeriesSplit cross-validation."""
    ml_df = prepare_ml_dataset(workouts, daily)
    X = ml_df[FEATURES]
    y = ml_df["avg_hr"]

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=1.0)),
    ])

    # TimeSeriesSplit เพื่อทดสอบโมเดลตามลำดับเวลาจริง
    tscv = TimeSeriesSplit(n_splits=5)
    maes, r2s = [], []

    for train_idx, test_idx in tscv.split(X):
        pipeline.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = pipeline.predict(X.iloc[test_idx])
        maes.append(mean_absolute_error(y.iloc[test_idx], preds))
        r2s.append(r2_score(y.iloc[test_idx], preds))

    # เทรนโมเดลตัวจริงด้วยข้อมูลทั้งหมดเพื่อใช้ทำนายใน Simulator
    pipeline.fit(X, y)
    ml_df["predicted_hr"] = pipeline.predict(X).round(1)

    coef_df = pd.DataFrame({
        "feature": [FEATURE_LABELS[f] for f in FEATURES],
        "impact_bpm_per_sd": pipeline.named_steps["ridge"].coef_,
    }).sort_values("impact_bpm_per_sd")

    return {
        "model": pipeline,
        "data": ml_df,
        "cv_mae": float(np.mean(maes)),
        "cv_r2": float(np.mean(r2s)),
        "feature_importance": coef_df,
    }


def get_hr_zone(hr: float, max_hr: float = 200.0) -> str:
    """Classify predicted heart rate into standard 5 HR zones."""
    pct = hr / max_hr
    if pct < 0.60:
        return "Zone 1 (Recovery)"
    if pct < 0.70:
        return "Zone 2 (Aerobic Base)"
    if pct < 0.80:
        return "Zone 3 (Tempo)"
    if pct < 0.90:
        return "Zone 4 (Threshold)"
    return "Zone 5 (VO2 Max)"
