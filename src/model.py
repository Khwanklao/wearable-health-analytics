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
    ).sort_values("date", kind="mergesort").reset_index(drop=True)

    return ml_df


def _compute_time_decay_weights(
    dates: pd.Series, half_life_days: float = 90.0
) -> np.ndarray:
    """Compute mean-normalized exponential time-decay sample weights favoring recent runs."""
    age_days = (dates.max() - dates).dt.days.astype(float)
    weights = np.power(0.5, age_days / half_life_days)
    weights = weights / weights.mean()
    return weights.to_numpy(dtype=float)


def train_hr_model(workouts: pd.DataFrame, daily: pd.DataFrame) -> dict:
    """Train a Ridge Regression pipeline with TimeSeriesSplit cross-validation."""
    # Exclude sub-500m / sub-2-min bouts (e.g., 400m repeats) from ML training and CV:
    # tethered GPS lag and optical HR lag make short-bout session averages noisy.
    clean_workouts = workouts[
        (workouts["distance_km"] >= 0.5) & (workouts["duration_min"] >= 2.0)
    ]
    ml_df = prepare_ml_dataset(clean_workouts, daily)
    X = ml_df[FEATURES]
    y = ml_df["avg_hr"]
    dates = ml_df["date"]

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=1.0)),
    ])

    # TimeSeriesSplit เพื่อทดสอบโมเดลตามลำดับเวลาจริง
    tscv = TimeSeriesSplit(n_splits=5)
    maes, r2s = [], []
    oof_frames = []
    has_workout_type = "workout_type" in ml_df.columns

    for fold_idx, (train_idx, test_idx) in enumerate(tscv.split(X), start=1):
        train_weights = _compute_time_decay_weights(dates.iloc[train_idx])
        pipeline.fit(
            X.iloc[train_idx],
            y.iloc[train_idx],
            ridge__sample_weight=train_weights,
        )
        preds = pipeline.predict(X.iloc[test_idx])
        actuals = y.iloc[test_idx].to_numpy(dtype=float)
        residuals = actuals - preds

        maes.append(mean_absolute_error(actuals, preds))
        r2s.append(r2_score(actuals, preds))

        fold_df = pd.DataFrame({
            "fold": fold_idx,
            "date": ml_df["date"].iloc[test_idx].to_numpy(),
            "avg_pace_min_km": ml_df["avg_pace_min_km"].iloc[test_idx].to_numpy(dtype=float),
            "distance_km": ml_df["distance_km"].iloc[test_idx].to_numpy(dtype=float),
            "cadence_spm": ml_df["cadence_spm"].iloc[test_idx].to_numpy(dtype=float),
            "actual_hr": actuals,
            "predicted_hr": preds.astype(float),
            "residual": residuals.astype(float),
            "abs_error": np.abs(residuals).astype(float),
        })
        if has_workout_type:
            fold_df["workout_type"] = ml_df["workout_type"].iloc[test_idx].to_numpy()
        oof_frames.append(fold_df)

    oof_results = pd.concat(oof_frames, ignore_index=True)

    # เทรนโมเดลตัวจริงด้วยข้อมูลทั้งหมดเพื่อใช้ทำนายใน Simulator
    full_weights = _compute_time_decay_weights(dates)
    pipeline.fit(X, y, ridge__sample_weight=full_weights)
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
        "oof_results": oof_results,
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
