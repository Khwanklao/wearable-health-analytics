import numpy as np
import pandas as pd


def calculate_trimp(
    duration_min: pd.Series,
    avg_hr: pd.Series,
    rhr: float = 55.0,
    max_hr: float = 200.0,
) -> pd.Series:
    """Calculate Banister's Training Impulse (TRIMP) for male runners."""
    hrr = ((avg_hr - rhr) / (max_hr - rhr)).clip(lower=0.0, upper=1.0)
    return duration_min * hrr * 0.64 * np.exp(1.92 * hrr)


def compute_training_load(
    df: pd.DataFrame,
    rhr: float = 55.0,
    max_hr: float = 200.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return enriched workouts DataFrame and daily Fitness/Fatigue/Readiness DataFrame."""
    workouts = df.copy()
    workouts["date"] = pd.to_datetime(workouts["date"])
    workouts = workouts.sort_values("date").reset_index(drop=True)

    workouts["trimp"] = calculate_trimp(
        workouts["duration_min"], workouts["avg_hr"], rhr=rhr, max_hr=max_hr
    ).round(1)

    # Efficiency Factor: speed (meters/min) divided by avg HR
    workouts["efficiency_factor"] = (
        (1000.0 / workouts["avg_pace_min_km"]) / workouts["avg_hr"]
    ).round(3)

    # สร้างตารางรายวันต่อเนื่อง (วันที่ไม่ได้วิ่ง TRIMP = 0)
    full_dates = pd.date_range(workouts["date"].min(), workouts["date"].max(), freq="D")
    daily = (
        workouts.groupby("date", as_index=True)["trimp"]
        .sum()
        .reindex(full_dates, fill_value=0.0)
        .rename_axis("date")
        .reset_index()
    )

    daily["fitness_ctl"] = daily["trimp"].ewm(span=42, adjust=False).mean().round(1)
    daily["fatigue_atl"] = daily["trimp"].ewm(span=7, adjust=False).mean().round(1)
    daily["form_tsb"] = (daily["fitness_ctl"] - daily["fatigue_atl"]).round(1)

    # แปลง Form (TSB) เป็น Readiness Score (0-100)
    daily["readiness_score"] = (75 + daily["form_tsb"] * 1.5).clip(20, 100).round(0).astype(int)

    return workouts, daily


def format_pace(pace_min_km: float) -> str:
    """Convert decimal pace (e.g., 5.25) to mm:ss string (e.g., 5:15)."""
    minutes = int(pace_min_km)
    seconds = int(round((pace_min_km - minutes) * 60))
    if seconds == 60:
        minutes += 1
        seconds = 0
    return f"{minutes}:{seconds:02d}"
