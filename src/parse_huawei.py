import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# รหัสกีฬาหมวดการวิ่งของ Huawei Health
# 258 = Outdoor Run, 264 = Indoor/Treadmill Run, 280 = Trail Run
RUNNING_SPORT_TYPES = {258, 264, 280}

HR_PATTERN = re.compile(r"tp=h-r;k=\d+;v=(\d+);")
SPEED_PATTERN = re.compile(r"tp=rs;k=\d+;v=([\d.]+);")


def compute_cardiac_drift(detail_str: str) -> tuple[float, float]:
    """
    Calculate Cardiac Drift (%) and speed CV from detailData without reading GPS (tp=lbs).
    Returns (cardiac_drift_pct, speed_cv).
    """
    if not detail_str:
        return np.nan, np.nan

    hrs = np.array([int(v) for v in HR_PATTERN.findall(detail_str)], dtype=float)
    speeds = np.array([float(v) for v in SPEED_PATTERN.findall(detail_str)], dtype=float)

    # กรองค่าผิดปกติและช่วงหยุดพัก
    hrs = hrs[(hrs >= 60) & (hrs <= 220)]
    speeds = speeds[speeds >= 5.0]  # > 0.5 m/s

    speed_cv = float(np.std(speeds) / np.mean(speeds)) if len(speeds) >= 10 else np.nan

    if len(hrs) < 20 or len(speeds) < 20:
        return np.nan, speed_cv

    # ตัดช่วงวอร์มอัพ 10% แรกออก แล้วเทียบ Efficiency Factor ครึ่งแรก vs ครึ่งหลัง
    hr_start = max(1, int(len(hrs) * 0.1))
    sp_start = max(1, int(len(speeds) * 0.1))

    hrs_trim = hrs[hr_start:]
    speeds_trim = speeds[sp_start:]

    hr_mid = len(hrs_trim) // 2
    sp_mid = len(speeds_trim) // 2

    hr1, hr2 = np.mean(hrs_trim[:hr_mid]), np.mean(hrs_trim[hr_mid:])
    sp1, sp2 = np.mean(speeds_trim[:sp_mid]), np.mean(speeds_trim[sp_mid:])

    if hr1 <= 0 or hr2 <= 0 or sp1 <= 0:
        return np.nan, speed_cv

    ef1 = sp1 / hr1
    ef2 = sp2 / hr2
    drift_pct = ((ef1 - ef2) / ef1) * 100.0
    return float(np.clip(drift_pct, -20.0, 35.0)), speed_cv


def classify_workout(distance_km: float, avg_pace: float, avg_hr: float, speed_cv: float) -> str:
    """Classify running session based on distance, pace, and HR."""
    # `speed_cv` is kept in the signature for backward compatibility; it is no longer used
    # because slow walking/cooldown sessions inflate CV when mean speed is low.
    if distance_km >= 7.0:
        return "Long Run"
    if distance_km <= 1.5 and avg_pace <= 4.75:
        return "Interval"
    if avg_pace <= 4.75 or avg_hr >= 172:
        return "Tempo"
    return "Easy Run"


def parse_huawei_exports(raw_dir: Path) -> pd.DataFrame:
    files = sorted(raw_dir.rglob("motion path detail data*.json"))
    if not files:
        raise FileNotFoundError(f"No motion path JSON files found under {raw_dir}")

    rows = []
    seen_start_times = set()
    sport_type_counts: dict[int, int] = {}

    for path in files:
        with path.open("r", encoding="utf-8") as f:
            records = json.load(f)

        for rec in records:
            start_ms = rec.get("startTime")
            if not start_ms or start_ms in seen_start_times:
                continue

            summary_raw = rec.get("summaryData")
            if not summary_raw:
                continue

            summary = json.loads(summary_raw) if isinstance(summary_raw, str) else summary_raw
            sport_type = summary.get("sportType")
            sport_type_counts[sport_type] = sport_type_counts.get(sport_type, 0) + 1

            if sport_type not in RUNNING_SPORT_TYPES:
                continue

            distance_km = summary.get("totalDistance", 0) / 1000.0
            duration_min = summary.get("totalTime", 0) / 60000.0
            avg_pace_sec = summary.get("avgPace", 0)
            avg_pace_min_km = (avg_pace_sec / 60.0) if avg_pace_sec > 0 else (
                duration_min / distance_km if distance_km > 0 else 0.0
            )
            avg_hr = summary.get("avgHeartRate", 0)
            max_hr = summary.get("maxHeartRate", 0)
            cadence = summary.get("avgStepRate", 0)

            # กรองเซสชันที่สั้นเกินไปหรือไม่มีข้อมูลชีพจร (คง 400m interval ที่วิ่งเร็วไว้สำหรับ Analytics)
            is_standard_run = distance_km >= 0.5 and duration_min >= 2.0
            is_short_fast_interval = (
                distance_km >= 0.35
                and duration_min >= 1.0
                and avg_pace_min_km <= 4.75
            )
            if avg_hr < 80 or not (is_standard_run or is_short_fast_interval):
                continue
            if not (2.5 <= avg_pace_min_km <= 12.0):
                continue

            seen_start_times.add(start_ms)

            # แปลงเวลาเป็น Asia/Bangkok (UTC+7)
            run_date = (
                pd.to_datetime(start_ms, unit="ms", utc=True)
                .tz_convert("Asia/Bangkok")
                .tz_localize(None)
                .normalize()
            )

            drift_pct, speed_cv = compute_cardiac_drift(rec.get("detailData", ""))
            workout_type = classify_workout(distance_km, avg_pace_min_km, avg_hr, speed_cv)

            rows.append({
                "date": run_date,
                "workout_type": workout_type,
                "distance_km": round(distance_km, 2),
                "duration_min": round(duration_min, 2),
                "avg_pace_min_km": round(avg_pace_min_km, 2),
                "avg_hr": int(round(avg_hr)),
                "max_hr": int(round(max_hr)) if max_hr > 0 else int(round(avg_hr)),
                "cadence_spm": int(round(cadence)) if cadence > 0 else np.nan,
                "cardiac_drift_pct": round(drift_pct, 2) if not np.isnan(drift_pct) else np.nan,
            })

    print(f"All sportTypes found across {len(files)} files: {sport_type_counts}")

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No valid running workouts found after filtering.")

    df = df.sort_values("date").reset_index(drop=True)

    # เติมค่าว่างของ cadence และ cardiac_drift ด้วยค่ามัธยฐานเพื่อไม่ให้โมเดล ML error
    if df["cadence_spm"].isna().any():
        df["cadence_spm"] = df["cadence_spm"].fillna(df["cadence_spm"].median()).round().astype(int)
    else:
        df["cadence_spm"] = df["cadence_spm"].astype(int)

    if df["cardiac_drift_pct"].isna().any():
        df["cardiac_drift_pct"] = df["cardiac_drift_pct"].fillna(df["cardiac_drift_pct"].median()).round(2)

    return df


if __name__ == "__main__":
    raw_dir = Path("data/raw")
    output_path = Path("data/processed/workouts_summary.parquet")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = parse_huawei_exports(raw_dir)
    df.to_parquet(output_path, index=False)

    print(f"\nSaved {len(df)} REAL running workouts to {output_path}")
    print(f"Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    print("\nWorkout type breakdown:")
    print(df["workout_type"].value_counts())
    print("\nLatest 5 runs:")
    print(df.tail(5).to_string(index=False))
