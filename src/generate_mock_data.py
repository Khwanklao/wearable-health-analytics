from pathlib import Path
import numpy as np
import pandas as pd

def generate_running_data(num_days: int = 90, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=num_days, freq="D")

    records = []
    for date in dates:
        # จำลองว่าวิ่งประมาณ 4-5 วันต่อสัปดาห์
        if rng.random() > 0.65:
            continue

        workout_type = rng.choice(
            ["Easy Run", "Tempo", "Interval", "Long Run"],
            p=[0.55, 0.15, 0.15, 0.15],
        )

        if workout_type == "Easy Run":
            distance_km = rng.uniform(3.5, 5.5)
            avg_pace = rng.uniform(5.0, 5.6)      # นาที/กม.
            avg_hr = rng.integers(145, 160)
            cadence = rng.integers(168, 176)
            drift = rng.uniform(1.5, 4.5)
        elif workout_type == "Tempo":
            distance_km = rng.uniform(4.5, 6.5)
            avg_pace = rng.uniform(4.15, 4.55)
            avg_hr = rng.integers(168, 180)
            cadence = rng.integers(176, 184)
            drift = rng.uniform(3.0, 6.5)
        elif workout_type == "Interval":
            distance_km = rng.uniform(3.0, 5.0)
            avg_pace = rng.uniform(3.9, 4.35)
            avg_hr = rng.integers(172, 186)
            cadence = rng.integers(180, 190)
            drift = rng.uniform(4.0, 8.0)
        else:  # Long Run
            distance_km = rng.uniform(7.5, 10.5)
            avg_pace = rng.uniform(5.1, 5.75)
            avg_hr = rng.integers(152, 168)
            cadence = rng.integers(166, 174)
            drift = rng.uniform(4.5, 9.0)

        duration_min = distance_km * avg_pace
        max_hr = int(min(200, avg_hr + rng.integers(10, 20)))

        records.append({
            "date": date,
            "workout_type": workout_type,
            "distance_km": round(distance_km, 2),
            "duration_min": round(duration_min, 2),
            "avg_pace_min_km": round(avg_pace, 2),
            "avg_hr": int(avg_hr),
            "max_hr": max_hr,
            "cadence_spm": int(cadence),
            "cardiac_drift_pct": round(drift, 2),
        })

    return pd.DataFrame(records)

if __name__ == "__main__":
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    df = generate_running_data()
    output_path = output_dir / "workouts_summary.parquet"
    df.to_parquet(output_path, index=False)

    print(f"Saved {len(df)} mock runs to {output_path}")
    print(df.head())
