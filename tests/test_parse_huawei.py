import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.parse_huawei import (
    classify_workout,
    compute_cardiac_drift,
    parse_huawei_exports,
)


def _make_detail_data(hrs: list[int], speeds: list[float]) -> str:
    """Build a synthetic Huawei detailData string matching HR_PATTERN and SPEED_PATTERN."""
    hr_tokens = [f"tp=h-r;k={i * 5};v={h};" for i, h in enumerate(hrs)]
    sp_tokens = [f"tp=rs;k={i * 5};v={s};" for i, s in enumerate(speeds)]
    return "".join(hr_tokens + sp_tokens)


def _make_record(
    start_ms: int = 1767225600000,  # 2026-01-01 00:00:00 UTC (07:00 Asia/Bangkok)
    sport_type: int = 258,
    total_distance_m: float = 5000.0,
    total_time_ms: float = 1500000.0,  # 25.0 min
    avg_pace_sec: float = 300.0,  # 5.0 min/km
    avg_hr: float = 155.0,
    max_hr: float = 172.0,
    cadence: float = 176.0,
    detail_data: str = "",
) -> dict:
    summary = {
        "sportType": sport_type,
        "totalDistance": total_distance_m,
        "totalTime": total_time_ms,
        "avgPace": avg_pace_sec,
        "avgHeartRate": avg_hr,
        "maxHeartRate": max_hr,
        "avgStepRate": cadence,
    }
    return {
        "startTime": start_ms,
        "summaryData": json.dumps(summary),
        "detailData": detail_data,
    }


def _write_export_file(directory: Path, filename: str, records: list[dict]) -> Path:
    path = directory / filename
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


class TestParseHuaweiExports:
    def test_empty_directory_raises_file_not_found(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError, match="No motion path JSON files found"):
            parse_huawei_exports(tmp_path)

    def test_only_invalid_sessions_raises_value_error(self, tmp_path: Path):
        records = [
            _make_record(sport_type=259),  # Non-running (cycling)
            _make_record(start_ms=1767312000000, total_distance_m=300.0),  # Too short
        ]
        _write_export_file(tmp_path, "motion path detail data 01.json", records)

        with pytest.raises(ValueError, match="No valid running workouts found"):
            parse_huawei_exports(tmp_path)

    def test_valid_running_session_parsed_correctly(self, tmp_path: Path):
        # 30 HR samples drifting up from 150 -> 160 at constant speed 33.3 (3.33 m/s)
        detail = _make_detail_data(
            hrs=[150] * 15 + [160] * 15,
            speeds=[33.3] * 30,
        )
        records = [
            _make_record(
                start_ms=1767225600000,  # 2026-01-01 07:00 Asia/Bangkok
                sport_type=258,
                total_distance_m=5250.0,
                total_time_ms=1575000.0,  # 26.25 min
                avg_pace_sec=300.0,  # 5.0 min/km
                avg_hr=155.4,
                max_hr=172.2,
                cadence=176.4,
                detail_data=detail,
            )
        ]
        _write_export_file(tmp_path, "motion path detail data 01.json", records)

        df = parse_huawei_exports(tmp_path)

        assert len(df) == 1
        row = df.iloc[0]
        assert row["date"] == pd.Timestamp("2026-01-01")
        assert row["distance_km"] == pytest.approx(5.25)
        assert row["duration_min"] == pytest.approx(26.25)
        assert row["avg_pace_min_km"] == pytest.approx(5.0)
        assert row["avg_hr"] == 155
        assert row["max_hr"] == 172
        assert row["cadence_spm"] == 176
        assert row["workout_type"] == "Easy Run"
        assert row["cardiac_drift_pct"] > 0.0

    def test_filters_non_running_sport_types(self, tmp_path: Path):
        base_ms = 1767225600000
        day_ms = 86_400_000
        records = [
            _make_record(start_ms=base_ms + 0 * day_ms, sport_type=258),  # Outdoor Run
            _make_record(start_ms=base_ms + 1 * day_ms, sport_type=264),  # Indoor Run
            _make_record(start_ms=base_ms + 2 * day_ms, sport_type=280),  # Trail Run
            _make_record(start_ms=base_ms + 3 * day_ms, sport_type=257),  # Walking (filtered)
            _make_record(start_ms=base_ms + 4 * day_ms, sport_type=259),  # Cycling (filtered)
            _make_record(start_ms=base_ms + 5 * day_ms, sport_type=262),  # Swimming (filtered)
        ]
        _write_export_file(tmp_path, "motion path detail data 01.json", records)

        df = parse_huawei_exports(tmp_path)

        assert len(df) == 3
        expected_dates = [
            pd.Timestamp("2026-01-01"),
            pd.Timestamp("2026-01-02"),
            pd.Timestamp("2026-01-03"),
        ]
        assert list(df["date"]) == expected_dates

    def test_filters_short_invalid_and_extreme_pace_sessions(self, tmp_path: Path):
        base_ms = 1767225600000
        day_ms = 86_400_000
        records = [
            _make_record(start_ms=base_ms + 0 * day_ms),  # Valid baseline
            _make_record(start_ms=base_ms + 1 * day_ms, total_distance_m=450.0),  # < 0.5 km
            _make_record(start_ms=base_ms + 2 * day_ms, total_time_ms=90000.0),  # 1.5 min < 2.0 min
            _make_record(start_ms=base_ms + 3 * day_ms, avg_hr=75.0),  # < 80 bpm
            _make_record(start_ms=base_ms + 4 * day_ms, avg_pace_sec=120.0),  # 2.0 min/km < 2.5
            _make_record(start_ms=base_ms + 5 * day_ms, avg_pace_sec=780.0),  # 13.0 min/km > 12.0
        ]
        _write_export_file(tmp_path, "motion path detail data 01.json", records)

        df = parse_huawei_exports(tmp_path)

        assert len(df) == 1
        assert df.iloc[0]["date"] == pd.Timestamp("2026-01-01")

    def test_retains_fast_400m_interval_as_interval(self, tmp_path: Path):
        records = [
            _make_record(
                start_ms=1767225600000,
                total_distance_m=410.0,  # 0.41 km
                total_time_ms=99_000.0,  # 1.65 min
                avg_pace_sec=241.2,      # 4.02 min/km
                avg_hr=165.0,
                max_hr=178.0,
                cadence=162.0,
            )
        ]
        _write_export_file(tmp_path, "motion path detail data 01.json", records)

        df = parse_huawei_exports(tmp_path)

        assert len(df) == 1
        row = df.iloc[0]
        assert row["distance_km"] == pytest.approx(0.41)
        assert row["duration_min"] == pytest.approx(1.65)
        assert row["avg_pace_min_km"] == pytest.approx(4.02)
        assert row["workout_type"] == "Interval"

    def test_drops_slow_400m_bout_and_ultra_short_glitches(self, tmp_path: Path):
        base_ms = 1767225600000
        day_ms = 86_400_000
        records = [
            _make_record(start_ms=base_ms + 0 * day_ms),  # Valid baseline
            # Slow 400m bout (~9.76 min/km > 4.75) -> dropped
            _make_record(
                start_ms=base_ms + 1 * day_ms,
                total_distance_m=420.0,
                total_time_ms=246_000.0,  # 4.10 min
                avg_pace_sec=585.6,       # 9.76 min/km
                avg_hr=120.0,
            ),
            # Ultra-short distance glitch (< 0.35 km) even at fast pace -> dropped
            _make_record(
                start_ms=base_ms + 2 * day_ms,
                total_distance_m=300.0,
                total_time_ms=72_000.0,   # 1.20 min
                avg_pace_sec=240.0,       # 4.00 min/km
                avg_hr=165.0,
            ),
            # Ultra-short duration glitch (< 1.0 min) even at fast pace -> dropped
            _make_record(
                start_ms=base_ms + 3 * day_ms,
                total_distance_m=360.0,
                total_time_ms=54_000.0,   # 0.90 min
                avg_pace_sec=240.0,       # 4.00 min/km
                avg_hr=165.0,
            ),
        ]
        _write_export_file(tmp_path, "motion path detail data 01.json", records)

        df = parse_huawei_exports(tmp_path)

        assert len(df) == 1
        assert df.iloc[0]["date"] == pd.Timestamp("2026-01-01")

    def test_deduplicates_duplicate_start_time_across_files(self, tmp_path: Path):
        dup_ms = 1767225600000
        other_ms = dup_ms + 86_400_000
        rec_a = _make_record(start_ms=dup_ms, total_distance_m=5000.0)
        rec_dup = _make_record(start_ms=dup_ms, total_distance_m=6000.0)
        rec_b = _make_record(start_ms=other_ms, total_distance_m=7500.0)

        _write_export_file(tmp_path, "motion path detail data 01.json", [rec_a])
        _write_export_file(tmp_path, "motion path detail data 02.json", [rec_dup, rec_b])

        df = parse_huawei_exports(tmp_path)

        assert len(df) == 2
        # First occurrence is retained for duplicate startTime
        assert df.iloc[0]["distance_km"] == pytest.approx(5.0)
        assert df.iloc[1]["distance_km"] == pytest.approx(7.5)


class TestDetailAndClassificationHelpers:
    def test_compute_cardiac_drift_empty_returns_nans(self):
        drift, cv = compute_cardiac_drift("")
        assert np.isnan(drift)
        assert np.isnan(cv)

    def test_compute_cardiac_drift_positive_when_hr_rises_at_steady_speed(self):
        detail = _make_detail_data(
            hrs=[140] * 15 + [154] * 15,
            speeds=[30.0] * 30,
        )
        drift, cv = compute_cardiac_drift(detail)
        assert drift > 0.0
        assert cv == pytest.approx(0.0)

    @pytest.mark.parametrize(
        "distance_km,avg_pace,avg_hr,speed_cv,expected",
        [
            # Slow high-variability walk/jog must NOT be misclassified as Interval
            (3.17, 9.95, 111, 0.35, "Easy Run"),
            # Short slow cooldown
            (0.41, 6.18, 130, 0.20, "Easy Run"),
            # Short fast 400m interval
            (0.42, 3.80, 165, 0.10, "Interval"),
            # 1km fast repeat/test
            (1.01, 4.63, 175, 0.10, "Interval"),
            # Early-cycle 1km interval within 4.75 pace threshold
            (1.02, 4.68, 168, 0.10, "Interval"),
            (1.02, 4.75, 168, 0.10, "Interval"),
            # Just slower than 4.75 threshold with sub-172 HR -> Easy Run
            (1.02, 4.76, 168, 0.10, "Easy Run"),
            # Medium fast run -> Tempo (not Interval)
            (2.50, 4.50, 170, 0.10, "Tempo"),
            # High-HR steady run -> Tempo
            (5.00, 5.10, 174, 0.08, "Tempo"),
            # Long run
            (10.0, 5.80, 155, 0.10, "Long Run"),
            # Standard easy run
            (5.00, 5.60, 148, 0.05, "Easy Run"),
        ],
    )
    def test_classify_workout_categories(self, distance_km, avg_pace, avg_hr, speed_cv, expected):
        assert classify_workout(
            distance_km=distance_km,
            avg_pace=avg_pace,
            avg_hr=avg_hr,
            speed_cv=speed_cv,
        ) == expected
