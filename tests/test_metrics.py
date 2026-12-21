import numpy as np
import pandas as pd
import pytest

from src.metrics import calculate_trimp, compute_training_load, format_pace
from src.model import prepare_ml_dataset


def _make_sample_workouts() -> pd.DataFrame:
    return pd.DataFrame({
        "date": [
            "2026-01-01",
            "2026-01-03",
            "2026-01-05",
            "2026-01-05",  # Same-day second run
            "2026-01-08",
            "2026-01-10",
            "2026-01-12",
            "2026-01-15",
        ],
        "workout_type": [
            "Easy Run",
            "Easy Run",
            "Easy Run",
            "Tempo",
            "Long Run",
            "Easy Run",
            "Interval",
            "Easy Run",
        ],
        "distance_km": [5.0, 6.0, 3.0, 5.0, 10.0, 5.5, 6.0, 5.0],
        "duration_min": [28.0, 33.0, 18.0, 24.0, 60.0, 31.0, 30.0, 29.0],
        "avg_pace_min_km": [5.6, 5.5, 6.0, 4.8, 6.0, 5.64, 5.0, 5.8],
        "avg_hr": [145, 148, 140, 170, 155, 146, 172, 144],
        "max_hr": [160, 162, 152, 185, 170, 160, 188, 158],
        "cadence_spm": [172, 174, 170, 180, 172, 173, 182, 171],
        "cardiac_drift_pct": [2.1, 1.8, 1.0, 3.5, 4.2, 1.5, 3.0, 1.2],
    })


class TestCalculateTrimp:
    def test_clamps_hr_below_rhr_and_above_max_hr(self):
        duration = pd.Series([30.0, 30.0, 30.0])
        avg_hr = pd.Series([45.0, 55.0, 215.0])  # below RHR, equal to RHR, above max HR

        trimp = calculate_trimp(duration, avg_hr, rhr=55.0, max_hr=200.0)

        assert trimp.iloc[0] == pytest.approx(0.0)
        assert trimp.iloc[1] == pytest.approx(0.0)
        expected_max = 30.0 * 1.0 * 0.64 * np.exp(1.92)
        assert trimp.iloc[2] == pytest.approx(expected_max, rel=1e-9)

    def test_increases_monotonically_with_hr_and_duration(self):
        trimp_hr = calculate_trimp(pd.Series([30.0, 30.0, 30.0]), pd.Series([130.0, 155.0, 180.0]))
        assert trimp_hr.iloc[0] < trimp_hr.iloc[1] < trimp_hr.iloc[2]

        trimp_dur = calculate_trimp(pd.Series([20.0, 40.0, 60.0]), pd.Series([150.0, 150.0, 150.0]))
        assert trimp_dur.iloc[0] < trimp_dur.iloc[1] < trimp_dur.iloc[2]


class TestComputeTrainingLoad:
    def test_returns_continuous_daily_grid_and_expected_columns(self):
        df = _make_sample_workouts()
        workouts, daily = compute_training_load(df)

        assert len(workouts) == len(df)
        assert "trimp" in workouts.columns
        assert "efficiency_factor" in workouts.columns
        assert workouts["date"].is_monotonic_increasing

        # Check Efficiency Factor formula on first row
        expected_ef = round((1000.0 / workouts.loc[0, "avg_pace_min_km"]) / workouts.loc[0, "avg_hr"], 3)
        assert workouts.loc[0, "efficiency_factor"] == pytest.approx(expected_ef)

        # Continuous calendar from 2026-01-01 to 2026-01-15 -> 15 rows
        assert len(daily) == 15
        assert (daily["date"].diff().dropna() == pd.Timedelta(days=1)).all()

        # Rest day (2026-01-02) has TRIMP == 0.0
        rest_row = daily.loc[daily["date"] == pd.Timestamp("2026-01-02")].iloc[0]
        assert rest_row["trimp"] == pytest.approx(0.0)

        # Same-day double run (2026-01-05) sums both sessions' TRIMP
        double_day_expected = workouts.loc[workouts["date"] == pd.Timestamp("2026-01-05"), "trimp"].sum()
        double_day_daily = daily.loc[daily["date"] == pd.Timestamp("2026-01-05"), "trimp"].iloc[0]
        assert double_day_daily == pytest.approx(double_day_expected)

        # Readiness score bounds & integer dtype
        assert daily["readiness_score"].between(20, 100).all()
        assert np.issubdtype(daily["readiness_score"].dtype, np.integer)

        # TSB matches CTL - ATL
        np.testing.assert_allclose(
            daily["form_tsb"],
            (daily["fitness_ctl"] - daily["fatigue_atl"]).round(1),
            atol=1e-9,
        )

    def test_no_temporal_data_leakage_from_future_or_same_day_workouts(self):
        """Mutating workouts on/after a cutoff date must not alter earlier daily metrics
        or pre-run fitness/fatigue on or before the cutoff date."""
        df_base = _make_sample_workouts()
        cutoff = pd.Timestamp("2026-01-08")

        workouts_a, daily_a = compute_training_load(df_base)
        ml_a = prepare_ml_dataset(workouts_a, daily_a)

        # Heavily mutate workouts on and after the cutoff date
        df_mutated = df_base.copy()
        mut_mask = pd.to_datetime(df_mutated["date"]) >= cutoff
        df_mutated.loc[mut_mask, "duration_min"] = 180.0
        df_mutated.loc[mut_mask, "avg_hr"] = 195

        workouts_b, daily_b = compute_training_load(df_mutated)
        ml_b = prepare_ml_dataset(workouts_b, daily_b)

        # 1. Daily CTL/ATL/TSB/Readiness strictly before cutoff must be identical
        prior_daily_a = daily_a.loc[daily_a["date"] < cutoff].reset_index(drop=True)
        prior_daily_b = daily_b.loc[daily_b["date"] < cutoff].reset_index(drop=True)
        pd.testing.assert_frame_equal(prior_daily_a, prior_daily_b)

        # 2. Pre-run fitness/fatigue ON AND BEFORE cutoff must be identical (shift(1) guarantee)
        cols = ["date", "pre_run_fitness", "pre_run_fatigue"]
        pre_a = ml_a.loc[ml_a["date"] <= cutoff, cols].reset_index(drop=True)
        pre_b = ml_b.loc[ml_b["date"] <= cutoff, cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(pre_a, pre_b)

        # 3. Sanity check: workouts strictly after cutoff DO reflect the mutation
        post_a = ml_a.loc[ml_a["date"] > cutoff, ["pre_run_fitness", "pre_run_fatigue"]].reset_index(drop=True)
        post_b = ml_b.loc[ml_b["date"] > cutoff, ["pre_run_fitness", "pre_run_fatigue"]].reset_index(drop=True)
        assert not post_a.equals(post_b)


class TestFormatPace:
    @pytest.mark.parametrize(
        "pace,expected",
        [
            (5.0, "5:00"),
            (5.25, "5:15"),
            (4.5, "4:30"),
            (4.999, "5:00"),  # seconds == 60 rollover
            (6.0833, "6:05"),
        ],
    )
    def test_format_pace_conversions(self, pace, expected):
        assert format_pace(pace) == expected
