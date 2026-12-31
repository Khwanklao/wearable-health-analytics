import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import TimeSeriesSplit

from src.metrics import compute_training_load
from src.model import (
    FEATURES,
    _compute_time_decay_weights,
    get_hr_zone,
    prepare_ml_dataset,
    train_hr_model,
)


def _make_synthetic_workouts(n_runs: int = 60) -> pd.DataFrame:
    """Build a deterministic multi-month synthetic running dataset with realistic HR signal."""
    rng = np.random.default_rng(42)
    start_date = pd.Timestamp("2025-06-01")
    # Space runs every 2-3 days over ~5 months
    day_offsets = np.cumsum(rng.integers(2, 4, size=n_runs))
    dates = [start_date + pd.Timedelta(days=int(d)) for d in day_offsets]

    pace = rng.uniform(4.4, 6.2, size=n_runs).round(2)
    distance = rng.uniform(3.0, 12.0, size=n_runs).round(2)
    duration = (pace * distance).round(2)
    cadence = rng.integers(162, 186, size=n_runs)

    # Clear linear relationship with small noise so Ridge CV R² is well-behaved
    noise = rng.normal(0.0, 2.5, size=n_runs)
    avg_hr = np.clip(245.0 - 16.0 * pace + 0.6 * distance + noise, 115.0, 192.0).round(0).astype(int)

    return pd.DataFrame({
        "date": dates,
        "workout_type": ["Easy Run"] * n_runs,
        "distance_km": distance,
        "duration_min": duration,
        "avg_pace_min_km": pace,
        "avg_hr": avg_hr,
        "max_hr": np.minimum(avg_hr + 15, 200),
        "cadence_spm": cadence,
        "cardiac_drift_pct": rng.uniform(0.0, 6.0, size=n_runs).round(2),
    })


class TestTimeDecayWeights:
    def test_mean_is_one_and_newest_has_largest_weight(self):
        dates = pd.Series(pd.date_range("2025-01-01", periods=10, freq="15D"))
        weights = _compute_time_decay_weights(dates, half_life_days=90.0)

        assert weights.shape == (10,)
        assert np.all(weights > 0)
        assert weights.mean() == pytest.approx(1.0, rel=1e-9)
        assert weights[-1] == weights.max()
        assert weights[0] == weights.min()
        assert np.all(np.diff(weights) > 0)

    def test_weights_halve_every_half_life_days(self):
        base = pd.Timestamp("2026-01-01")
        dates = pd.Series([
            base,
            base + pd.Timedelta(days=90),
            base + pd.Timedelta(days=180),
        ])
        weights = _compute_time_decay_weights(dates, half_life_days=90.0)

        assert weights.mean() == pytest.approx(1.0, rel=1e-9)
        assert weights[2] / weights[1] == pytest.approx(2.0, rel=1e-9)
        assert weights[1] / weights[0] == pytest.approx(2.0, rel=1e-9)
        assert weights[2] / weights[0] == pytest.approx(4.0, rel=1e-9)

    def test_consistent_across_unsorted_date_order(self):
        base = pd.Timestamp("2025-06-01")
        sorted_dates = pd.Series([base + pd.Timedelta(days=d) for d in [0, 30, 75, 120, 180]])
        unsorted_idx = [3, 0, 4, 1, 2]
        unsorted_dates = sorted_dates.iloc[unsorted_idx].reset_index(drop=True)

        w_sorted = _compute_time_decay_weights(sorted_dates, half_life_days=90.0)
        w_unsorted = _compute_time_decay_weights(unsorted_dates, half_life_days=90.0)

        np.testing.assert_allclose(w_unsorted, w_sorted[unsorted_idx], rtol=1e-12)

    def test_single_row_series_returns_unit_weight(self):
        dates = pd.Series([pd.Timestamp("2026-06-01")])
        weights = _compute_time_decay_weights(dates, half_life_days=90.0)

        assert weights.shape == (1,)
        assert np.isfinite(weights[0])
        assert weights[0] == pytest.approx(1.0, rel=1e-12)


class TestPrepareAndTrainHrModel:
    def test_prepare_ml_dataset_features_and_no_nans(self):
        raw_df = _make_synthetic_workouts(n_runs=40)
        workouts, daily = compute_training_load(raw_df)
        ml_df = prepare_ml_dataset(workouts, daily)

        assert len(ml_df) == len(workouts)
        for col in FEATURES:
            assert col in ml_df.columns
        assert ml_df[FEATURES].isna().sum().sum() == 0
        assert ml_df["date"].is_monotonic_increasing
        # First day has no prior day, so shifted pre-run load starts at 0.0
        assert ml_df.loc[0, "pre_run_fitness"] == pytest.approx(0.0)
        assert ml_df.loc[0, "pre_run_fatigue"] == pytest.approx(0.0)

    def test_train_hr_model_returns_valid_artifacts_and_predictions(self):
        raw_df = _make_synthetic_workouts(n_runs=60)
        workouts, daily = compute_training_load(raw_df)
        results = train_hr_model(workouts, daily)

        expected_keys = {"model", "data", "cv_mae", "cv_r2", "feature_importance", "oof_results"}
        assert set(results.keys()) == expected_keys

        assert isinstance(results["cv_mae"], float)
        assert isinstance(results["cv_r2"], float)
        assert np.isfinite(results["cv_mae"])
        assert np.isfinite(results["cv_r2"])
        assert results["cv_mae"] >= 0.0
        assert results["cv_r2"] > 0.5

        assert "predicted_hr" in results["data"].columns
        assert not results["data"]["predicted_hr"].isna().any()
        assert len(results["feature_importance"]) == len(FEATURES)

        sample = pd.DataFrame([{
            "avg_pace_min_km": 5.2,
            "distance_km": 6.0,
            "cadence_spm": 174,
            "pre_run_fitness": 25.0,
            "pre_run_fatigue": 30.0,
        }])
        pred = results["model"].predict(sample[FEATURES])
        assert pred.shape == (1,)
        assert np.isfinite(float(pred[0]))
        assert 80.0 <= float(pred[0]) <= 220.0

    def test_train_hr_model_oof_results_structure_and_values(self):
        raw_df = _make_synthetic_workouts(n_runs=60)
        workouts, daily = compute_training_load(raw_df)
        results = train_hr_model(workouts, daily)

        oof = results["oof_results"]
        assert isinstance(oof, pd.DataFrame)

        expected_cols = {
            "fold",
            "date",
            "avg_pace_min_km",
            "distance_km",
            "cadence_spm",
            "actual_hr",
            "predicted_hr",
            "residual",
            "abs_error",
            "workout_type",
        }
        assert expected_cols.issubset(oof.columns)

        expected_rows = sum(
            len(test_idx) for _, test_idx in TimeSeriesSplit(n_splits=5).split(workouts)
        )
        assert len(oof) == expected_rows
        assert set(oof["fold"].unique()) == {1, 2, 3, 4, 5}

        check_cols = ["actual_hr", "predicted_hr", "residual", "abs_error"]
        assert oof[check_cols].isna().sum().sum() == 0

        np.testing.assert_allclose(
            oof["residual"],
            oof["actual_hr"] - oof["predicted_hr"],
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            oof["abs_error"],
            oof["residual"].abs(),
            rtol=1e-12,
            atol=1e-12,
        )

        # Mean of per-fold OOF MAEs must match reported cv_mae
        fold_maes = oof.groupby("fold")["abs_error"].mean()
        assert float(fold_maes.mean()) == pytest.approx(results["cv_mae"], rel=1e-12)

    def test_train_hr_model_oof_results_without_workout_type(self):
        raw_df = _make_synthetic_workouts(n_runs=60).drop(columns=["workout_type"])
        workouts, daily = compute_training_load(raw_df)
        results = train_hr_model(workouts, daily)

        oof = results["oof_results"]
        assert "workout_type" not in oof.columns
        assert not oof["residual"].isna().any()

    def test_train_hr_model_excludes_short_sub500m_and_sub2min_bouts(self):
        base_df = _make_synthetic_workouts(n_runs=60)
        short_bouts = pd.DataFrame({
            "date": [
                pd.Timestamp("2025-07-01"),
                pd.Timestamp("2025-08-01"),
                pd.Timestamp("2025-09-01"),
            ],
            "workout_type": ["Interval", "Easy Run", "Interval"],
            "distance_km": [0.41, 0.45, 0.52],
            "duration_min": [1.65, 2.50, 1.90],
            "avg_pace_min_km": [4.02, 5.55, 3.65],
            "avg_hr": [165, 150, 175],
            "max_hr": [178, 160, 185],
            "cadence_spm": [162, 160, 170],
            "cardiac_drift_pct": [1.5, 1.0, 2.0],
        })
        combined = pd.concat([base_df, short_bouts], ignore_index=True)
        workouts, daily = compute_training_load(combined)
        results = train_hr_model(workouts, daily)

        ml_data = results["data"]
        oof = results["oof_results"]

        assert len(ml_data) == 60
        assert (ml_data["distance_km"] >= 0.5).all()
        assert (ml_data["duration_min"] >= 2.0).all()
        assert (oof["distance_km"] >= 0.5).all()

        expected_oof_rows = sum(
            len(test_idx) for _, test_idx in TimeSeriesSplit(n_splits=5).split(range(60))
        )
        assert len(oof) == expected_oof_rows


def test_get_hr_zone_classifications():
    assert get_hr_zone(115.0, max_hr=200.0) == "Zone 1 (Recovery)"
    assert get_hr_zone(130.0, max_hr=200.0) == "Zone 2 (Aerobic Base)"
    assert get_hr_zone(150.0, max_hr=200.0) == "Zone 3 (Tempo)"
    assert get_hr_zone(170.0, max_hr=200.0) == "Zone 4 (Threshold)"
    assert get_hr_zone(185.0, max_hr=200.0) == "Zone 5 (VO2 Max)"
