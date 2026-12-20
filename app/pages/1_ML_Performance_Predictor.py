import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.metrics import compute_training_load, format_pace
from src.model import FEATURES, get_hr_zone, train_hr_model

st.set_page_config(
    page_title="ML Performance Predictor",
    page_icon="🤖",
    layout="wide",
)

DATA_PATH = ROOT_DIR / "data" / "processed" / "workouts_summary.parquet"


@st.cache_data
def load_and_train():
    raw_df = pd.read_parquet(DATA_PATH)
    workouts, daily = compute_training_load(raw_df)
    results = train_hr_model(workouts, daily)
    return workouts, daily, results


workouts, daily, results = load_and_train()
ml_df = results["data"]

st.title("🤖 ML Heart Rate & Performance Predictor")
st.caption("Ridge Regression trained with 5-Fold TimeSeriesSplit & 90-day time-decay weighting (leakage-free pre-run fatigue features)")

# --- Model Metrics ---
m1, m2, m3 = st.columns(3)
m1.metric("CV Mean Absolute Error (MAE)", f"±{results['cv_mae']:.2f} bpm")
m2.metric("CV R² Score", f"{results['cv_r2']:.2f}")
m3.metric("Training Runs", f"{len(ml_df)} sessions")

st.divider()

# --- Interactive What-If Simulator ---
st.subheader("🎛️ What-If Run Simulator")
st.write("Adjust your planned workout parameters to predict your expected average heart rate and HR zone.")

sim_col1, sim_col2 = st.columns([2, 1])

with sim_col1:
    c1, c2 = st.columns(2)
    target_pace = c1.slider("Target Pace (min/km)", min_value=3.8, max_value=6.5, value=5.0, step=0.05)
    target_dist = c2.slider("Distance (km)", min_value=2.0, max_value=15.0, value=5.0, step=0.5)

    c3, c4 = st.columns(2)
    cadence_series = ml_df["cadence_spm"].dropna()
    if not cadence_series.empty:
        cad_min = max(120, (int(cadence_series.min()) // 5) * 5)
        cad_max = min(210, ((int(cadence_series.max()) + 4) // 5) * 5)
        median_cadence = int(round(float(cadence_series.median())))
    else:
        cad_min, cad_max, median_cadence = 130, 200, 174
    if cad_min >= cad_max:
        cad_min, cad_max = 130, 200
    default_cad_low = max(cad_min, min(cad_max, median_cadence - 5))
    default_cad_high = max(default_cad_low, min(cad_max, median_cadence + 5))

    cad_low, cad_high = c3.slider(
        "Cadence Range (spm)",
        min_value=cad_min,
        max_value=cad_max,
        value=(default_cad_low, default_cad_high),
        step=1,
    )
    latest_fatigue = float(daily.iloc[-1]["fatigue_atl"])
    latest_fitness = float(daily.iloc[-1]["fitness_ctl"])
    current_fatigue = c4.slider(
        "Pre-run Fatigue (ATL)",
        min_value=0.0,
        max_value=100.0,
        value=min(100.0, round(latest_fatigue, 1)),
        step=1.0,
    )

cad_mid = (cad_low + cad_high) / 2.0
input_df = pd.DataFrame([
    {
        "avg_pace_min_km": target_pace,
        "distance_km": target_dist,
        "cadence_spm": cad_val,
        "pre_run_fitness": latest_fitness,
        "pre_run_fatigue": current_fatigue,
    }
    for cad_val in (cad_low, cad_mid, cad_high)
])
preds = results["model"].predict(input_df[FEATURES])
pred_hr_low, pred_hr_mid, pred_hr_high = float(preds[0]), float(preds[1]), float(preds[2])
low_hr = round(min(pred_hr_low, pred_hr_high))
high_hr = round(max(pred_hr_low, pred_hr_high))
pred_zone = get_hr_zone(pred_hr_mid)

with sim_col2:
    st.metric("Planned Pace", f"{format_pace(target_pace)} /km")
    st.metric("Predicted Avg HR", f"{round(pred_hr_mid)} bpm")
    if low_hr != high_hr:
        st.caption(f"Range: {low_hr}–{high_hr} bpm for {cad_low}–{cad_high} spm")
    st.info(f"**Estimated Intensity:** {pred_zone}")

st.divider()

# --- Diagnostics Charts ---
left_col, right_col = st.columns(2)

with left_col:
    st.subheader("Actual vs Predicted Heart Rate")
    fig_actual = px.scatter(
        ml_df,
        x="avg_hr",
        y="predicted_hr",
        color="workout_type",
        hover_data=["date", "avg_pace_min_km", "distance_km"],
        labels={"avg_hr": "Actual Avg HR (bpm)", "predicted_hr": "Predicted Avg HR (bpm)"},
    )
    min_hr, max_hr_val = ml_df["avg_hr"].min() - 5, ml_df["avg_hr"].max() + 5
    fig_actual.add_trace(
        go.Scatter(
            x=[min_hr, max_hr_val],
            y=[min_hr, max_hr_val],
            mode="lines",
            name="Perfect Prediction",
            line=dict(dash="dash", color="gray"),
        )
    )
    fig_actual.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_actual, use_container_width=True)

with right_col:
    st.subheader("Feature Impact on Heart Rate")
    coef_df = results["feature_importance"]
    fig_imp = px.bar(
        coef_df,
        x="impact_bpm_per_sd",
        y="feature",
        orientation="h",
        color="impact_bpm_per_sd",
        color_continuous_scale="RdBu_r",
        labels={
            "impact_bpm_per_sd": "HR Change per +1 SD (bpm)",
            "feature": "",
        },
    )
    fig_imp.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10), coloraxis_showscale=False)
    st.plotly_chart(fig_imp, use_container_width=True)
