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
excluded_short = len(workouts) - len(ml_df)
st.caption(
    f"Trained on {len(ml_df)} of {len(workouts)} logged runs (distance ≥ 0.5 km & duration ≥ 2.0 min); "
    f"sub-500m / sub-2-min intervals ({excluded_short} sessions) are retained in the dashboard "
    "but excluded from ML training due to tethered GPS & optical HR lag."
)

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

cv_mae = float(results["cv_mae"])
mae_band_low = max(40.0, pred_hr_mid - cv_mae)
mae_band_high = min(220.0, pred_hr_mid + cv_mae)

pred_zone = get_hr_zone(pred_hr_mid)
zone_low = get_hr_zone(mae_band_low)
zone_high = get_hr_zone(mae_band_high)

with sim_col2:
    st.metric("Planned Pace", f"{format_pace(target_pace)} /km")
    st.metric(
        "Predicted Avg HR",
        f"{round(pred_hr_mid)} bpm",
        delta=f"Expected: {round(mae_band_low)}–{round(mae_band_high)} bpm (±{cv_mae:.1f} MAE)",
        delta_color="off",
    )
    if low_hr != high_hr:
        st.caption(f"Cadence range ({cad_low}–{cad_high} spm): {low_hr}–{high_hr} bpm")
    if zone_low != zone_high:
        st.info(
            f"**Estimated Intensity:** {pred_zone}\n\n"
            f"±CV MAE range spans **{zone_low}** to **{zone_high}**."
        )
    else:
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

st.divider()

# --- Model Diagnostics & Error Analysis (Out-of-Fold) ---
st.subheader("🔍 Model Diagnostics & Error Analysis (Out-of-Fold)")
oof_df = results["oof_results"].copy()
color_col = "workout_type" if "workout_type" in oof_df.columns else None


def _build_residual_figure(df: pd.DataFrame, x_col: str, x_label: str) -> go.Figure:
    fig = px.scatter(
        df,
        x=x_col,
        y="residual",
        color=color_col,
        hover_data={
            "fold": True,
            "date": "|%Y-%m-%d",
            "avg_pace_min_km": ":.2f",
            "distance_km": ":.2f",
            "actual_hr": ":.1f",
            "predicted_hr": ":.1f",
            "residual": ":+.1f",
        },
        labels={
            x_col: x_label,
            "residual": "Residual: Actual − Predicted HR (bpm)",
            "workout_type": "Type",
        },
    )
    fig.add_hline(y=0, line_color="gray", line_width=1.5)
    fig.add_hline(
        y=cv_mae,
        line_dash="dash",
        line_color="#EF553B",
        annotation_text=f"+CV MAE (+{cv_mae:.1f} bpm)",
        annotation_position="top right",
    )
    fig.add_hline(
        y=-cv_mae,
        line_dash="dash",
        line_color="#EF553B",
        annotation_text=f"-CV MAE (-{cv_mae:.1f} bpm)",
        annotation_position="bottom right",
    )
    fig.update_layout(
        height=380,
        margin=dict(l=10, r=10, t=25, b=10),
        legend=dict(orientation="h", y=1.12),
    )
    return fig


res_tab1, res_tab2 = st.tabs(["Residual vs Predicted HR", "Residual over Time"])

with res_tab1:
    st.plotly_chart(
        _build_residual_figure(oof_df, "predicted_hr", "Predicted Avg HR (bpm)"),
        use_container_width=True,
    )

with res_tab2:
    st.plotly_chart(
        _build_residual_figure(oof_df, "date", "Date"),
        use_container_width=True,
    )

st.markdown("#### Top 5 Largest Out-of-Fold Errors")
top_errors = oof_df.sort_values("abs_error", ascending=False).head(5).copy()
top_errors["Date"] = pd.to_datetime(top_errors["date"]).dt.strftime("%Y-%m-%d")
top_errors["Pace"] = top_errors["avg_pace_min_km"].apply(format_pace)
top_errors["Distance (km)"] = top_errors["distance_km"].round(2)
top_errors["Actual HR (bpm)"] = top_errors["actual_hr"].round(1)
top_errors["Predicted HR (bpm)"] = top_errors["predicted_hr"].round(1)
top_errors["Residual (bpm)"] = top_errors["residual"].map(lambda v: f"{v:+.1f}")

table_cols = ["Date", "Pace", "Distance (km)"]
if "workout_type" in top_errors.columns:
    top_errors["Workout Type"] = top_errors["workout_type"]
    table_cols.append("Workout Type")
table_cols.extend(["Actual HR (bpm)", "Predicted HR (bpm)", "Residual (bpm)"])

st.dataframe(top_errors[table_cols], use_container_width=True, hide_index=True)
st.caption(
    "Residual = Actual HR − Predicted HR across 5-Fold TimeSeriesSplit test sets. "
    "The largest errors typically come from very short/slow runs, interval sessions with walking recoveries, "
    "or occasional optical HR sensor anomalies rather than linear model bias."
)
