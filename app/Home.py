import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ให้ import ไฟล์จากโฟลเดอร์ src ได้แน่นอนทั้งในเครื่องและบน Streamlit Cloud
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.metrics import compute_training_load, format_pace

st.set_page_config(
    page_title="Wearable Health & Running Analytics",
    page_icon="🏃",
    layout="wide",
)

DATA_PATH = ROOT_DIR / "data" / "processed" / "workouts_summary.parquet"


@st.cache_data
def load_data():
    raw_df = pd.read_parquet(DATA_PATH)
    return compute_training_load(raw_df)


workouts, daily = load_data()

st.title("🏃 Wearable Health & Running Analytics")
st.caption("Personal Running Performance & Training Load Dashboard (HUAWEI Band 10)")

# --- Sidebar Filter ---
st.sidebar.header("Filters")
selected_types = st.sidebar.multiselect(
    "Workout Type",
    options=sorted(workouts["workout_type"].unique()),
    default=sorted(workouts["workout_type"].unique()),
)
filtered_workouts = workouts[workouts["workout_type"].isin(selected_types)]

# --- KPI Cards (เทียบ 7 วันล่าสุด กับ 7 วันก่อนหน้า) ---
latest_date = daily["date"].max()
last_7d = workouts[workouts["date"] > latest_date - pd.Timedelta(days=7)]
prev_7d = workouts[
    (workouts["date"] <= latest_date - pd.Timedelta(days=7))
    & (workouts["date"] > latest_date - pd.Timedelta(days=14))
]

dist_now = last_7d["distance_km"].sum()
dist_prev = prev_7d["distance_km"].sum()

pace_now = last_7d["avg_pace_min_km"].mean() if not last_7d.empty else 0.0
pace_prev = prev_7d["avg_pace_min_km"].mean() if not prev_7d.empty else pace_now

hr_now = last_7d["avg_hr"].mean() if not last_7d.empty else 0.0
hr_prev = prev_7d["avg_hr"].mean() if not prev_7d.empty else hr_now

latest_readiness = int(daily.iloc[-1]["readiness_score"])
readiness_label = (
    "Peak" if latest_readiness >= 80 else "Optimal" if latest_readiness >= 60 else "Fatigued"
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Last 7d Distance", f"{dist_now:.1f} km", f"{dist_now - dist_prev:+.1f} km")
col2.metric(
    "Last 7d Avg Pace",
    f"{format_pace(pace_now)} /km" if pace_now else "-",
    f"{(pace_now - pace_prev) * 60:+.0f} sec/km" if pace_now else None,
    delta_color="inverse",
)
col3.metric(
    "Last 7d Avg HR",
    f"{hr_now:.0f} bpm" if hr_now else "-",
    f"{hr_now - hr_prev:+.0f} bpm" if hr_now else None,
    delta_color="inverse",
)
col4.metric("Readiness Score", f"{latest_readiness} / 100", readiness_label)

st.divider()

# --- Chart 1: Fitness vs Fatigue (Training Load) ---
left_col, right_col = st.columns(2)

with left_col:
    st.subheader("Training Load: Fitness (CTL) vs Fatigue (ATL)")
    fig_load = go.Figure()
    fig_load.add_trace(
        go.Bar(
            x=daily["date"],
            y=daily["trimp"],
            name="Daily TRIMP",
            marker_color="rgba(150, 150, 150, 0.3)",
        )
    )
    fig_load.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["fitness_ctl"],
            name="Fitness (CTL)",
            line=dict(color="#00CC96", width=2.5),
        )
    )
    fig_load.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["fatigue_atl"],
            name="Fatigue (ATL)",
            line=dict(color="#EF553B", width=2),
        )
    )
    fig_load.update_layout(
        height=380,
        margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", y=1.12),
        yaxis_title="Training Load (TRIMP)",
    )
    st.plotly_chart(fig_load, use_container_width=True)

# --- Chart 2: Pace vs Heart Rate ---
with right_col:
    st.subheader("Running Performance: Pace vs Avg Heart Rate")
    fig_perf = px.scatter(
        filtered_workouts,
        x="avg_pace_min_km",
        y="avg_hr",
        color="workout_type",
        size="distance_km",
        hover_data=["date", "distance_km", "cadence_spm", "cardiac_drift_pct"],
        labels={
            "avg_pace_min_km": "Avg Pace (min/km)",
            "avg_hr": "Avg Heart Rate (bpm)",
            "workout_type": "Type",
        },
    )
    # กลับแกน X ให้วิ่งเร็ว (Pace น้อย) อยู่ทางขวา ดูเข้าใจง่ายขึ้น
    fig_perf.update_xaxes(autorange="reversed")
    fig_perf.update_layout(
        height=380,
        margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", y=1.12),
    )
    st.plotly_chart(fig_perf, use_container_width=True)

# --- Recent Workouts Table ---
st.subheader("Recent Workouts")
display_df = filtered_workouts.sort_values("date", ascending=False).head(10).copy()
display_df["date"] = display_df["date"].dt.strftime("%Y-%m-%d")
display_df["pace"] = display_df["avg_pace_min_km"].apply(format_pace)
st.dataframe(
    display_df[
        [
            "date",
            "workout_type",
            "distance_km",
            "duration_min",
            "pace",
            "avg_hr",
            "cadence_spm",
            "cardiac_drift_pct",
            "trimp",
        ]
    ],
    use_container_width=True,
    hide_index=True,
)
