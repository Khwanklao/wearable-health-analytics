# Wearable Health & Running Analytics

An interactive Data Analytics & Machine Learning dashboard analyzing **266 real running workouts** exported from a **HUAWEI Band 10** (April 2025 – December 2026), built with Python, scikit-learn, Plotly, and Streamlit.

> **Live App:** [https://wearablehealthanalytics-kh.streamlit.app/](https://wearablehealthanalytics-kh.streamlit.app/)

## Key Features
* **Training Load & Readiness Modeling:** Computes Banister's TRIMP, Chronic Training Load (Fitness / CTL), Acute Training Load (Fatigue / ATL), and a daily Readiness Score (0–100) from heart rate and duration data.
* **Running Performance Analytics:** Interactive visualization of Pace vs. Heart Rate, Aerobic Efficiency Factor, Cadence, and Cardiac Drift across workout types.
* **ML Heart Rate Predictor & What-If Simulator:** Ridge Regression pipeline (`StandardScaler` + `Ridge`) validated with 5-Fold `TimeSeriesSplit` using leakage-free lagged fatigue features (`shift(1)`) to predict average heart rate and HR Zone for planned workouts.

## Tech Stack
* **Data & Analytics:** Python, Pandas, NumPy, PyArrow (Parquet)
* **Machine Learning:** scikit-learn (`Pipeline`, `Ridge`, `TimeSeriesSplit`)
* **Visualization & Web App:** Plotly, Streamlit

## Project Structure
```text
wearable-health-analytics/
├── app/
│   ├── Home.py                             # Executive overview & Training Load dashboard
│   └── pages/
│       └── 1_ML_Performance_Predictor.py   # ML model diagnostics & What-If simulator
├── data/
│   ├── raw/                                # Excluded from Git for privacy (.gitignore)
│   └── processed/                          # Anonymized Parquet dataset
├── src/
│   ├── generate_mock_data.py               # Synthetic data generator for pipeline testing
│   ├── parse_huawei.py                     # Real HUAWEI Health JSON parser (GPS-excluded)
│   ├── metrics.py                          # TRIMP, CTL/ATL, Readiness, Efficiency Factor
│   └── model.py                            # Leakage-free ML training & inference pipeline
├── requirements.txt
└── README.md
```

## Run Locally
```bash
git clone https://github.com/Khwanklao/wearable-health-analytics.git
cd wearable-health-analytics
pip install -r requirements.txt
streamlit run app/Home.py
```

