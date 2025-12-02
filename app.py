import streamlit as st
import pandas as pd
import numpy as np
import requests

# Replace with your real HF Space URL (no trailing slash)
API_BASE = "https://mohitpande10-trail-wind-turbine.hf.space"

st.title("Wind Turbine Gearbox Failure Prediction App")
st.write(
    "This app sends SCADA measurements to a backend API and predicts whether the turbine "
    "is **Healthy** or likely to experience a **Gearbox Failure Soon**."
)

# ========== Single Turbine Prediction ==========
st.header("Single Turbine Prediction")

col1, col2 = st.columns(2)

with col1:
    wind_speed = st.number_input("Wind Speed (m/s)", min_value=0.0, max_value=40.0, value=8.0)
    active_power = st.number_input("Active Power (kW)", min_value=0.0, max_value=4000.0, value=500.0)
    theoretical_power_curve = st.number_input(
        "Theoretical Power (kW)", min_value=0.0, max_value=4000.0, value=800.0
    )
    wind_direction = st.number_input("Wind Direction (°)", min_value=0.0, max_value=360.0, value=270.0)

with col2:
    hour = st.number_input("Hour of Day (0-23)", min_value=0, max_value=23, value=12)
    month = st.number_input("Month (1-12)", min_value=1, max_value=12, value=1)
    dayofweek = st.number_input("Day of Week (0=Mon,6=Sun)", min_value=0, max_value=6, value=0)

# Compute same engineered features as training
theta_rad = np.deg2rad(wind_direction)
wind_dir_sin = float(np.sin(theta_rad))
wind_dir_cos = float(np.cos(theta_rad))

eps = 1e-3
power_ratio = float(active_power / (theoretical_power_curve + eps))

if st.button("Predict for Single Turbine"):
    payload = {
        "wind_speed": float(wind_speed),
        "active_power": float(active_power),
        "theoretical_power_curve": float(theoretical_power_curve),
        "power_ratio": power_ratio,
        "wind_dir_sin": wind_dir_sin,
        "wind_dir_cos": wind_dir_cos,
        "hour": int(hour),
        "month": int(month),
        "dayofweek": int(dayofweek)
    }

    try:
        resp = requests.post(f"{API_BASE}/v1/turbine", json=payload, timeout=10)
        if resp.status_code == 200:
            result = resp.json()
            st.success(f"Prediction: {result['label']} (class={result['prediction']})")
        else:
            st.error(f"API error: status code {resp.status_code}")
    except Exception as e:
        st.error(f"Request failed: {e}")

# ========== Batch Prediction from CSV ==========
st.header("Batch Prediction from CSV")

st.write(
    "Upload a CSV file with the same columns as the training data:\n"
    "`wind_speed, active_power, theoretical_power_curve, power_ratio, "
    "wind_dir_sin, wind_dir_cos, hour, month, dayofweek`."
)

batch_file = st.file_uploader("Upload SCADA batch CSV", type=["csv"])

if batch_file is not None and st.button("Predict for Batch File"):
    try:
        files = {"file": ("batch.csv", batch_file.getvalue(), "text/csv")}
        resp = requests.post(f"{API_BASE}/v1/turbine_batch", files=files, timeout=30)

        if resp.status_code == 200:
            data = resp.json()
            df_out = pd.DataFrame(data)
            st.write("Batch predictions:")
            st.dataframe(df_out)

            # Optional: allow download of results
            csv_out = df_out.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Predictions CSV",
                data=csv_out,
                file_name="wind_turbine_predictions.csv",
                mime="text/csv"
            )
        else:
            st.error(f"API error: status code {resp.status_code}")
    except Exception as e:
        st.error(f"Request failed: {e}")
