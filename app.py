import json
from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px
from src.pipeline import clean_dataset, train_lstm, predict_latest

st.set_page_config(page_title="Industrial AI Predictive Maintenance", page_icon="🏭", layout="wide")
st.title("Industrial AI Predictive Maintenance")
st.caption("CSV cleaning • LSTM-based Remaining Useful Life prediction • Machine health monitoring")

uploaded = st.file_uploader("Upload your Kaggle predictive-maintenance CSV", type=["csv"])
if uploaded is None:
    st.info("Upload the original CSV to begin. For supervised RUL training, it must include the rul_hours target column.")
    st.stop()
try:
    raw = pd.read_csv(uploaded)
    clean, report = clean_dataset(raw)
except Exception as e:
    st.error(f"Could not process this CSV: {e}")
    st.stop()

st.subheader("1. Dataset overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Uploaded rows", f"{report['input_rows']:,}")
c2.metric("Clean rows", f"{report['output_rows']:,}")
c3.metric("Columns", report["output_columns"])
c4.metric("Missing cells after cleaning", report["missing_cells_after_cleaning"])
st.dataframe(clean.head(20), use_container_width=True)
st.download_button("⬇ Download cleaned CSV", clean.to_csv(index=False).encode("utf-8"),
                   "cleaned_predictive_maintenance.csv", "text/csv")

with st.expander("Cleaning report"):
    st.json(report)

st.subheader("2. Sensor analysis")
available_sensors = [c for c in ["vibration_rms", "temperature_motor", "current_phase_avg", "pressure_level", "rpm"] if c in clean.columns]
if available_sensors:
    chosen = st.selectbox("Choose a sensor", available_sensors)
    plot_df = clean.copy()
    if "timestamp" in plot_df.columns:
        fig = px.line(plot_df, x="timestamp", y=chosen, color="machine_id" if "machine_id" in plot_df else None,
                      title=f"{chosen} over time")
    else:
        fig = px.histogram(plot_df, x=chosen, title=f"Distribution of {chosen}")
    st.plotly_chart(fig, use_container_width=True)

st.subheader("3. LSTM model training")
if "rul_hours" not in clean.columns:
    st.warning("This CSV does not contain 'rul_hours'. You can clean and download it, but supervised LSTM RUL training cannot run without genuine RUL labels.")
    st.write("Your described Kaggle dataset includes rul_hours, but make sure you upload the full 15-column dataset rather than a sensor-only selected-columns export.")
    st.stop()

window = st.number_input("Sequence window (readings per machine)", min_value=3, max_value=100, value=12)
epochs = st.number_input("Training epochs", min_value=5, max_value=200, value=35)
if st.button("Train LSTM model", type="primary"):
    with st.spinner("Training LSTM model..."):
        try:
            metrics, history, results = train_lstm(clean, window=int(window), epochs=int(epochs))
            st.session_state["metrics"] = metrics
            st.session_state["history"] = history
            st.session_state["results"] = results
            st.success("Training completed. Model and scaler saved in the models/ folder.")
        except Exception as e:
            st.error(f"Training could not complete: {e}")

if "metrics" in st.session_state:
    st.subheader("4. Model evaluation")
    metrics = st.session_state["metrics"]
    a, b, c = st.columns(3)
    a.metric("MAE (hours)", f"{metrics['MAE_hours']:.2f}")
    b.metric("RMSE (hours)", f"{metrics['RMSE_hours']:.2f}")
    c.metric("R²", "N/A" if metrics["R2"] is None else f"{metrics['R2']:.3f}")
    st.caption(f"Training sequences: {metrics['train_sequences']} | Test sequences: {metrics['test_sequences']}")
    hist = pd.DataFrame(st.session_state["history"])
    if "loss" in hist:
        hist["epoch"] = hist.index + 1
        st.plotly_chart(px.line(hist, x="epoch", y=[c for c in ["loss", "val_loss"] if c in hist],
                                title="LSTM training and validation loss"), use_container_width=True)
    results = st.session_state["results"]
    st.plotly_chart(px.scatter(results, x="actual_rul_hours", y="predicted_rul_hours",
                               title="Actual vs predicted RUL"), use_container_width=True)
    st.dataframe(results.head(100), use_container_width=True)

st.subheader("5. Machine-wise latest RUL prediction")
if Path("models/lstm_rul.keras").exists():
    if st.button("Predict latest RUL for each machine"):
        try:
            latest = predict_latest(clean, window=int(window))
            st.dataframe(latest, use_container_width=True)
            if not latest.empty:
                latest["health_status"] = latest["predicted_rul_hours"].apply(
                    lambda x: "CRITICAL" if x <= 24 else ("WARNING" if x <= 72 else "NORMAL"))
                st.plotly_chart(px.bar(latest, x="machine_id", y="predicted_rul_hours",
                                       color="health_status", title="Predicted RUL by machine"), use_container_width=True)
        except Exception as e:
            st.error(f"Prediction failed: {e}")
