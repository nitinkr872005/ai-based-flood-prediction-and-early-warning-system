"""
app.py - Streamlit dashboard for the AI-based Flood Prediction & Early Warning System.
Run:  streamlit run app.py
"""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # always run relative to the project folder
import os
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from warning_system import load_model, predict_day, alert_message, latest_features, RISK_LEVELS

st.set_page_config(page_title="Flood Early Warning System", page_icon="🌊", layout="wide")
st.title("🌊 AI-Based Flood Prediction & Early Warning System")

if not os.path.exists("models/flood_model.joblib") or not os.path.exists("data/flood_data.csv"):
    st.error("Model or data not found. Open a terminal in this project folder and run:  python run_all.py --simulated  "
             "(or the real-data command in README.md), then restart the app.")
    st.stop()
bundle = load_model()
raw = pd.read_csv("data/flood_data.csv", parse_dates=["date"])
import json, os
INFO = {"level_label": "River level (m)", "short_unit": "m"}
if os.path.exists("data/data_info.json"):
    INFO.update(json.load(open("data/data_info.json")))
UNIT = INFO["short_unit"]
rmax = float(raw["river_level_m"].max()) * 1.3
umax = float(raw["upstream_level_m"].max()) * 1.3
rainmax = float(raw["rainfall_mm"].max()) * 1.2
COLORS = {"LOW": "#2e7d32", "MODERATE": "#f9a825", "HIGH": "#ef6c00", "SEVERE": "#c62828"}

tab1, tab2, tab3 = st.tabs(["Live prediction", "Historical replay", "About"])

# ---------------- Tab 1: manual what-if prediction
with tab1:
    st.subheader("Predict flood risk for the next 24 hours")
    st.caption("Enter today's observations. The previous 14 days are taken from the loaded dataset; "
               "your inputs overwrite the latest day.")
    c1, c2, c3 = st.columns(3)
    rain = c1.slider("Rainfall today (mm)", 0.0, rainmax, min(20.0, rainmax), rainmax / 300)
    river = c2.slider(INFO["level_label"].replace("$^3$", "3"), 0.0, rmax, float(raw["river_level_m"].iloc[-1]), rmax / 300)
    upstream = c3.slider("Upstream (" + UNIT + ")", 0.0, umax, float(raw["upstream_level_m"].iloc[-1]), umax / 300)
    c4, c5, c6 = st.columns(3)
    soil = c4.slider("Soil moisture (0-1)", 0.0, 1.0, float(raw["soil_moisture"].iloc[-1]), 0.01)
    temp = c5.slider("Temperature (°C)", 0.0, 50.0, float(raw["temperature_c"].iloc[-1]), 0.5)
    hum = c6.slider("Humidity (%)", 0.0, 100.0, float(raw["humidity_pct"].iloc[-1]), 1.0)

    hist = raw.tail(30).copy()
    hist.loc[hist.index[-1], ["rainfall_mm", "river_level_m", "upstream_level_m", "soil_moisture",
                              "temperature_c", "humidity_pct"]] = [rain, river, upstream, soil, temp, hum]
    res = predict_day(bundle, hist)
    color = COLORS[res["risk"]]
    st.markdown(f"<div style='padding:16px;border-radius:8px;background:{color};color:white;font-size:22px'>"
                f"Risk: <b>{res['risk']}</b> &nbsp;|&nbsp; Flood probability: <b>{res['probability']*100:.0f}%</b></div>",
                unsafe_allow_html=True)
    st.write(res["advice"])
    st.code(alert_message(res, "Study area"), language="text")

# ---------------- Tab 2: replay of historical data
with tab2:
    st.subheader("Replay a historical period")
    years = sorted(raw["date"].dt.year.unique())
    y = st.selectbox("Year", years, index=len(years) - 1)
    yr = raw[raw["date"].dt.year == y].reset_index(drop=True)
    full = raw[raw["date"].dt.year <= y].reset_index(drop=True)
    d_all, X_all = latest_features(raw, bundle["features"])
    mask = (d_all["date"].dt.year == y).values
    Xy = X_all[mask].fillna(0)
    yr["flood_probability"] = bundle["model"].predict_proba(Xy)[:, 1]
    fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
    ax[0].plot(yr["date"], yr["river_level_m"], color="#264653"); ax[0].axhline(bundle["danger_level"], color="r", ls=":")
    ax[0].set_ylabel(INFO["level_label"])
    ax[1].fill_between(yr["date"], yr["flood_probability"], color="#e76f51", alpha=0.7)
    ax[1].axhline(bundle["threshold"], color="k", ls="--", lw=0.8); ax[1].set_ylabel("P(flood next day)"); ax[1].set_ylim(0, 1)
    fig.autofmt_xdate(); fig.tight_layout()
    st.pyplot(fig)

# ---------------- Tab 3: about
with tab3:
    st.markdown(f"""
**Model in use:** {bundle['model_name']}  |  **Alert threshold:** {bundle['threshold']:.2f}  |  **Flood threshold:** {bundle['danger_level']:.2f} {UNIT}

**Risk levels:** """ + ", ".join(f"{lvl} (< {int(ub*100) if ub<=1 else 100}%)" for ub, lvl, _ in RISK_LEVELS) + """

This is an academic prototype. It must not be used as the sole basis for real evacuation decisions.
""")
