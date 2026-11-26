"""
warning_system.py
-----------------
Early-warning layer: turns model probabilities into risk levels and alert messages.
Used by app.py (dashboard) and can be run directly:  python warning_system.py
"""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # always run relative to the project folder
import joblib
import numpy as np
import pandas as pd

RISK_LEVELS = [  # (upper probability bound, level, advice)
    (0.20, "LOW", "No action needed. Continue routine monitoring."),
    (0.50, "MODERATE", "Stay alert. Monitor river levels and weather updates."),
    (0.80, "HIGH", "Prepare: secure belongings, review evacuation routes, inform local authorities."),
    (1.01, "SEVERE", "Flood very likely. Evacuate low-lying areas and follow official instructions."),
]


def risk_from_probability(p: float):
    for ub, level, advice in RISK_LEVELS:
        if p < ub:
            return level, advice
    return RISK_LEVELS[-1][1], RISK_LEVELS[-1][2]


def load_model(path="models/flood_model.joblib"):
    return joblib.load(path)


def latest_features(df: pd.DataFrame, feature_names):
    """Rebuild engineered features from a raw dataframe and return the last row."""
    d = df.copy().sort_values("date").reset_index(drop=True)
    for k in (1, 2, 3, 5):
        d[f"rain_lag{k}"] = d["rainfall_mm"].shift(k)
    for w in (3, 7, 14):
        d[f"rain_sum{w}"] = d["rainfall_mm"].rolling(w).sum()
    for k in (1, 2, 3):
        d[f"river_lag{k}"] = d["river_level_m"].shift(k)
        d[f"upstream_lag{k}"] = d["upstream_level_m"].shift(k)
    d["river_change1"] = d["river_level_m"] - d["river_lag1"]
    d["upstream_change1"] = d["upstream_level_m"] - d["upstream_lag1"]
    d["soil_lag1"] = d["soil_moisture"].shift(1)
    d["doy_sin"] = np.sin(2 * np.pi * d["date"].dt.dayofyear / 365.25)
    d["doy_cos"] = np.cos(2 * np.pi * d["date"].dt.dayofyear / 365.25)
    return d, d[feature_names]


def predict_day(bundle, df: pd.DataFrame, row_index: int = -1):
    """Flood probability for the day AFTER the observation at row_index."""
    d, X = latest_features(df, bundle["features"])
    x = X.iloc[[row_index]]
    p = float(bundle["model"].predict_proba(x)[:, 1][0])
    level, advice = risk_from_probability(p)
    return {"date": d["date"].iloc[row_index], "probability": p, "risk": level, "advice": advice,
            "flood_alert": p >= bundle["threshold"]}


def alert_message(result, location="Study area"):
    return (f"[FLOOD EARLY WARNING] {location}\n"
            f"Date of observation: {result['date']:%d %b %Y}\n"
            f"Flood probability (next 24 h): {result['probability']*100:.0f}%\n"
            f"Risk level: {result['risk']}\n"
            f"Advice: {result['advice']}")


if __name__ == "__main__":
    bundle = load_model()
    raw = pd.read_csv("data/flood_data.csv", parse_dates=["date"])
    res = predict_day(bundle, raw)
    print(alert_message(res))
