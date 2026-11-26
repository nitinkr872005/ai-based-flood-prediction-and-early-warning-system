"""
generate_data.py
----------------
Creates a SIMULATED daily hydro-meteorological dataset for one river basin
(2000-01-01 to 2023-12-31) so the whole pipeline runs end-to-end offline.

IMPORTANT: this is simulated data, NOT real observations. For your final
submission, replace data/flood_data.csv with real data (IMD rainfall, CWC /
India-WRIS river gauge, etc.) keeping the same column names, then re-run
train.py. See README.md for the column list.
"""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # always run relative to the project folder
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

dates = pd.date_range("2000-01-01", "2023-12-31", freq="D")
n = len(dates)
doy = dates.dayofyear.values

# --- Monsoon seasonality (peak around day ~200, i.e. mid-July) ---
season = np.exp(-((doy - 205) ** 2) / (2 * 40 ** 2))          # 0..1
rain_prob = 0.08 + 0.60 * season
rain_event = rng.random(n) < rain_prob
rain_amount = rng.gamma(shape=1.2, scale=8 + 22 * season)      # mm
rainfall = np.where(rain_event, rain_amount, 0.0)

# Occasional extreme storms in monsoon
extreme = (rng.random(n) < 0.012 * (0.2 + season)) & (season > 0.25)
rainfall = rainfall + extreme * rng.gamma(4, 25, n)
rainfall = np.round(rainfall, 1)

temperature = 25 + 9 * np.sin(2 * np.pi * (doy - 110) / 365) + rng.normal(0, 1.5, n)
humidity = np.clip(45 + 40 * season + rng.normal(0, 6, n) - 0.4 * (temperature - 25), 20, 100)

# --- Simple conceptual hydrology: soil store + river response ---
soil = np.zeros(n)
river = np.zeros(n)
upstream = np.zeros(n)
s, r, u = 0.35, 2.0, 2.0
for t in range(n):
    s = s * 0.93 + 0.0025 * rainfall[t] - 0.0006 * max(temperature[t] - 20, 0)
    s = float(np.clip(s, 0.05, 1.0))
    runoff = rainfall[t] * (0.05 + 0.85 * s ** 2)
    u = 0.80 * u + 0.020 * runoff + 0.35 + rng.normal(0, 0.05)        # upstream gauge
    r = 0.78 * r + 0.010 * runoff + 0.22 * u + 0.15 + rng.normal(0, 0.05)
    soil[t], river[t], upstream[t] = s, r, u

river = np.round(river, 2)
upstream = np.round(upstream, 2)
soil = np.round(soil, 3)

df = pd.DataFrame({
    "date": dates,
    "rainfall_mm": rainfall,
    "temperature_c": np.round(temperature, 1),
    "humidity_pct": np.round(humidity, 1),
    "soil_moisture": soil,
    "upstream_level_m": upstream,
    "river_level_m": river,
})

# Danger level = 96th percentile of river level (flood if river exceeds it)
DANGER_LEVEL = float(np.percentile(river, 96))
df["flood"] = (df["river_level_m"] > DANGER_LEVEL).astype(int)

import os
if os.path.exists("data/data_info.json"):
    os.remove("data/data_info.json")  # simulated data: no real-data metadata
df.to_csv("data/flood_data.csv", index=False)
print(f"Saved data/flood_data.csv  rows={len(df)}  danger_level={DANGER_LEVEL:.2f} m  "
      f"flood_days={df['flood'].sum()} ({df['flood'].mean()*100:.1f}%)")
