"""
fetch_real_data.py
------------------
Downloads REAL data for a river location and writes data/flood_data.csv in the format train.py expects.

Sources (free, no API key, non-commercial use, cite them in your paper):
  * Weather / soil moisture : Open-Meteo Historical Weather API (ERA5 / ERA5-Land reanalysis)
                              https://open-meteo.com/en/docs/historical-weather-api
  * River discharge         : Open-Meteo Global Flood API (Copernicus GloFAS reanalysis, from 1984)
                              https://open-meteo.com/en/docs/flood-api

Usage example (Yamuna near Delhi, upstream point near Tajewala):
    python fetch_real_data.py --lat 28.66 --lon 77.25 --up-lat 30.07 --up-lon 77.49 \
           --start 2000-01-01 --end 2023-12-31 --name "Yamuna at Delhi"

Then:  python train.py

Notes
  * GloFAS discharge is a MODELLED river discharge (m3/s) from the nearest river cell, not a gauge reading.
    If you have official CWC / India-WRIS gauge data, put it in data/flood_data.csv yourself (README has the format);
    that is preferable for the final paper.
  * "flood" = 1 when discharge exceeds a high quantile of the station's own discharge record
    (default 0.97) or the --danger-discharge value if you know the official danger-level discharge in m3/s.
    State this definition in the paper.
  * The column river_level_m holds DISCHARGE (m3/s) here; data/data_info.json tells train.py the unit for labels.
"""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # always run relative to the project folder
import argparse
import json
import os
import time
from datetime import date

import numpy as np
import pandas as pd
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FLOOD_URL = "https://flood-api.open-meteo.com/v1/flood"
HOURLY = "precipitation,temperature_2m,relative_humidity_2m,soil_moisture_0_to_7cm"


def get_json(url, params, retries=5):
    """GET with simple exponential backoff (the free API rate-limits bursts)."""
    for k in range(retries):
        r = requests.get(url, params=params, timeout=120)
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 500, 502, 503):
            time.sleep(5 * 2 ** k)
            continue
        raise RuntimeError(f"API error {r.status_code}: {r.text[:300]}")
    raise RuntimeError("API still failing after retries")


def year_chunks(start, end, years):
    s = pd.Timestamp(start)
    e = pd.Timestamp(end)
    while s <= e:
        c_end = min(pd.Timestamp(year=s.year + years - 1, month=12, day=31), e)
        yield s.strftime("%Y-%m-%d"), c_end.strftime("%Y-%m-%d")
        s = c_end + pd.Timedelta(days=1)


def fetch_weather(lat, lon, start, end):
    frames = []
    for a, b in year_chunks(start, end, 1):
        js = get_json(ARCHIVE_URL, dict(latitude=lat, longitude=lon, start_date=a, end_date=b,
                                        hourly=HOURLY, timezone="Asia/Kolkata"))
        h = pd.DataFrame(js["hourly"])
        h["time"] = pd.to_datetime(h["time"])
        frames.append(h)
        time.sleep(1.0)
    return to_daily_weather(pd.concat(frames, ignore_index=True))


def to_daily_weather(h):
    """Hourly -> daily: rainfall = sum, the rest = mean."""
    h = h.copy()
    h["date"] = h["time"].dt.floor("D")
    g = h.groupby("date")
    daily = pd.DataFrame({
        "rainfall_mm": g["precipitation"].sum(min_count=1),
        "temperature_c": g["temperature_2m"].mean(),
        "humidity_pct": g["relative_humidity_2m"].mean(),
        "soil_moisture": g["soil_moisture_0_to_7cm"].mean(),
    }).reset_index()
    return daily


def fetch_discharge(lat, lon, start, end):
    frames = []
    for a, b in year_chunks(start, end, 5):
        js = get_json(FLOOD_URL, dict(latitude=lat, longitude=lon, start_date=a, end_date=b, daily="river_discharge"))
        frames.append(pd.DataFrame({"date": pd.to_datetime(js["daily"]["time"]),
                                    "discharge": js["daily"]["river_discharge"]}))
        time.sleep(1.0)
    return pd.concat(frames, ignore_index=True)


def assemble(weather, q_station, q_upstream, quantile=0.97, danger=None):
    d = weather.merge(q_upstream.rename(columns={"discharge": "upstream_level_m"}), on="date", how="inner")
    d = d.merge(q_station.rename(columns={"discharge": "river_level_m"}), on="date", how="inner")
    d = d.sort_values("date").reset_index(drop=True)
    # fill short gaps only; long gaps are left as NaN and dropped
    num = ["rainfall_mm", "temperature_c", "humidity_pct", "soil_moisture", "upstream_level_m", "river_level_m"]
    d[num] = d[num].interpolate(limit=3)
    before = len(d)
    d = d.dropna(subset=num).reset_index(drop=True)
    thr = float(danger) if danger is not None else float(d["river_level_m"].quantile(quantile))
    d["flood"] = (d["river_level_m"] > thr).astype(int)
    for c in num:
        d[c] = d[c].round(3)
    return d, thr, before - len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", type=float, required=True, help="station latitude")
    ap.add_argument("--lon", type=float, required=True, help="station longitude")
    ap.add_argument("--up-lat", type=float, required=True, help="upstream point latitude (same river, further up)")
    ap.add_argument("--up-lon", type=float, required=True, help="upstream point longitude")
    ap.add_argument("--start", default="2000-01-01")
    ap.add_argument("--end", default="2023-12-31")
    ap.add_argument("--name", default="River station")
    ap.add_argument("--flood-quantile", type=float, default=0.97)
    ap.add_argument("--danger-discharge", type=float, default=None, help="official danger-level discharge in m3/s, if known")
    ap.add_argument("--out", default="data/flood_data.csv")
    a = ap.parse_args()

    print("Downloading weather (ERA5) ...")
    w = fetch_weather(a.lat, a.lon, a.start, a.end)
    print("Downloading station discharge (GloFAS) ...")
    qs = fetch_discharge(a.lat, a.lon, a.start, a.end)
    print("Downloading upstream discharge (GloFAS) ...")
    qu = fetch_discharge(a.up_lat, a.up_lon, a.start, a.end)

    d, thr, dropped = assemble(w, qs, qu, a.flood_quantile, a.danger_discharge)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    d.to_csv(a.out, index=False)
    info = {"name": a.name, "source": "Open-Meteo (ERA5 weather; GloFAS river discharge)", "real_data": True,
            "unit": "m3/s", "level_label": "River discharge (m$^3$/s)", "short_unit": "m3/s",
            "danger_level": thr, "flood_definition": (f"discharge > {thr:.1f} m3/s" if a.danger_discharge is not None
                                                        else f"discharge above the {a.flood_quantile:.0%} quantile ({thr:.1f} m3/s)"),
            "station": [a.lat, a.lon], "upstream": [a.up_lat, a.up_lon], "downloaded": date.today().isoformat()}
    with open(os.path.join(os.path.dirname(a.out), "data_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"Saved {a.out}: {len(d)} days, flood days {d['flood'].sum()} ({d['flood'].mean()*100:.1f}%), "
          f"threshold {thr:.1f} m3/s, rows dropped for gaps: {dropped}")


if __name__ == "__main__":
    main()
