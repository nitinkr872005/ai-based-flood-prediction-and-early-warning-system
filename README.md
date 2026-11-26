# AI-Based Flood Prediction and Early Warning System

Final-year B.Tech project. Predicts the probability of a flood in the next 24 hours (and 2-3 days) from rainfall,
soil moisture, weather and river-flow data, forecasts next-day river flow, and converts predictions into four-level
risk alerts shown in a Streamlit dashboard. The research paper is generated from the results automatically.

## One-command run
```
pip install -r requirements.txt

# A) simulated demo data (works offline)
python run_all.py --simulated

# B) REAL data (needs internet) - example: Yamuna at Delhi, upstream point near Tajewala
python run_all.py --lat 28.66 --lon 77.25 --up-lat 30.07 --up-lon 77.49 --name "Yamuna at Delhi"

streamlit run app.py          # dashboard
```
`run_all.py` downloads/generates data, trains and compares all models, draws all figures and rebuilds
`Flood_Prediction_Research_Paper.docx` (numbers, tables, figures and the wording of the results all come from your run).

## USE REAL DATA FOR YOUR SUBMISSION
The delivered files were produced on SIMULATED data (the sandbox they were built in had no access to IMD/CWC/Copernicus).
The real-data path (`fetch_real_data.py`) was tested only against mocked API responses, not the live servers, so
check its first run (rows downloaded, flood-day percentage). It uses:
* ERA5 weather and soil moisture via the Open-Meteo Historical Weather API
* GloFAS-ERA5 river discharge via the Open-Meteo Flood API (MODELLED discharge from the nearest river cell, not a gauge)

Choose the station point and an upstream point on the SAME river. By default a flood day is a day when discharge exceeds
the 97th percentile of the record; if you know the official danger-level discharge use `--danger-discharge`.
If you have official CWC / India-WRIS gauge data, it is better: build `data/flood_data.csv` yourself with the columns below
(optionally add `data/data_info.json` with `short_unit` and `level_label`), then run `python train.py`,
`python make_architecture.py`, `python build_paper.py`.

| column | meaning |
|---|---|
| date | daily date (YYYY-MM-DD) |
| rainfall_mm | daily rainfall |
| temperature_c | mean temperature |
| humidity_pct | relative humidity |
| soil_moisture | soil moisture index |
| upstream_level_m | upstream gauge level / discharge |
| river_level_m | river gauge level / discharge at the station |
| flood | 1 if flood day (above danger level), else 0 |

## Files
```
run_all.py             runs everything
generate_data.py       simulated demo dataset
fetch_real_data.py     real data download (ERA5 + GloFAS via Open-Meteo)
train.py               features, 6 classifiers + persistence baseline, regressors, lead-time and onset studies,
                       block-bootstrap confidence intervals, figures, saves best deployable model
warning_system.py      probability -> risk level -> alert text
app.py                 Streamlit dashboard
make_architecture.py   system architecture figure
build_paper.py         builds the Word paper from outputs/
outputs/               metrics (CSV/JSON) and figures
```

## Method summary
* 24 features: current readings, rainfall lags and 3/7/14-day totals, flow lags and daily change, soil moisture, seasonality
* Chronological split: first 62.5% train, next 12.5% validation, last 25% test (no shuffling)
* Classifiers: Logistic Regression, Random Forest, Gradient Boosting, XGBoost, MLP, LSTM (14-day sequences); persistence baseline
* Alert threshold chosen on validation data by maximising F2 (recall-weighted)
* 95% block-bootstrap CIs (30-day blocks) for F1 and for the F1 difference against persistence
* The dashboard uses the best tabular model (the LSTM is evaluated and reported but not deployed)

## Troubleshooting
* `FileNotFoundError ... flood_model.joblib`: the model has not been trained yet. Run `python run_all.py --simulated` (or the real-data command) once, then `streamlit run app.py`. All scripts now find the project folder themselves, so they work from any terminal location.
* The LSTM needs TensorFlow, which may not support the newest Python versions (e.g. 3.13/3.14). If it is missing, `train.py` skips the LSTM and the paper text adapts; to include it, create a Python 3.11 or 3.12 environment (`conda create -n flood python=3.12`).
* On a Mac, XGBoost may need `brew install libomp`.

## Before you submit
* Fill the yellow placeholders in the paper (author names, guide) and add 5-10 papers you actually read to Related Work.
* Verify all references. Mosavi 2018, Kratzert 2018, Saito 2015 and Harrigan 2020 were checked against the publishers' pages;
  Breiman 2001, Friedman 2001, Chen & Guestrin 2016, Hochreiter 1997, Hersbach 2020 and Pedregosa 2011 are standard citations
  but were not individually looked up.
* Be ready to explain the persistence baseline and the confidence intervals; they are the honest core of the evaluation.
