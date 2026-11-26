"""
train.py
--------
End-to-end pipeline for AI-based flood prediction:
  1. Load data/flood_data.csv
  2. Feature engineering (lags, rolling rainfall, seasonality)
  3. Chronological train / validation / test split (no shuffling -> no leakage)
  4. Train & compare classifiers (flood tomorrow? yes/no) + river-level regressors
  5. Lead-time study (1, 2, 3 days ahead)
  6. Save metrics, figures and the best model for the dashboard (app.py)

Run:  python train.py
"""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # always run relative to the project folder
import json
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, fbeta_score,
                             roc_auc_score, average_precision_score, confusion_matrix, roc_curve,
                             precision_recall_curve, mean_squared_error, mean_absolute_error, r2_score)
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")
SEED = 42
FIG = "outputs/figures"

# ------------------------------------------------------------------ data
df = pd.read_csv("data/flood_data.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
import os
INFO = {"level_label": "River level (m)", "short_unit": "m", "real_data": False, "name": "simulated basin"}
if os.path.exists("data/data_info.json"):
    INFO.update(json.load(open("data/data_info.json")))
UNIT = INFO["short_unit"]
DANGER_LEVEL = float(df.loc[df["flood"] == 1, "river_level_m"].min())  # lowest level labelled as flood


def build_features(d):
    d = d.copy()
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
    return d


feat_df = build_features(df)
FEATURES = [c for c in feat_df.columns if c not in ("date", "flood")]
FEATURES = [c for c in FEATURES]  # includes today's measurements + engineered features


def make_split(lead):
    d = feat_df.copy()
    d["target_flood"] = d["flood"].shift(-lead)
    d["target_level"] = d["river_level_m"].shift(-lead)
    d = d.dropna().reset_index(drop=True)
    n = len(d)
    c1, c2 = d["date"].iloc[int(0.625 * n)], d["date"].iloc[int(0.75 * n)]
    tr = d[d["date"] < c1]
    va = d[(d["date"] >= c1) & (d["date"] < c2)]
    te = d[d["date"] >= c2]
    return d, tr, va, te


def best_threshold(y, p):
    """Pick the probability threshold on the validation set that maximises F2 (favours recall)."""
    ts = np.linspace(0.05, 0.95, 91)
    scores = [fbeta_score(y, (p >= t).astype(int), beta=2, zero_division=0) for t in ts]
    return float(ts[int(np.argmax(scores))])


def classifiers(pos_weight):
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
                                 scale_pos_weight=pos_weight, eval_metric="logloss", random_state=SEED, n_jobs=1),
        "MLP (Neural Net)": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=True, random_state=SEED)),
    }


def evaluate(y, p, thr):
    yhat = (p >= thr).astype(int)
    return {
        "threshold": round(thr, 2),
        "accuracy": accuracy_score(y, yhat),
        "precision": precision_score(y, yhat, zero_division=0),
        "recall": recall_score(y, yhat, zero_division=0),
        "f1": f1_score(y, yhat, zero_division=0),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
    }


SEQ_COLS = ["rainfall_mm", "temperature_c", "humidity_pct", "soil_moisture", "upstream_level_m", "river_level_m"]
SEQ_LEN = 14


def lstm_probs(lead, tr, va, te):
    """LSTM on the last 14 days of raw observations -> P(flood at t+lead). Returns (val_probs, test_probs)."""
    try:
        import os
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import tensorflow as tf
    except Exception:
        print("TensorFlow not installed: skipping LSTM")
        return None
    tf.keras.utils.set_random_seed(SEED)
    arr = df[SEQ_COLS].values.astype("float32")
    train_mask = (df["date"] <= tr["date"].max()).values
    mu, sd = arr[train_mask].mean(0), arr[train_mask].std(0) + 1e-6
    z = (arr - mu) / sd
    pos = pd.Series(np.arange(len(df)), index=df["date"])

    def windows(part):
        idx = pos.loc[part["date"]].values
        return np.stack([z[i - SEQ_LEN + 1: i + 1] for i in idx])

    Xtr, Xva, Xte = windows(tr), windows(va), windows(te)
    ytr = tr["target_flood"].values.astype("float32")
    yva = va["target_flood"].values.astype("float32")
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(SEQ_LEN, len(SEQ_COLS))),
        tf.keras.layers.LSTM(32),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy")
    cw = {0: 1.0, 1: float(min((ytr == 0).sum() / max((ytr == 1).sum(), 1), 20))}
    model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=40, batch_size=64, class_weight=cw, verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True)])
    return model.predict(Xva, verbose=0).ravel(), model.predict(Xte, verbose=0).ravel()


def run_lead(lead, save_artifacts=False):
    d, tr, va, te = make_split(lead)
    Xtr, ytr = tr[FEATURES], tr["target_flood"].astype(int)
    Xva, yva = va[FEATURES], va["target_flood"].astype(int)
    Xte, yte = te[FEATURES], te["target_flood"].astype(int)
    pos_weight = (ytr == 0).sum() / max((ytr == 1).sum(), 1)

    results, probs, fitted = {}, {}, {}
    for name, model in classifiers(pos_weight).items():
        model.fit(Xtr, ytr)
        thr = best_threshold(yva, model.predict_proba(Xva)[:, 1])
        p = model.predict_proba(Xte)[:, 1]
        results[name] = evaluate(yte, p, thr)
        probs[name], fitted[name] = p, (model, thr)

    lp = lstm_probs(lead, tr, va, te)
    if lp is not None:
        thr = best_threshold(yva, lp[0])
        results["LSTM"] = evaluate(yte, lp[1], thr)
        probs["LSTM"], fitted["LSTM"] = lp[1], (None, thr)

    # Persistence baseline: "tomorrow floods if today's level is above danger level"
    pers = (te["river_level_m"] > DANGER_LEVEL).astype(int).values
    results["Persistence baseline"] = {
        "threshold": None, "accuracy": accuracy_score(yte, pers), "precision": precision_score(yte, pers, zero_division=0),
        "recall": recall_score(yte, pers, zero_division=0), "f1": f1_score(yte, pers, zero_division=0),
        "roc_auc": roc_auc_score(yte, te["river_level_m"]), "pr_auc": average_precision_score(yte, te["river_level_m"]),
    }
    # Onset analysis: only days that are NOT already in flood today (persistence cannot predict these)
    mask = (te["river_level_m"] <= DANGER_LEVEL).values
    yo = yte.values[mask]
    onset = {"n_days": int(mask.sum()), "n_onsets": int(yo.sum())}
    onset_res = {}
    if yo.sum() > 0:
        for name in probs:
            thr = fitted[name][1]
            po = probs[name][mask]
            yh = (po >= thr).astype(int)
            onset_res[name] = {"precision": precision_score(yo, yh, zero_division=0), "recall": recall_score(yo, yh, zero_division=0),
                               "f1": f1_score(yo, yh, zero_division=0), "roc_auc": roc_auc_score(yo, po), "pr_auc": average_precision_score(yo, po)}
        onset_res["Persistence baseline"] = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "roc_auc": 0.5, "pr_auc": float(yo.mean())}
    info = dict(n_train=len(tr), n_val=len(va), n_test=len(te), onset=onset, onset_results=onset_res,
                flood_rate_train=float(ytr.mean()), flood_rate_test=float(yte.mean()),
                flood_days_test=int(yte.sum()))
    if save_artifacts:
        return results, probs, fitted, (d, tr, va, te), info
    return results, info


# ------------------------------------------------------------------ main run (lead = 1 day)
print("Training classifiers (1-day lead)...")
res1, probs1, fitted1, (d1, tr1, va1, te1), info1 = run_lead(1, save_artifacts=True)

# ---- Block-bootstrap 95% confidence intervals (30-day blocks keep autocorrelation)
def block_bootstrap(y, preds, n_boot=500, block=30, seed=0):
    rng = np.random.default_rng(seed)
    N = len(y)
    nb = int(np.ceil(N / block))
    out = {k: [] for k in preds}
    diff = {k: [] for k in preds}
    for _ in range(n_boot):
        starts = rng.integers(0, N - block, nb)
        idx = np.concatenate([np.arange(a, a + block) for a in starts])[:N]
        if y[idx].sum() == 0:
            continue
        f_pers = f1_score(y[idx], preds["Persistence baseline"][idx], zero_division=0)
        for k, v in preds.items():
            f = f1_score(y[idx], v[idx], zero_division=0)
            out[k].append(f); diff[k].append(f - f_pers)
    return {k: {"f1_lo": float(np.percentile(out[k], 2.5)), "f1_hi": float(np.percentile(out[k], 97.5)),
                "diff_lo": float(np.percentile(diff[k], 2.5)), "diff_hi": float(np.percentile(diff[k], 97.5))} for k in preds}


_y1 = te1["target_flood"].astype(int).values
_preds = {n: (probs1[n] >= fitted1[n][1]).astype(int) for n in probs1}
_preds["Persistence baseline"] = (te1["river_level_m"] > DANGER_LEVEL).astype(int).values
for n, ci in block_bootstrap(_y1, _preds).items():
    res1[n].update(ci)

res_df = pd.DataFrame(res1).T.round(4)
res_df.to_csv("outputs/classification_results_lead1.csv")
print(res_df[["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]])

ml_names = [n for n in res1 if n != "Persistence baseline"]
best_name = max([n for n in ml_names if n != "LSTM"], key=lambda n: (res1[n]["f1"], res1[n]["roc_auc"]))  # LSTM is reported but not deployed
best_model, best_thr = fitted1[best_name]
print("Best model:", best_name, "threshold", best_thr)

# ---- Regression: next-day river level
Xtr, Xte = tr1[FEATURES], te1[FEATURES]
ytr_l, yte_l = tr1["target_level"], te1["target_level"]
regs = {
    "Ridge Regression": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    "Random Forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=SEED),
    "XGBoost": XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.9, random_state=SEED, n_jobs=1),
}
reg_res, reg_pred = {}, {}
for n, m in regs.items():
    m.fit(Xtr, ytr_l)
    p = m.predict(Xte)
    reg_pred[n] = p
    reg_res[n] = {"rmse": float(np.sqrt(mean_squared_error(yte_l, p))), "mae": float(mean_absolute_error(yte_l, p)), "r2": float(r2_score(yte_l, p))}
pp = te1["river_level_m"].values
reg_res["Persistence baseline"] = {"rmse": float(np.sqrt(mean_squared_error(yte_l, pp))), "mae": float(mean_absolute_error(yte_l, pp)), "r2": float(r2_score(yte_l, pp))}
reg_df = pd.DataFrame(reg_res).T.round(4)
reg_df.to_csv("outputs/regression_results_lead1.csv")
print(reg_df)

# ---- Lead-time study
lead_rows, onset_rows = [], []
for lead in (1, 2, 3):
    r, inf = run_lead(lead)
    for n, v in inf["onset_results"].items():
        onset_rows.append({"lead_days": lead, "model": n, "n_onsets": inf["onset"]["n_onsets"], **v})
    for n in ml_names:
        lead_rows.append({"lead_days": lead, "model": n, "recall": r[n]["recall"], "precision": r[n]["precision"],
                          "f1": r[n]["f1"], "roc_auc": r[n]["roc_auc"]})
    lead_rows.append({"lead_days": lead, "model": "Persistence baseline", "recall": r["Persistence baseline"]["recall"],
                      "precision": r["Persistence baseline"]["precision"], "f1": r["Persistence baseline"]["f1"],
                      "roc_auc": r["Persistence baseline"]["roc_auc"]})
lead_df = pd.DataFrame(lead_rows).round(4)
lead_df.to_csv("outputs/lead_time_results.csv", index=False)
onset_df = pd.DataFrame(onset_rows).round(4)
onset_df.to_csv("outputs/onset_results.csv", index=False)
print("\nONSET (flood starts tomorrow, not already flooding today):")
print(onset_df[onset_df["lead_days"] == 1].set_index("model")[["n_onsets", "precision", "recall", "f1", "roc_auc", "pr_auc"]])
print(lead_df.pivot(index="model", columns="lead_days", values="f1"))

# ------------------------------------------------------------------ figures
plt.rcParams.update({"font.size": 10, "figure.dpi": 150})
yte = te1["target_flood"].astype(int).values

# 1. Model comparison
fig, ax = plt.subplots(figsize=(7.5, 3.8))
metrics = ["precision", "recall", "f1", "roc_auc"]
x = np.arange(len(res1)); w = 0.2
for i, m in enumerate(metrics):
    ax.bar(x + (i - 1.5) * w, [res1[n][m] for n in res1], w, label=m.upper().replace("_", "-"))
ax.set_xticks(x); ax.set_xticklabels(list(res1), rotation=20, ha="right")
ax.set_ylim(0, 1.05); ax.set_ylabel("Score"); ax.legend(ncol=4, loc="lower center", fontsize=8)
ax.set_title("Model comparison on test set (1-day lead)")
fig.tight_layout(); fig.savefig(f"{FIG}/model_comparison.png"); plt.close(fig)

# 2. ROC and PR curves
fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
for n in ml_names:
    fpr, tpr, _ = roc_curve(yte, probs1[n]); axs[0].plot(fpr, tpr, label=f"{n} (AUC={res1[n]['roc_auc']:.3f})")
    pr, rc, _ = precision_recall_curve(yte, probs1[n]); axs[1].plot(rc, pr, label=f"{n} (AP={res1[n]['pr_auc']:.3f})")
axs[0].plot([0, 1], [0, 1], "k--", lw=0.8); axs[0].set_xlabel("False positive rate"); axs[0].set_ylabel("True positive rate"); axs[0].set_title("ROC curves")
axs[1].set_xlabel("Recall"); axs[1].set_ylabel("Precision"); axs[1].set_title("Precision-recall curves")
for a in axs: a.legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{FIG}/roc_pr_curves.png"); plt.close(fig)

# 3. Confusion matrix of best model
p_best = probs1[best_name]; yhat = (p_best >= best_thr).astype(int)
cm = confusion_matrix(yte, yhat)
fig, ax = plt.subplots(figsize=(3.6, 3.2))
ax.imshow(cm, cmap="Blues")
for (i, j), v in np.ndenumerate(cm):
    ax.text(j, i, str(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black", fontsize=12)
ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xticklabels(["No flood", "Flood"]); ax.set_yticklabels(["No flood", "Flood"])
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Confusion matrix: {best_name}", fontsize=9)
fig.tight_layout(); fig.savefig(f"{FIG}/confusion_matrix.png"); plt.close(fig)

# 4. Feature importance (Random Forest / XGBoost)
rf = fitted1["Random Forest"][0]
xgb = fitted1["XGBoost"][0]
imp = pd.Series(xgb.feature_importances_, index=FEATURES).sort_values(ascending=True).tail(12)
fig, ax = plt.subplots(figsize=(6, 4))
ax.barh(imp.index, imp.values, color="#2a6f97"); ax.set_xlabel("Importance"); ax.set_title("Top-12 features (XGBoost)")
fig.tight_layout(); fig.savefig(f"{FIG}/feature_importance.png"); plt.close(fig)
imp_all = pd.Series(xgb.feature_importances_, index=FEATURES).sort_values(ascending=False)
imp_all.round(4).to_csv("outputs/feature_importance.csv", header=["importance"])

# 5. Time-series: predicted vs actual next-day level (best regressor) in one monsoon season
best_reg = min(("Ridge Regression", "Random Forest", "XGBoost"), key=lambda n: reg_res[n]["rmse"])
tmp = te1[["date"]].copy(); tmp["actual"] = yte_l.values; tmp["pred"] = reg_pred[best_reg]
_fl = te1.assign(y=te1["date"].dt.year).groupby("y")["flood"].sum()
SEASON_YEAR = int(_fl.idxmax())
season = tmp[(tmp["date"] >= f"{SEASON_YEAR}-06-01") & (tmp["date"] <= f"{SEASON_YEAR}-10-15")]
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(season["date"], season["actual"], label="Actual level", lw=1.5)
ax.plot(season["date"], season["pred"], label=f"Predicted ({best_reg})", lw=1.2, ls="--")
ax.axhline(DANGER_LEVEL, color="r", lw=1, ls=":", label=f"Flood threshold ({DANGER_LEVEL:.2f} {UNIT})")
ax.set_ylabel(INFO["level_label"]); ax.set_title(f"Next-day forecast, monsoon {SEASON_YEAR} (test period)")
ax.legend(fontsize=8); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(f"{FIG}/level_forecast.png"); plt.close(fig)

# 6. Lead-time degradation
fig, ax = plt.subplots(figsize=(5.5, 3.5))
for n in ml_names + ["Persistence baseline"]:
    s = lead_df[lead_df["model"] == n]
    ax.plot(s["lead_days"], s["f1"], marker="o", label=n)
ax.set_xticks([1, 2, 3]); ax.set_xlabel("Lead time (days)"); ax.set_ylabel("F1-score"); ax.set_title("Effect of forecast lead time")
ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{FIG}/lead_time.png"); plt.close(fig)

# 6b. Onset recall/F1 by model (lead 1)
o1 = onset_df[onset_df["lead_days"] == 1].set_index("model")
fig, ax = plt.subplots(figsize=(7, 3.6))
x = np.arange(len(o1)); w = 0.25
for i, m in enumerate(["precision", "recall", "f1"]):
    ax.bar(x + (i - 1) * w, o1[m].values, w, label=m.upper())
ax.set_xticks(x); ax.set_xticklabels(o1.index, rotation=20, ha="right"); ax.set_ylim(0, 1.05)
ax.set_title("Flood-onset prediction (1-day lead, days not already flooding)"); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{FIG}/onset_comparison.png"); plt.close(fig)

# 7. Data overview
fig, axs = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True)
axs[0].bar(df["date"], df["rainfall_mm"], width=1, color="#4a90b8"); axs[0].set_ylabel("Rainfall (mm)")
axs[1].plot(df["date"], df["river_level_m"], lw=0.6, color="#264653"); axs[1].axhline(DANGER_LEVEL, color="r", lw=1, ls=":")
axs[1].set_ylabel(INFO["level_label"])
fig.suptitle(f"Dataset overview ({df['date'].dt.year.min()}-{df['date'].dt.year.max()})"); fig.tight_layout(); fig.savefig(f"{FIG}/data_overview.png"); plt.close(fig)

# ------------------------------------------------------------------ save model + summary
joblib.dump({"model": best_model, "threshold": best_thr, "features": FEATURES, "danger_level": DANGER_LEVEL,
             "model_name": best_name}, "models/flood_model.joblib")
summary = {"data_info": INFO, "season_year": SEASON_YEAR, "split_dates": {"train_start": str(tr1["date"].min().date()), "train_end": str(tr1["date"].max().date()),
           "val_start": str(va1["date"].min().date()), "val_end": str(va1["date"].max().date()),
           "test_start": str(te1["date"].min().date()), "test_end": str(te1["date"].max().date())},
           "best_classifier": best_name, "threshold": best_thr, "danger_level": DANGER_LEVEL, "split": info1,
           "classification": res1, "regression": reg_res, "best_regressor": best_reg,
           "onset_lead1": o1.to_dict(orient="index"), "onset_counts": info1["onset"], "n_features": len(FEATURES), "features": FEATURES}
with open("outputs/summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=float)
print("\nSaved model, metrics and figures. Done.")
