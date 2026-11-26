"""
build_paper.py
--------------
Builds Flood_Prediction_Research_Paper.docx from the results in outputs/ (written by train.py).
All numbers, tables and the wording of the results are generated from your results, so after you
re-run train.py on REAL data, run this script again and the paper updates itself.

Run:  python build_paper.py
"""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # always run relative to the project folder
import csv
import json
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

FIG = "outputs/figures/"
S = json.load(open("outputs/summary.json"))
INFO = S["data_info"]
REAL = bool(INFO.get("real_data"))
UNIT = INFO.get("short_unit", "m")
LEVEL_WORD = "river discharge" if UNIT == "m3/s" else "river level"


def read_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f, skipinitialspace=True))


def first_key(r):
    return list(r.keys())[0]


cls = read_csv("outputs/classification_results_lead1.csv")
reg = read_csv("outputs/regression_results_lead1.csv")
lead = read_csv("outputs/lead_time_results.csv")
onset = [r for r in read_csv("outputs/onset_results.csv") if r["lead_days"] == "1"]
fi = read_csv("outputs/feature_importance.csv")
C = {r[first_key(r)]: r for r in cls}
R = {r[first_key(r)]: r for r in reg}
O = {r["model"]: r for r in onset}
PERS = "Persistence baseline"
ML = [m for m in C if m != PERS]
ORDER = ML + [PERS]
HAS_LSTM = "LSTM" in ML
NCLS = "Six" if HAS_LSTM else "Five"
f3 = lambda x: "-" if x in ("", None) else f"{float(x):.3f}"
fl = float
sp = S["split"]
sd = S["split_dates"]
oc = S["onset_counts"]


def lead_f1(m, d, key="f1"):
    return fl([r for r in lead if r["model"] == m and r["lead_days"] == str(d)][0][key])


def verdict(m):
    lo, hi = fl(C[m]["diff_lo"]), fl(C[m]["diff_hi"])
    return "below" if hi < 0 else ("above" if lo > 0 else "tie")


def join(xs):
    xs = list(xs)
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


best = S["best_classifier"]
best_f1_model = max(ML, key=lambda m: fl(C[m]["f1"]))
above = [m for m in ML if verdict(m) == "above"]
below = [m for m in ML if verdict(m) == "below"]
tie = [m for m in ML if verdict(m) == "tie"]
if above:
    VERDICT = (f"{join(above)} outperformed the persistence baseline (the 95% block-bootstrap interval of the F1 difference "
               f"lies above zero)")
else:
    VERDICT = ("no learned model significantly outperformed the persistence baseline (the 95% block-bootstrap interval of the F1 "
               "difference never lies above zero)")
if below:
    VERDICT += f", and {len(below)} of {len(ML)} models were significantly worse than it"
if tie and not above:
    VERDICT += f"; {join(tie)} could not be distinguished from it"

# ------------------------------------------------------------------ document helpers
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Inches(1))

FONT = "Times New Roman"


def set_font(style, size, bold=None, italic=None):
    style.font.name = FONT
    style.font.size = Pt(size)
    style.font.color.rgb = RGBColor(0, 0, 0)
    if bold is not None:
        style.font.bold = bold
    if italic is not None:
        style.font.italic = italic
    rpr = style.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), FONT)


set_font(doc.styles["Normal"], 12)
set_font(doc.styles["Heading 1"], 13, bold=True, italic=False)
set_font(doc.styles["Heading 2"], 12, bold=True, italic=True)
for h, (b, a) in (("Heading 1", (14, 6)), ("Heading 2", (10, 5))):
    pf = doc.styles[h].paragraph_format
    pf.space_before, pf.space_after, pf.keep_with_next = Pt(b), Pt(a), True
set_font(doc.styles["List Bullet"], 12)


def para(text="", align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=12, bold=False, italic=False, after=7, before=0, keep=False, style=None):
    p = doc.add_paragraph(style=style)
    p.alignment = align
    pf = p.paragraph_format
    pf.space_after, pf.space_before, pf.line_spacing = Pt(after), Pt(before), 1.15
    pf.keep_with_next = keep
    if text:
        r = p.add_run(text)
        r.font.size, r.bold, r.italic = Pt(size), bold, italic
    return p


def runs(p, parts):
    for t, kw in parts:
        r = p.add_run(t)
        r.font.size = Pt(kw.get("size", 12))
        r.bold, r.italic = kw.get("bold", False), kw.get("italic", False)
        if kw.get("hl"):
            r.font.highlight_color = 7  # yellow


def h1(t): doc.add_heading(t, level=1)
def h2(t): doc.add_heading(t, level=2)


def bullet(t):
    p = doc.add_paragraph(style="List Bullet")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(4)
    p.add_run(t)


def caption(t):
    para(t, align=WD_ALIGN_PARAGRAPH.CENTER, size=10.5, italic=True, after=10, before=2)


def figure(name, width_in):
    p = para(align=WD_ALIGN_PARAGRAPH.CENTER, after=0, before=4, keep=True)
    p.add_run().add_picture(FIG + name, width=Inches(width_in))


def shade(cell, fill):
    tcpr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), fill)
    tcpr.append(sh)


def table(headers, rows, widths):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, w in enumerate(widths):
        t.columns[i].width = Inches(w)
    for i, h in enumerate(headers):
        c = t.rows[0].cells[i]
        c.width = Inches(widths[i]); shade(c, "D9E2F3")
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(10)
    trpr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trpr.append(th)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].width = Inches(widths[i])
            cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            cells[i].paragraphs[0].add_run(str(v)).font.size = Pt(10)
        cant = OxmlElement("w:cantSplit"); cant.set(qn("w:val"), "true"); t.rows[-1]._tr.get_or_add_trPr().append(cant)
    return t


# footer page number
fp = sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
    r = fp.add_run()
    if tag:
        e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), tag); r._r.append(e)
    else:
        e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt; r._r.append(e)

# ------------------------------------------------------------------ front matter
para("AI-Based Flood Prediction and Early Warning System Using Machine Learning on Hydro-Meteorological Data",
     align=WD_ALIGN_PARAGRAPH.CENTER, size=17, bold=True, after=8)
p = para(align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
runs(p, [("Nitin ", {}), ("[Surname]", {"hl": True}), (", ", {}), ("[Co-author]", {"hl": True}), (", ", {}), ("[Guide name]", {"hl": True})])
para("Department of Computer Science and Engineering, Mangalmay College of Engineering and Technology, Uttar Pradesh, India",
     align=WD_ALIGN_PARAGRAPH.CENTER, size=11, italic=True, after=12)

if not REAL:
    p = para(align=WD_ALIGN_PARAGRAPH.JUSTIFY, after=10)
    runs(p, [("DRAFT NOTE (delete before submission): ", {"bold": True, "size": 10.5}),
             ("this version was generated from a SIMULATED dataset, so the numbers are demonstration results only. Run "
              "fetch_real_data.py (or supply CWC / India-WRIS gauge data), then train.py and build_paper.py; this note disappears "
              "and every number, table, figure and conclusion below is regenerated from the real data. Also fill the highlighted "
              "placeholders and add the literature you reviewed.", {"size": 10.5})])
    for r_ in p.runs: r_.font.highlight_color = 7

# ------------------------------------------------------------------ abstract
h1("Abstract")
if REAL:
    DATA_SENT = f"real hydro-meteorological data for {INFO['name']} ({sd['train_start'][:4]}-{sd['test_end'][:4]})"
else:
    DATA_SENT = "a simulated demonstration dataset"
b = C[best_f1_model]
para("Floods are among the most damaging natural hazards, and timely warning is the most effective way to reduce loss of life. "
     "This paper presents an AI-based flood prediction and early warning system that estimates the probability of a flood in the next "
     "24 hours from rainfall, soil moisture, temperature, humidity and upstream and local river-flow readings. Twenty-four engineered "
     f"features feed {NCLS.lower()} classifiers (Logistic Regression, Random Forest, Gradient Boosting, XGBoost, "
     + ("a Multi-Layer Perceptron and an LSTM network" if HAS_LSTM else "and a Multi-Layer Perceptron")
     + "), which are compared with a persistence baseline using a strictly chronological split, a validation-tuned recall-weighted "
     "decision threshold and block-bootstrap confidence intervals. Predicted probabilities are mapped to four risk levels that drive an "
     f"alert message and a dashboard. On {DATA_SENT}, the best learned model ({best_f1_model}) reached an F1-score of {f3(b['f1'])} "
     f"(95% CI {f3(b['f1_lo'])} to {f3(b['f1_hi'])}; precision {f3(b['precision'])}, recall {f3(b['recall'])}, ROC-AUC {f3(b['roc_auc'])}) "
     f"at a one-day lead time, against {f3(C[PERS]['f1'])} for the persistence baseline; {VERDICT}. Performance fell for every model as "
     "the lead time grew from one to three days. The complete, reproducible pipeline is provided so that it can be re-evaluated on any "
     "river basin.")
p = para(after=8)
runs(p, [("Keywords: ", {"bold": True}), ("flood prediction, early warning system, machine learning, XGBoost, " + ("LSTM, " if HAS_LSTM else "") + "time-series forecasting, risk classification", {"italic": True})])

# ------------------------------------------------------------------ I. Introduction
h1("I. Introduction")
para("Floods affect millions of people every year and cause large economic losses, particularly in monsoon-dominated river basins such as "
     "those of northern and eastern India. Conventional flood forecasting relies on physically based hydrological and hydraulic models, "
     "which need detailed catchment data and careful calibration. Data-driven methods offer a complementary route: they learn the "
     "relationship between recent rainfall, catchment wetness and river response directly from historical records and can be run cheaply "
     "and frequently.")
para("An early warning system is more than a predictive model. It must convert predictions into understandable risk levels, reach the "
     "people who must act, and favour the detection of real floods over avoiding every false alarm. This work therefore treats prediction "
     "and warning as one system. The main contributions are:")
bullet("An end-to-end, reproducible pipeline for next-day flood classification and river-flow forecasting, with features based on antecedent rainfall, soil moisture and upstream data.")
bullet("A leakage-free evaluation protocol: chronological split, validation-tuned threshold, a persistence baseline, and block-bootstrap confidence intervals for model comparison.")
bullet("A lead-time study (1 to 3 days) and an analysis of flood-onset prediction, the case in which repeating today's state cannot work.")
bullet("A four-level early warning layer and an interactive dashboard that turn model output into alert messages.")

# ------------------------------------------------------------------ II. Related work
h1("II. Related Work")
para("Machine learning has been applied to flood forecasting for many years, using artificial neural networks, support vector machines, "
     "decision-tree ensembles and, more recently, deep learning. Mosavi et al. [1] reviewed the literature and identified hybridisation, "
     "data decomposition, ensembling and model optimisation as the most effective strategies for improving ML flood models. Tree ensembles "
     "such as Random Forests [2], gradient boosting [3] and XGBoost [4] work well on tabular hydro-meteorological features and need little "
     "tuning. Long Short-Term Memory (LSTM) networks [5] were applied to rainfall-runoff modelling by Kratzert et al. [6], who reported "
     "that an LSTM could outperform a calibrated conceptual benchmark in their study.")
para("Two issues recur in this literature and shape the design here. First, floods are rare, so accuracy alone is misleading and "
     "precision-recall analysis is more informative than ROC analysis for imbalanced data [7]. Second, river flow is strongly "
     "autocorrelated, so a trivial persistence forecast is hard to beat at short lead times; credible studies must report it as a baseline.")
p = para()
runs(p, [("[Add 5 to 10 further papers on flood forecasting in your study region that you have read, and state how this work differs from them.]", {"hl": True})])

# ------------------------------------------------------------------ III. Problem
h1("III. Problem Formulation")
para("Let x_t denote the observations on day t (rainfall, temperature, humidity, soil moisture, upstream flow and river flow) together "
     f"with their engineered history. A day is a flood day if the {LEVEL_WORD} exceeds the flood threshold "
     f"({S['danger_level']:.2f} {UNIT} here). Two tasks are defined for a lead time of k days: (a) classification of whether day t+k is a "
     "flood day, giving a probability p_t; and (b) regression of the " + LEVEL_WORD + " on day t+k. The primary experiments use k = 1 "
     "(24-hour warning); k = 2 and 3 are studied separately.")

# ------------------------------------------------------------------ IV. Data
h1("IV. Dataset and Preprocessing")
n_days = sp["n_train"] + sp["n_val"] + sp["n_test"]
if REAL:
    para(f"The study uses daily data for {INFO['name']}, {sd['train_start']} to {sd['test_end']} ({n_days:,} usable days after "
         f"feature construction). Rainfall, temperature, relative humidity and near-surface soil moisture come from the ERA5 reanalysis [8], "
         f"accessed through the Open-Meteo API. River discharge at the station ({INFO['station'][0]}, {INFO['station'][1]}) and at an upstream "
         f"point ({INFO['upstream'][0]}, {INFO['upstream'][1]}) comes from the GloFAS-ERA5 reanalysis [9]; this is modelled discharge in m3/s, "
         f"not a gauge reading. The data were downloaded on {INFO['downloaded']}. A day is labelled a flood day when {INFO['flood_definition']}. "
         "Gaps of up to three days were interpolated and longer gaps removed. Fig. 1 shows the rainfall and flow series.")
else:
    para(f"The demonstration dataset contains {n_days:,} daily records for a single simulated basin. It was generated by a conceptual "
         "simulation of monsoon rainfall, a soil-moisture store and a two-stage river response, so that heavy rainfall raises soil moisture "
         "and then river levels with a delay. Fig. 1 shows the rainfall and river-level series. With real data, the same columns are "
         "obtained from IMD / ERA5 rainfall and CWC or India-WRIS gauge data.")
figure("data_overview.png", 5.4)
caption("Fig. 1. Daily rainfall and river flow.")
para("Features. From the raw series, 24 features are derived: current rainfall, temperature, humidity, soil moisture, upstream and river "
     "flow; rainfall lags at 1, 2, 3 and 5 days; rolling rainfall totals over 3, 7 and 14 days; river and upstream flow at lags of 1 to 3 "
     "days; one-day changes in river and upstream flow; lagged soil moisture; and sine and cosine of the day of year to encode seasonality. "
     + ("The LSTM instead receives the last 14 days of the six raw series as a sequence." if HAS_LSTM else ""))
para(f"Split. To avoid leakage from the future, the data are split chronologically: training {sd['train_start']} to {sd['train_end']} "
     f"({sp['n_train']:,} days), validation {sd['val_start']} to {sd['val_end']} ({sp['n_val']:,} days) and testing {sd['test_start']} to "
     f"{sd['test_end']} ({sp['n_test']:,} days, of which {sp['flood_days_test']} are flood days for the 1-day target). No shuffling is used.")

# ------------------------------------------------------------------ V. Method
h1("V. Methodology")
h2("A. Models")
para(f"{NCLS} classifiers are compared: (1) Logistic Regression with standardised inputs; (2) Random Forest with 300 trees; (3) Gradient "
     "Boosting; (4) XGBoost with 300 trees, depth 4 and learning rate 0.05; and (5) a Multi-Layer Perceptron with two hidden layers (64 and 32 "
     "units)" + ("; and (6) an LSTM with 32 units followed by a 16-unit dense layer, trained with early stopping on the validation set" if HAS_LSTM else "") + ". Class "
     "imbalance is handled with class weights. For river-flow regression, Ridge Regression, Random Forest and XGBoost are used. A "
     "persistence baseline is included for both tasks: for classification it predicts that tomorrow is a flood day if today's flow is above "
     "the threshold; for regression it predicts that tomorrow's flow equals today's. The tabular models were implemented with scikit-learn "
     f"[{10 if REAL else 8}] and XGBoost" + (", and the LSTM with TensorFlow/Keras." if HAS_LSTM else "."))
h2("B. Threshold selection, metrics and uncertainty")
para("Because a missed flood is costlier than a false alarm, the decision threshold of each classifier is chosen on the validation set to "
     "maximise the F2-score, which weights recall twice as heavily as precision. Test performance is reported as precision, recall, F1, "
     "ROC-AUC and PR-AUC (average precision); regression is reported as RMSE, MAE and R2. Accuracy is not used, since predicting 'no flood' "
     "every day already gives a very high accuracy. Because daily data are autocorrelated, 95% confidence intervals for F1, and for the F1 "
     "difference between each model and persistence, come from a block bootstrap (500 resamples, 30-day blocks) of the test period.")
h2("C. Early warning layer")
para("The predicted probability is converted to a risk level and recommended action as in Table I. The dashboard lets a user enter current "
     "observations or replay a past year, and produces a text alert that can be forwarded by SMS, e-mail or a messaging bot (the forwarding "
     "itself is not implemented in this prototype).")
table(["Probability", "Risk level", "Recommended action"], [
    ["< 20%", "LOW", "Routine monitoring"], ["20% to < 50%", "MODERATE", "Stay alert, watch levels and forecasts"],
    ["50% to < 80%", "HIGH", "Prepare, review evacuation routes, inform authorities"],
    ["80% and above", "SEVERE", "Evacuate low-lying areas, follow official instructions"]], [1.5, 1.4, 3.3])
caption("TABLE I. Risk levels used by the early warning layer.")

# ------------------------------------------------------------------ VI. Architecture
h1("VI. System Architecture")
para("The system has four processing stages followed by three delivery stages (Fig. 2): data ingestion from rainfall and river sources; "
     "preprocessing and feature engineering; model inference, producing a flood probability and a forecast flow; and the warning layer, "
     "which assigns a risk level, builds the alert text and displays it on the dashboard.")
figure("architecture.png", 5.8)
caption("Fig. 2. System architecture.")

# ------------------------------------------------------------------ VII. Results
h1("VII. Results and Discussion")
h2("A. One-day flood classification")
para("Table II gives the test-set results for a one-day lead time and Fig. 3 compares them.")
rows = []
for m in ORDER:
    c = C[m]
    rows.append([m, f3(c["precision"]), f3(c["recall"]), f3(c["f1"]), f"{f3(c['f1_lo'])} to {f3(c['f1_hi'])}", f3(c["roc_auc"]), f3(c["pr_auc"])])
table(["Model", "Prec.", "Recall", "F1", "F1 95% CI", "ROC-AUC", "PR-AUC"], rows, [1.55, 0.6, 0.65, 0.6, 1.2, 0.8, 0.8])
caption("TABLE II. Test-set classification results, 1-day lead (thresholds tuned on validation data).")
figure("model_comparison.png", 5.0)
caption("Fig. 3. Model comparison on the test set.")
hp = max(ML, key=lambda m: fl(C[m]["precision"]))
hr = max(ML, key=lambda m: fl(C[m]["recall"]))
para(f"{best_f1_model} gave the best F1-score among the learned models ({f3(C[best_f1_model]['f1'])}); {hp} had the highest precision "
     f"({f3(C[hp]['precision'])}) and {hr} the highest recall ({f3(C[hr]['recall'])}). The persistence baseline reached an F1-score of "
     f"{f3(C[PERS]['f1'])}. Comparing each model with it using the block-bootstrap interval of the F1 difference, {VERDICT}. Persistence is "
     "a strong baseline because floods last several days: whether today is a flood day is already an excellent predictor of tomorrow. "
     "High accuracy or AUC alone therefore does not show that a model has learned anything beyond persistence.")
figure("roc_pr_curves.png", 6.0)
caption("Fig. 4. ROC and precision-recall curves of the learned models.")
figure("confusion_matrix.png", 2.8)
caption(f"Fig. 5. Confusion matrix of {best} (threshold {S['threshold']:.2f}), the model saved for the dashboard.")

h2("B. River-flow forecasting")
rm = ["Ridge Regression", "Random Forest", "XGBoost", PERS]
table(["Model", f"RMSE ({UNIT})", f"MAE ({UNIT})", "R2"], [[m, f"{fl(R[m]['rmse']):.3f}" if fl(R[m]['rmse']) < 100 else f"{fl(R[m]['rmse']):.1f}",
      f"{fl(R[m]['mae']):.3f}" if fl(R[m]['mae']) < 100 else f"{fl(R[m]['mae']):.1f}", f3(R[m]["r2"])] for m in rm], [2.4, 1.3, 1.3, 1.2])
caption("TABLE III. Next-day flow forecast on the test set.")
br = S["best_regressor"]
imp = (fl(R[PERS]["rmse"]) - fl(R[br]["rmse"])) / fl(R[PERS]["rmse"]) * 100
para(f"The best regressor was {br} (R2 = {f3(R[br]['r2'])}, RMSE {fl(R[br]['rmse']):.3g} {UNIT}), which lowers RMSE by {imp:.1f}% relative to "
     f"persistence (R2 = {f3(R[PERS]['r2'])}). {'The gain is small' if imp < 10 else 'The gain is meaningful'}, reflecting the strong "
     f"day-to-day autocorrelation of river flow. Fig. 6 shows the forecast during the {S['season_year']} monsoon.")
figure("level_forecast.png", 5.6)
caption(f"Fig. 6. Predicted and actual next-day flow, monsoon {S['season_year']} (test period).")

h2("C. Effect of lead time")
f1s1 = [lead_f1(m, 1) for m in ML]; f1s3 = [lead_f1(m, 3) for m in ML]
dprec = sum(lead_f1(m, 1, "precision") - lead_f1(m, 3, "precision") for m in ML) / len(ML)
drec = sum(lead_f1(m, 1, "recall") - lead_f1(m, 3, "recall") for m in ML) / len(ML)
para(f"As the horizon increases from one to three days, the F1-score of the learned models falls from {min(f1s1):.3f}-{max(f1s1):.3f} to "
     f"{min(f1s3):.3f}-{max(f1s3):.3f}, and that of persistence from {lead_f1(PERS, 1):.3f} to {lead_f1(PERS, 3):.3f} (Table IV, Fig. 7). "
     f"Averaged over the learned models, precision changed by {-dprec:+.3f} and recall by {-drec:+.3f}, "
     f"{'so longer lead times mostly bring more false alarms' if dprec > drec else 'so longer lead times mostly cost missed floods'}.")
table(["Model", "1 day", "2 days", "3 days"], [[m, f"{lead_f1(m,1):.3f}", f"{lead_f1(m,2):.3f}", f"{lead_f1(m,3):.3f}"] for m in ORDER], [2.6, 1.2, 1.2, 1.2])
caption("TABLE IV. Test F1-score versus lead time.")
figure("lead_time.png", 4.2)
caption("Fig. 7. F1-score versus forecast lead time.")

h2("D. Flood-onset prediction")
non = [O[m] for m in ML]
few = oc["n_onsets"] < 30
para(f"The most useful warning is the one issued before a flood begins. Restricting the test set to days that are not already in flood "
     f"({oc['n_days']:,} days) leaves {oc['n_onsets']} flood-onset events, on which persistence has zero recall by construction. "
     f"The learned models ranked these days with ROC-AUC between {min(fl(r['roc_auc']) for r in non):.3f} and {max(fl(r['roc_auc']) for r in non):.3f}, "
     f"but at the validation-tuned thresholds the best onset recall was {max(fl(r['recall']) for r in non):.3f}. "
     + (f"With only {oc['n_onsets']} events no firm conclusion can be drawn; the analysis should be repeated on longer records and the threshold "
        "tuned for onset detection specifically." if few else "Thresholds tuned for onset detection specifically could improve this further."))
table(["Model", "Precision", "Recall", "F1", "ROC-AUC"], [[m, f3(O[m]["precision"]), f3(O[m]["recall"]), f3(O[m]["f1"]), f3(O[m]["roc_auc"])] for m in ORDER], [2.4, 1.0, 1.0, 1.0, 1.0])
caption(f"TABLE V. Flood-onset prediction, 1-day lead ({oc['n_onsets']} events).")

h2("E. Feature importance")
top = [r[first_key(r)].replace("_", " ") for r in fi[:4]]
para(f"XGBoost feature importance (Fig. 8) shows which inputs drive the prediction. The four most important features were {join(top)}.")
figure("feature_importance.png", 4.3)
caption("Fig. 8. Top features by XGBoost importance.")

# ------------------------------------------------------------------ VIII/IX
h1("VIII. Limitations")
if REAL:
    bullet("River discharge here is modelled (GloFAS-ERA5) rather than measured at a gauge, and the flood label is a threshold on that discharge, not an official danger-level record; validation against CWC gauge data would strengthen the work.")
    bullet("A single basin was studied, so the conclusions may not transfer to other catchments without retraining.")
else:
    bullet("The results come from simulated data; real catchments have noise, missing records, dam regulation and non-stationary behaviour that the simulation does not capture.")
bullet(f"{'The persistence baseline matched or beat the learned models on overall flood-day classification, and ' if not above else ''}the onset analysis rests on {oc['n_onsets']} events.")
bullet("Only point observations are used; rainfall forecasts, satellite imagery and spatial information are not included, and alert delivery (SMS, e-mail) is not implemented.")
bullet("The system is a prototype and has not been validated for operational use.")

h1("IX. Conclusion and Future Work")
para("This paper presented a complete, reproducible pipeline for flood prediction and early warning, from feature engineering and model "
     "comparison" + (" (including an LSTM)" if HAS_LSTM else "") + " to risk-level alerts and a dashboard. The evaluation stresses strong baselines, recall-oriented "
     f"metrics, confidence intervals and lead-time analysis: {VERDICT}, and performance declined with lead time. Future work includes "
     "adding numerical rainfall forecasts and satellite-derived inputs, evaluating several basins, calibrating probabilities, tuning thresholds "
     "for flood-onset detection, and implementing automated SMS alerts.")

h1("References")
refs = [
    "A. Mosavi, P. Ozturk and K. Chau, \"Flood prediction using machine learning models: Literature review,\" Water, vol. 10, no. 11, p. 1536, 2018, doi:10.3390/w10111536.",
    "L. Breiman, \"Random forests,\" Machine Learning, vol. 45, no. 1, pp. 5-32, 2001.",
    "J. H. Friedman, \"Greedy function approximation: A gradient boosting machine,\" Annals of Statistics, vol. 29, no. 5, pp. 1189-1232, 2001.",
    "T. Chen and C. Guestrin, \"XGBoost: A scalable tree boosting system,\" in Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining, 2016, pp. 785-794.",
    "S. Hochreiter and J. Schmidhuber, \"Long short-term memory,\" Neural Computation, vol. 9, no. 8, pp. 1735-1780, 1997.",
    "F. Kratzert, D. Klotz, C. Brenner, K. Schulz and M. Herrnegger, \"Rainfall-runoff modelling using Long Short-Term Memory (LSTM) networks,\" Hydrology and Earth System Sciences, vol. 22, pp. 6005-6022, 2018, doi:10.5194/hess-22-6005-2018.",
    "T. Saito and M. Rehmsmeier, \"The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets,\" PLoS ONE, vol. 10, no. 3, e0118432, 2015, doi:10.1371/journal.pone.0118432.",
    "H. Hersbach et al., \"The ERA5 global reanalysis,\" Quarterly Journal of the Royal Meteorological Society, vol. 146, no. 730, pp. 1999-2049, 2020.",
    "S. Harrigan, E. Zsoter, L. Alfieri, C. Prudhomme, P. Salamon, F. Wetterhall, C. Barnard, H. Cloke and F. Pappenberger, \"GloFAS-ERA5 operational global river discharge reanalysis 1979-present,\" Earth System Science Data, vol. 12, pp. 2043-2060, 2020, doi:10.5194/essd-12-2043-2020.",
    "F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" Journal of Machine Learning Research, vol. 12, pp. 2825-2830, 2011.",
]
if not REAL:  # ERA5 / GloFAS are only cited in the real-data section
    refs = [r for r in refs if not r.startswith(("H. Hersbach", "S. Harrigan"))]
for i, r in enumerate(refs, 1):
    p = para(f"[{i}]  {r}", size=11, after=3)
    p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Inches(0.33), Inches(-0.33)

doc.core_properties.title = "AI-Based Flood Prediction and Early Warning System"
doc.core_properties.author = "Nitin"
doc.save("Flood_Prediction_Research_Paper.docx")
print("Saved Flood_Prediction_Research_Paper.docx")
