# =============================================================================
# Local LLMs for Binary AKI Prediction — Statistical Analysis
# Authors: B. Marahrens, J. Dettenborn, W. Safi, O. Ritter, D. Patschan, S. Erfurt
# Date: 2026-11-11 (revision for Kidney International Reports)
# Python 3.10 | Key libraries: pandas, numpy, scipy, statsmodels, scikit-learn, xgboost, matplotlib, seaborn
#
# This script does NOT retrain the language models (fine-tuning: run_lm.sh, run_lm2.sh, run_lm3.sh and the Cohort A
# and simulation queues; see the GPU-time summary in Section S1 of the supplement). It re-reads the saved evaluation
# outputs of every fine-tuning run (JSON files with the generated answer and P(yes) per patient written by
# aki_validation_extra.py and train_aki_cohortA_en.py), refits the classical comparators on the identical
# train/evaluation splits, and produces every table, statistic and figure that is
# reported in the manuscript.
# =============================================================================

# --- 0. Setup & Data Loading -------------------------------------------------
import json
import re
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportion_confint
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, SplineTransformer, FunctionTransformer
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold, train_test_split, RandomizedSearchCV, cross_val_predict
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter
import seaborn as sns

HOME = Path("/path/to/project")
OUT = Path("/path/to/project/analysis")
FIG = OUT / "figures"
RES = OUT / "results"
FIG.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"],
                     "font.size": 12, "figure.dpi": 300, "savefig.dpi": 300,
                     "axes.titlesize": 12, "axes.labelsize": 12,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 11})
sns.set_style("whitegrid")
palette = sns.color_palette("colorblind")
# Model colours: Okabe-Ito colour-blind-safe hues (plus dark grey), chosen so that no two models share a hue family
# (Qwen2.5 orange vs logistic regression dark blue; light vs dark blue differ strongly in lightness).
MODEL_COLORS = {"TinyLlama-1.1B": "#56B4E9", "Qwen2.5-1.5B": "#E69F00", "SmolLM2-1.7B": "#009E73",
                "LR": "#0072B2", "XGBoost": "#CC79A7", "Random forest": "#555555"}
CLASSICAL = ["LR", "XGBoost", "Random forest"]
RNG = np.random.default_rng(42)
N_JOBS = int(os.environ.get("N_JOBS", "-1"))  # CPU cores for XGBoost / random forest
N_BOOT = 2000

FEATURES = ["age", "sex", "baseline_creatinine", "admit_creatinine", "bun",
            "bun_creat_ratio", "sodium", "potassium", "chloride", "bicarbonate"]


def load_json(name):
    with open(HOME / name) as f:
        return json.load(f)


def wilson(k, n):
    """Wilson 95% CI for a proportion; returns (nan, nan) when the denominator is 0."""
    if n == 0:
        return (np.nan, np.nan)
    return proportion_confint(k, n, alpha=0.05, method="wilson")


def classification_summary(tp, fp, tn, fn):
    """Accuracy, no-information rate (NIR), one-sided exact binomial test of
    accuracy > NIR, sensitivity and PPV with Wilson 95% CIs, and F1."""
    n = tp + fp + tn + fn
    pos = tp + fn
    nir = max(pos, n - pos) / n
    acc = (tp + tn) / n
    p_nir = stats.binomtest(tp + tn, n, nir, alternative="greater").pvalue
    sens = tp / pos if pos else np.nan
    ppv = tp / (tp + fp) if (tp + fp) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else np.nan
    s_lo, s_hi = wilson(tp, pos)
    p_lo, p_hi = wilson(tp, tp + fp)
    return dict(n=n, events=pos, tp=tp, fp=fp, tn=tn, fn=fn, accuracy=acc, nir=nir,
                p_acc_vs_nir=p_nir, sensitivity=sens, sens_lo=s_lo, sens_hi=s_hi,
                specificity=spec, ppv=ppv, ppv_lo=p_lo, ppv_hi=p_hi, f1=f1,
                pred_pos_rate=(tp + fp) / n)


def confusion_at(y, proba, t):
    pred = (proba >= t).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    return tp, fp, tn, fn


def bootstrap_auc(y, proba, n_boot=N_BOOT):
    """Percentile bootstrap 95% CI for the AUC (resampling evaluation cases)."""
    y = np.asarray(y); proba = np.asarray(proba)
    aucs = []
    for _ in range(n_boot):
        idx = RNG.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        aucs.append(roc_auc_score(y[idx], proba[idx]))
    return roc_auc_score(y, proba), np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)


def fmt_p(p):
    if pd.isna(p):
        return "—"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def th(n):
    """Integer with spaces as thousands separator (Kidney International style)."""
    return f"{int(n):,}".replace(",", " ")


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


# --- 1. Data Inspection --------------------------------------------------------
# Cohort A: single-centre hospital cohort, updated data set (300 patients; AKI_RTS_Prediktion_Data 5.xlsx).
# The model input text was rebuilt so that every template value comes from the patient's own row
# (AKI_RTS_Prediktion_Data_300_textfixed.xlsx; in the earlier 212-patient file the template values from
# weight onwards had been taken from the next row).
xl = pd.read_excel(HOME / "AKI_RTS_Prediktion_Data_300_textfixed.xlsx")
print("Cohort A raw:", xl.shape)
print(xl.isnull().sum()[xl.isnull().sum() > 0])


def normalize_aki(x):
    """Identical label normalisation to train_aki_*.py (KDIGO stage > 0 -> 'yes')."""
    if pd.isna(x):
        return None
    try:
        return "yes" if float(x) > 0 else "no"
    except (TypeError, ValueError):
        s = str(x).strip().lower()
        return "yes" if s in ("ja", "yes", "y", "true") else "no" if s in ("nein", "no", "n", "false") else None


def first_digit(x):
    """Some comorbidity cells carry free-text comments (e.g. '1 pankreopriv'); keep the leading 0/1 code."""
    if pd.isna(x):
        return np.nan
    s = str(x).strip()
    return float(s[0]) if s[:1] in ("0", "1") else np.nan


xl["label"] = xl["AKI_KDIGO"].map(normalize_aki)
xl = xl[xl["Text"].notna() & xl["label"].notna()].reset_index(drop=True)
xl["aki"] = (xl["label"] == "yes").astype(int)
for c in ["Heart failure", "diabetes", "CKD", "aHT", "Tod"]:
    xl[c] = xl[c].map(first_digit)
def parse_num(x):
    """Numeric value of a cell: '-' -> missing; decimal comma; sample-type prefix of blood gas values ('venös 7,27',
    'kap. 7,38' -> 7.27, 7.38); values below the detection limit ('<0,6') -> the detection limit."""
    if pd.isna(x):
        return np.nan
    if isinstance(x, (int, float, np.number)):
        return float(x)
    m = re.search(r"-?\d+(?:[.,]\d+)?", str(x))
    return float(m.group(0).replace(",", ".")) if m else np.nan


for c in ["CRP_Aufn", "HB_Aufn", "eGFR_Aufn", "age", "stay/days", "size", "Gew_initial", "RRsys_Aufn", "RRdia_Aufn",
          "HF_Aufn", "SpO2_Aufn", "AF_Aufn", "pH_Aufn", "pO2_Aufn", "pCO2_Aufn", "HCO3_Aufn"]:
    xl[c] = xl[c].map(parse_num)
xl["female"] = (xl["sex"].astype(str).str.lower().str.startswith("w")).astype(int)
print(f"Cohort A analysable: n={len(xl)}, AKI={xl.aki.sum()} ({xl.aki.mean():.1%})")

# Cohort B: reprodICU-harmonised MIMIC-III + MIMIC-IV + eICU-CRD (full cohort and 10,000 sample).
# Revised design (build_reprodicu_landmark_cohort.py, prepare_reprodicu_lm_data.py): 24-h landmark, predictors from
# 0-24 h, AKI (full KDIGO creatinine criteria) >24 h to 7 days, one ICU stay per patient (patient-level split),
# MIMIC-III restricted to the CareVue period (no overlap with MIMIC-IV).
LM = HOME / "lm"
_rd = lambda f: pd.read_csv(f, low_memory=False)
rep = _rd(HOME / "reprodicu_lm_cohort.csv")
rep_tr, rep_ev = _rd(LM / "full_train_structured.csv"), _rd(LM / "full_eval_structured.csv")
rs_tr, rs_ev = _rd(LM / "s10k_train_structured.csv"), _rd(LM / "s10k_eval_structured.csv")
LM_FLOW = load_json("reprodicu_lm_flow.json")
print(f"Cohort B full: n={len(rep)}, AKI={rep.aki.sum()} ({rep.aki.mean():.1%})")
print(rep["Source Dataset"].value_counts())

# --- 2. Distributional Assessment (visual, not hypothesis-test based) ----------
# Decision rule: n>=100 + symmetric histogram -> mean ± SD, Welch t-test
#                skewed/heavy-tailed, or n<100 with visible asymmetry -> median (IQR), Mann-Whitney U
#                Kidney-function variables (creatinine, BUN, eGFR) -> non-parametric by default
# NOTE: No Shapiro-Wilk or KS tests are used.
HIST_SETS = {
    # all 15 continuous predictors of Cohort A (the binary ones are summarized as n (%))
    "A_hospital": (xl, ["age", "size", "Gew_initial", "RRsys_Aufn", "RRdia_Aufn", "HF_Aufn", "SpO2_Aufn", "AF_Aufn",
                        "pH_Aufn", "pO2_Aufn", "pCO2_Aufn", "HCO3_Aufn", "HB_Aufn", "CRP_Aufn", "eGFR_Aufn"]),
    "B_reprodicu_full": (rep, [c for c in FEATURES if c != "sex"]),
}
# Display labels with SI units (creatinine and urea nitrogen converted for display: x88.4 and x0.357)
HIST_LABELS = {
    "age": ("Age, yr", 1), "eGFR_Aufn": ("eGFR at admission, ml/min per 1.73 m²", 1),
    "CRP_Aufn": ("C-reactive protein, mg/l", 1), "HB_Aufn": ("Haemoglobin, g/l", 1),
    "size": ("Height, m", 1), "Gew_initial": ("Weight, kg", 1), "RRsys_Aufn": ("Systolic blood pressure, mmHg", 1),
    "RRdia_Aufn": ("Diastolic blood pressure, mmHg", 1), "HF_Aufn": ("Heart rate, beats/min", 1),
    "SpO2_Aufn": ("Oxygen saturation, %", 1), "AF_Aufn": ("Respiratory rate, breaths/min", 1),
    "pH_Aufn": ("Blood gas pH", 1), "pO2_Aufn": ("pO2, mmHg", 1), "pCO2_Aufn": ("pCO2, mmHg", 1),
    "HCO3_Aufn": ("Bicarbonate (blood gas), mmol/l", 1),
    "baseline_creatinine": ("Baseline creatinine, µmol/l", 88.4), "admit_creatinine": ("Admission creatinine, µmol/l", 88.4),
    "bun": ("Blood urea nitrogen, mmol/l", 0.357), "bun_creat_ratio": ("BUN/creatinine ratio (conventional units)", 1),
    "sodium": ("Sodium, mmol/l", 1), "potassium": ("Potassium, mmol/l", 1), "chloride": ("Chloride, mmol/l", 1),
    "bicarbonate": ("Bicarbonate, mmol/l", 1),
}
for key, (d, vs) in HIST_SETS.items():
    nrow = -(-len(vs) // 3)
    fig, axes = plt.subplots(nrows=nrow, ncols=3, figsize=(15, 4 * nrow))
    for ax, var in zip(axes.flat, vs):
        label, factor = HIST_LABELS.get(var, (var, 1))
        x = d[var].dropna() * factor
        # The upper 0.5% is clipped for display only so that the bulk of the distribution is visible.
        ax.hist(x.clip(upper=x.quantile(0.995)), bins=25 if len(x) < 1000 else 40, edgecolor="black", color="steelblue")
        ax.set_title(f"{'abcdefghijklmnop'[list(vs).index(var)]}  n = {th(len(x))}", loc="left", fontsize=13)
        ax.set_xlabel(label); ax.set_ylabel("Count")
    for ax in axes.flat[len(vs):]:
        ax.set_visible(False)
    plt.tight_layout()
    plt.savefig(FIG / f"supp_hist_{key}.png", dpi=300, bbox_inches="tight")
    plt.close()
# -> Visual decision (recorded here after inspecting the histograms):
#    Cohort A: all continuous variables median (IQR) — AKI group n<100 (age left-skewed, CRP and
#              pO2 strongly right-skewed).
#    Cohort B: age (left skew), creatinine, BUN, BUN/creatinine ratio (right skew), sodium
#              (heavy left tail), potassium (right skew) -> median (IQR);
#              chloride and bicarbonate approximately symmetric with n>=100 -> mean ± SD.
PARAMETRIC = {"chloride", "bicarbonate"}

# --- 3. Baseline Characteristics (Table 1) -------------------------------------


def cont_row(d, var, label, parametric):
    a, b = d.loc[d.aki == 0, var].dropna(), d.loc[d.aki == 1, var].dropna()
    if parametric:
        p = stats.ttest_ind(a, b, equal_var=False).pvalue
        f = lambda s: f"{s.mean():.1f} ± {s.std():.1f}"
    else:
        p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
        f = lambda s: f"{s.median():.2f} ({s.quantile(.25):.2f}–{s.quantile(.75):.2f})" \
            if s.median() < 10 else f"{s.median():.0f} ({s.quantile(.25):.0f}–{s.quantile(.75):.0f})"
    summ = "mean ± SD" if parametric else "median (IQR)"
    return [f"{label}, {summ}", f(a), f(b), fmt_p(p)]


def suissa_shuster(ct, gamma=0.001, grid=2000):
    """Exact unconditional test for a 2 x 2 table (columns = the two groups compared as binomials) with Pearson's
    statistic (Suissa-Shuster) and the Berger-Boos correction: the p-value is maximized over a 100(1-gamma)%
    Clopper-Pearson interval of the common proportion, plus gamma (Lydersen et al., Stat Med 2009;28:1159-75).
    Reproduces the worked example of that paper (Table I: 0.0281 without and 0.0291 with the correction)."""
    ct = np.asarray(ct); n1, n2 = ct[:, 0].sum(), ct[:, 1].sum(); x1o, x2o = ct[1, 0], ct[1, 1]
    x1, x2 = np.meshgrid(np.arange(n1 + 1), np.arange(n2 + 1), indexing="ij")
    pp = (x1 + x2) / (n1 + n2); ok = (pp > 0) & (pp < 1)
    t = np.where(ok, (x1 / n1 - x2 / n2) ** 2 / np.where(ok, pp * (1 - pp), 1) / (1 / n1 + 1 / n2), 0)
    po = (x1o + x2o) / (n1 + n2)
    t_obs = (x1o / n1 - x2o / n2) ** 2 / (po * (1 - po) * (1 / n1 + 1 / n2))
    reject = t >= t_obs * (1 - 1e-12)
    k, n = x1o + x2o, n1 + n2
    lo = stats.beta.ppf(gamma / 2, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(1 - gamma / 2, k + 1, n - k) if k < n else 1.0
    p_max = max((stats.binom.pmf(np.arange(n1 + 1), n1, pi)[:, None]
                 * stats.binom.pmf(np.arange(n2 + 1), n2, pi)[None, :])[reject].sum()
                for pi in np.linspace(lo, hi, grid))
    return min(1.0, p_max + gamma)


def cat_row(d, var, label):
    sub = d[[var, "aki"]].dropna()
    ct = pd.crosstab(sub[var], sub["aki"])
    # Tests for association as recommended by Lydersen et al. (Stat Med 2009;28:1159-75): no Fisher's exact test and
    # no Yates correction. 2 x 2 tables with N <= 1000 (Cohort A): exact unconditional test with Pearson's statistic
    # (Suissa-Shuster) with the Berger-Boos correction, AKI groups as columns. Larger tables (Cohort B):
    # Pearson's chi-square test without continuity correction.
    if ct.shape == (2, 2) and ct.values.sum() <= 1000:
        p = suissa_shuster(ct.values)
    else:
        p = stats.chi2_contingency(ct.values, correction=False)[1]
    out = []
    for g in (0, 1):
        s = sub.loc[sub.aki == g, var]
        out.append(f"{int(s.sum()):,} ({s.mean():.1%})")
    return [f"{label}, n (%)", *out, fmt_p(p)]


def with_missing(row, d, var):
    """Append the number of missing values to the label (Table 1 shows every predictor with its missingness)."""
    n = int(d[var].isna().sum())
    if n:
        row[0] += f" [missing, n={n}]"
    return row


# Cohort A: all 20 structured predictors used by the models (categorical percentages refer to non-missing values)
A_TABLE1 = [("age", "Age, years", "c"), ("female", "Female sex", "b"), ("size", "Height, m", "c"),
            ("Gew_initial", "Weight, kg", "c"), ("RRsys_Aufn", "Systolic blood pressure, mmHg", "c"),
            ("RRdia_Aufn", "Diastolic blood pressure, mmHg", "c"), ("HF_Aufn", "Heart rate, beats/min", "c"),
            ("SpO2_Aufn", "Oxygen saturation, %", "c"), ("AF_Aufn", "Respiratory rate, breaths/min", "c"),
            ("Heart failure", "Heart failure", "b"), ("CKD", "Known CKD", "b"), ("aHT", "Arterial hypertension", "b"),
            ("diabetes", "Diabetes mellitus", "b"), ("pH_Aufn", "Blood gas pH", "c"), ("pO2_Aufn", "pO2, mmHg", "c"),
            ("pCO2_Aufn", "pCO2, mmHg", "c"), ("HCO3_Aufn", "Bicarbonate (blood gas), mmol/l", "c"),
            ("HB_Aufn", "Haemoglobin, g/l", "c"), ("CRP_Aufn", "C-reactive protein, mg/l", "c"),
            ("eGFR_Aufn", "eGFR at admission (CKD-EPI 2021), ml/min per 1.73 m²", "c")]
table1 = []
table1.append([f"Cohort A — single-centre hospital cohort (n={len(xl)})", f"n={int((xl.aki==0).sum())}", f"n={int(xl.aki.sum())}", ""])
for var, lab, kind in A_TABLE1:
    row = cont_row(xl, var, lab, False) if kind == "c" else cat_row(xl, var, lab)
    table1.append(with_missing(row, xl, var))

LAB_ROWS = [("age", "Age, years"), ("baseline_creatinine_si", "Baseline creatinine, µmol/l"),
            ("admit_creatinine_si", "Admission creatinine, µmol/l"), ("bun_si", "Blood urea nitrogen, mmol/l"),
            ("bun_creat_ratio", "BUN-to-creatinine ratio (conventional units)"), ("sodium", "Sodium, mmol/l"), ("potassium", "Potassium, mmol/l"),
            ("chloride", "Chloride, mmol/l"), ("bicarbonate", "Bicarbonate, mmol/l")]
for d, name in [(rep, f"Cohort B — reprodICU multi-database ICU cohort (n={len(rep):,})")]:
    d = d.copy()
    d["female"] = 1 - d["sex"]
    # SI units for Table 1: creatinine mg/dl x 88.4 = µmol/l; urea nitrogen mg/dl x 0.357 = mmol/l
    d["baseline_creatinine_si"] = d["baseline_creatinine"] * 88.4
    d["admit_creatinine_si"] = d["admit_creatinine"] * 88.4
    d["bun_si"] = d["bun"] * 0.357
    table1.append([name, f"n={int((d.aki==0).sum()):,}", f"n={int(d.aki.sum()):,}", ""])
    for var, lab in LAB_ROWS[:1]:
        table1.append(cont_row(d, var, lab, var in PARAMETRIC))
    table1.append(cat_row(d, "female", "Female sex"))
    for var, lab in LAB_ROWS[1:]:
        table1.append(cont_row(d, var, lab, var in PARAMETRIC))
    if "Source Dataset" in d:
        for src in ["MIMIC-III", "MIMIC-IV", "eICU-CRD"]:
            d[f"src_{src}"] = (d["Source Dataset"] == src).astype(int)
            table1.append(cat_row(d, f"src_{src}", f"Source: {src}"))
pd.DataFrame(table1, columns=["Characteristic", "No AKI", "AKI", "p"]).to_csv(RES / "table1_baseline.csv", index=False)
print(pd.DataFrame(table1).to_string())

# --- 4. Primary Outcome Analysis: binary AKI classification --------------------
# 4a. Classical comparators (LR, XGBoost, random forest) on the identical splits.

# Cohort A: reproduce the LLM split (same filtering and train_test_split call).
rows = [{"idx": i, "label": l} for i, l in zip(xl.index, xl.label)]
tr_rows, ev_rows = train_test_split(rows, test_size=0.2, stratify=[r["label"] for r in rows], random_state=42)
xa_tr = xl.loc[[r["idx"] for r in tr_rows]].copy()
xa_ev = xl.loc[[r["idx"] for r in ev_rows]].copy()
# Main analysis: the language models and the comparators receive the same structured admission variables (the
# English TabLLM-style text of build_cohortA_text_en.py).
A_FEATS = ["age", "female", "size", "Gew_initial", "RRsys_Aufn", "RRdia_Aufn", "HF_Aufn", "SpO2_Aufn", "AF_Aufn",
           "Heart failure", "CKD", "aHT", "diabetes", "pH_Aufn", "pO2_Aufn", "pCO2_Aufn", "HCO3_Aufn", "HB_Aufn",
           "CRP_Aufn", "eGFR_Aufn"]
print("Cohort A comparator variables, missing values (training/evaluation):",
      {c: (int(xa_tr[c].isna().sum()), int(xa_ev[c].isna().sum())) for c in A_FEATS if xl[c].isna().any() or xa_tr[c].isna().any()})


LOG_VARS = ["baseline_creatinine", "admit_creatinine", "bun", "bun_creat_ratio"]
TUNED_FILE = RES / "tuned_hyperparameters.json"


def _log_labs(X):
    X = X.copy(); X[LOG_VARS] = np.log(X[LOG_VARS]); return X


def spline_lr(cols):
    """Prespecified logistic regression: log-transformed creatinine, BUN and BUN/creatinine ratio, cubic
    B-splines (4 knots at quantiles) for every continuous predictor, standardised, L2 penalty C=1."""
    cont = [c for c in cols if c != "sex"]
    return make_pipeline(FunctionTransformer(_log_labs),
                         ColumnTransformer([("spl", SplineTransformer(n_knots=4, degree=3, knots="quantile"), cont)],
                                           remainder="passthrough"),
                         StandardScaler(), LogisticRegression(max_iter=5000))


def make_models(spec="default", tag=None, tr=None, cols=None):
    """Classical comparators.
    default  LR: sklearn default L2 (C=1.0); XGBoost and random forest with fixed, untuned settings
             (check_ml_baselines_real.py / check_ml_baselines_v5.py). Used in Cohort A, the simulation and as the
             untuned reference in Cohort B.
    tuned    (Cohort B) LR: prespecified log/spline model; XGBoost and random forest tuned by randomised search with
             3-fold cross-validation on the training set only (AUC), best settings cached in TUNED_FILE."""
    if spec == "default":
        return {"LR": LogisticRegression(max_iter=1000),
                "XGBoost": XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                                         eval_metric="logloss", n_jobs=N_JOBS, random_state=42),
                "Random forest": RandomForestClassifier(n_estimators=300, max_depth=8, n_jobs=N_JOBS, random_state=42)}
    cache = json.load(open(TUNED_FILE)) if TUNED_FILE.exists() else {}
    grids = {"XGBoost": (XGBClassifier(eval_metric="logloss", n_jobs=N_JOBS, random_state=42),
                         {"n_estimators": [200, 400, 800], "max_depth": [2, 3, 4, 6], "learning_rate": [0.02, 0.05, 0.1],
                          "subsample": [0.7, 0.85, 1.0], "colsample_bytree": [0.6, 0.8, 1.0],
                          "min_child_weight": [1, 5, 20]}, 20),
             "Random forest": (RandomForestClassifier(n_jobs=N_JOBS, random_state=42),
                               {"n_estimators": [300, 500], "max_depth": [6, 8, 12, 16, None],
                                "min_samples_leaf": [1, 5, 20, 50], "max_features": ["sqrt", 0.5]}, 10)}
    out = {"LR": spline_lr(cols)}
    for name, (est, grid, n_iter) in grids.items():
        key = f"{tag}|{name}"
        if key not in cache:
            rs = RandomizedSearchCV(est, grid, n_iter=n_iter, scoring="roc_auc", random_state=42, n_jobs=1,
                                    cv=StratifiedKFold(3, shuffle=True, random_state=42))
            rs.fit(tr[cols], tr["aki"])
            cache[key] = {k: (None if v is None else v) for k, v in rs.best_params_.items()}
            cache[key + "|cv_auc"] = float(rs.best_score_)
            json.dump(cache, open(TUNED_FILE, "w"), indent=1)
            print(f"[{tag}] tuned {name}: {cache[key]} (CV AUC {rs.best_score_:.3f})", flush=True)
        out[name] = clone(est).set_params(**cache[key])
    return out


def fit_classical(tr, ev, cols, key, boot=True, impute=False, spec="default", train_cv=False, tune_tag=None):
    """Fit LR, XGBoost and random forest on the identical split; report AUC (bootstrap CI), PR-AUC, Brier score and
    metrics at t=0.5 and at t=training-set event rate (fixed before looking at evaluation data).
    impute=True (Cohort A, missing height, weight, respiratory rate and blood gases): LR and random forest get
    training-set median imputation with missing-value indicators (LR also standardisation); XGBoost uses its
    native handling of missing values.
    train_cv=True: 5-fold cross-validated predictions on the training set (for cut-offs chosen on training data and
    for the calibration of the comparators' cut-offs)."""
    y = ev["aki"].values
    prev_t = tr["aki"].mean()
    out = {}
    for name, m in make_models(spec, tune_tag or key, tr, cols).items():
        if impute and name != "XGBoost":
            steps = [SimpleImputer(strategy="median", add_indicator=True)] + ([StandardScaler()] if name == "LR" else [])
            m = make_pipeline(*steps, m)
        p_cv = (cross_val_predict(clone(m), tr[cols], tr["aki"], cv=StratifiedKFold(5, shuffle=True, random_state=42),
                                  method="predict_proba")[:, 1] if train_cv else None)
        m.fit(tr[cols], tr["aki"])
        proba = m.predict_proba(ev[cols])[:, 1]
        if boot:
            auc, lo, hi = bootstrap_auc(y, proba)
        else:
            auc, lo, hi = roc_auc_score(y, proba), np.nan, np.nan
        out[name] = {"auc": auc, "auc_lo": lo, "auc_hi": hi, "threshold_prev": prev_t,
                     "prauc": average_precision_score(y, proba), "brier": brier_score_loss(y, proba),
                     "t05": classification_summary(*confusion_at(y, proba, 0.5)),
                     "tprev": classification_summary(*confusion_at(y, proba, prev_t)),
                     "roc": roc_curve(y, proba)[:2], "proba": proba, "proba_train_cv": p_cv,
                     "y_train": tr["aki"].values}
        print(f"[{key}] {name:>13}: AUC {auc:.3f} ({lo:.3f}–{hi:.3f}); PR-AUC {out[name]['prauc']:.3f}; "
              f"t_prev={prev_t:.3f} sens={out[name]['tprev']['sensitivity']:.3f} ppv={out[name]['tprev']['ppv']:.3f}",
              flush=True)
    return out


clf = {"A": fit_classical(xa_tr, xa_ev, A_FEATS, "A", impute=True, train_cv=True),
       "B10k": fit_classical(rs_tr, rs_ev, FEATURES, "B10k", spec="tuned", train_cv=True),
       "Bfull": fit_classical(rep_tr, rep_ev, FEATURES, "Bfull", spec="tuned", train_cv=True)}
# Untuned reference models in Cohort B (as in the first version of the manuscript): Supplementary Table
clf_default = {c: fit_classical(tr_, ev_, FEATURES, f"{c} default", boot=False)
               for c, tr_, ev_ in [("B10k", rs_tr, rs_ev), ("Bfull", rep_tr, rep_ev)]}
proba_a = clf["A"]["LR"]["proba"]
print("Cohort A — LR predicted probabilities of the AKI cases:",
      np.round(np.sort(proba_a[xa_ev["aki"].values == 1]), 3))

# 4b. Fine-tuned LLMs: deterministic re-evaluation (aki_validation_extra.py infer; run_reeval.sh).
# Every adapter was re-run with greedy decoding (do_sample=False). Besides the generated answer, the
# probability of "yes" at the first answer token, P(yes) = softmax(logit_yes, logit_no)[yes], was stored for
# every patient; it is a continuous score from which an AUC is computed (not a calibrated risk).
# Cohort A: English TabLLM-style input and Cohort B question (build_cohortA_text_en.py, train_aki_cohortA_en.py,
# run_cohortA_en.sh); final adapters after three epochs (no checkpoint selection). Main analysis "A": structured
# admission data only.
RE, VE, LMO = HOME / "validation_extra" / "reeval", HOME / "validation_extra", HOME / "lm" / "out"
NAME = {"tinyllama": "TinyLlama-1.1B", "qwen": "Qwen2.5-1.5B", "smollm2": "SmolLM2-1.7B"}
A_RUNS = [("TinyLlama-1.1B (no oversampling)", "tinyllama", 1), ("TinyLlama-1.1B", "tinyllama", 5),
          ("Qwen2.5-1.5B", "qwen", 5), ("SmolLM2-1.7B", "smollm2", 5)]
LLM_FILES = {**{("A", lab): RE / f"A_en_struct_{m}_os{o}.json" for lab, m, o in A_RUNS},
             **{("B10k", NAME[m]): LMO / f"s10k_{m}.json" for m in NAME},
             **{("Bfull", NAME[m]): LMO / f"full_{m}.json" for m in NAME}}
# training-set P(yes) (cut-offs chosen on training data, Platt recalibration); seeds 43 and 44 of Qwen2.5
LLM_TRAIN_FILES = {**{("Bfull", NAME[m]): LMO / f"full_{m}_train.json" for m in NAME},
                   **{("B10k", NAME[m]): LMO / f"s10k_{m}_train.json" for m in NAME},
                   **{("A", lab): RE / f"A_en_struct_{m}_os{o}_train.json" for lab, m, o in A_RUNS}}
SEED_FILES = {42: LMO / "full_qwen.json", 43: LMO / "full_qwen_seed43.json", 44: LMO / "full_qwen_seed44.json"}
EVAL_Y = {"B10k": rs_ev["aki"].values, "Bfull": rep_ev["aki"].values}


def load_llm(path, y_ref=None):
    """Greedy answer counts, label vector and P(yes); checks the patient order against the structured file."""
    r = json.load(open(path))
    y = np.array([1 if l in (1, "yes") else 0 for l in r["label"]])
    if y_ref is not None:
        assert len(y) == len(y_ref) and (y == y_ref).all(), f"order mismatch: {path}"
    return r, y, np.array(r["p_yes"])


llm_counts, llm_proba = {}, {}
for (cohort, label), path in LLM_FILES.items():
    r, y, p = load_llm(path, EVAL_Y.get(cohort))
    llm_counts[(cohort, label)] = (r["tp"], r["fp"], r["tn"], r["fn"])
    llm_proba[(cohort, label)] = (y, p)
    if cohort in ("B10k", "Bfull"):                    # patient order identical to the structured files
        ref = (rs_ev if cohort == "B10k" else rep_ev)["Global ICU Stay ID"].astype(str).tolist()
        assert r["id"] == ref, f"id order mismatch {path}"
llm_train = {}                                         # training-set P(yes), where available
for (cohort, label), path in LLM_TRAIN_FILES.items():
    if path.exists():
        r = json.load(open(path)); llm_train[(cohort, label)] = (np.array(r["label"]), np.array(r["p_yes"]))
print("training-set P(yes) available for:", sorted(llm_train))
# Cohort A: same evaluation patients as the classical models (identical filtering and split)
for m, osf in [("tinyllama", 1), ("tinyllama", 5), ("qwen", 5), ("smollm2", 5)]:
    for f in (f"cohortA_en_struct_result_{m}_os{osf}.json",):
        r = load_json(f)
        assert sorted(p["id"] for p in r["predictions"]) == sorted(str(i) for i in xa_ev["id"]), "split mismatch"
    for c in ("A",):
        ids = json.load(open(LLM_FILES[(c, next(l for l, mm, o in A_RUNS if mm == m and o == osf))]))["id"]
        assert ids == [str(i) for i in xa_ev["id"]] or sorted(ids) == sorted(str(i) for i in xa_ev["id"]), "order mismatch"



def delong(y, p1, p2):
    """DeLong test for two correlated AUCs on the same patients (fast midrank version, Sun & Xu 2014)."""
    y = np.asarray(y); pos, neg = y == 1, y == 0
    def comps(p):
        x, z = p[pos], p[neg]
        allr = stats.rankdata(np.r_[x, z]); rx = stats.rankdata(x); rz = stats.rankdata(z)
        v10 = (allr[:len(x)] - rx) / len(z); v01 = 1 - (allr[len(x):] - rz) / len(x)
        return v10.mean(), v10, v01
    a1, v10a, v01a = comps(np.asarray(p1)); a2, v10b, v01b = comps(np.asarray(p2))
    s10 = np.cov(np.vstack([v10a, v10b])); s01 = np.cov(np.vstack([v01a, v01b]))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / pos.sum() + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / neg.sum()
    z = (a1 - a2) / np.sqrt(var)
    return a1 - a2, 2 * stats.norm.sf(abs(z))


def youden_t(y, p):
    """Cut-off maximising sensitivity + specificity − 1."""
    fpr, tpr, thr = roc_curve(y, p)
    return thr[np.argmax(tpr - fpr)]


def crossfit_youden(y, p, k=5, seed=42):
    """Youden cut-off chosen on k−1 folds of the evaluation set and applied to the remaining fold, so no patient
    is classified with a cut-off chosen on that patient. Returns pooled counts and the range of cut-offs."""
    y = np.asarray(y); p = np.asarray(p); pred = np.zeros(len(y), bool); ts = []
    for a, b in StratifiedKFold(k, shuffle=True, random_state=seed).split(p, y):
        t = youden_t(y[a], p[a]); ts.append(t); pred[b] = p[b] >= t
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    tn = int((~pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
    return (tp, fp, tn, fn), min(ts), max(ts)


COHORT_LABEL = {"A": "A: Hospital", "B10k": "B: 10 000-patient sample", "Bfull": "B: full cohort"}
perf_rows = []
_skipped = False
for (cohort, model), c in llm_counts.items():
    if cohort != "A" and not _skipped:
        # An exploratory Cohort A analysis with the free-text admission note (four models, n=60), no longer reported,
        # drew its bootstrap samples at this point. The same draws are skipped so that every reported bootstrap CI is
        # identical to the submitted version (the number of draws does not depend on the data).
        for _ in range(4 * N_BOOT):
            RNG.integers(0, len(xa_ev), len(xa_ev))
        _skipped = True
    auc, lo, hi = bootstrap_auc(*llm_proba[(cohort, model)])
    perf_rows.append({"cohort": cohort, "model": model, "type": "LLM", "auc": auc, "auc_lo": lo, "auc_hi": hi,
                      "prauc": average_precision_score(*llm_proba[(cohort, model)]), **classification_summary(*c)})
for cohort, models in clf.items():
    for name, r in models.items():
        for tk, tlab in [("t05", "t=0.5"), ("tprev", "t=prev.")]:
            perf_rows.append({"cohort": cohort, "model": f"{name} ({tlab})", "type": name, "auc": r["auc"],
                              "auc_lo": r["auc_lo"], "auc_hi": r["auc_hi"], "prauc": r["prauc"],
                              "threshold": 0.5 if tk == "t05" else r["threshold_prev"], **r[tk]})
perf = pd.DataFrame(perf_rows)
perf.to_csv(RES / "table2_classification.csv", index=False)
print(perf[["cohort", "model", "accuracy", "nir", "p_acc_vs_nir", "sensitivity", "ppv", "f1"]].round(3).to_string())

# Sensitivity of each classical model at the false-positive rate of each LLM (full Cohort B):
# compares the LLM operating point with the classical ROC curves at equal specificity.
op_rows = []
for m in ["TinyLlama-1.1B", "Qwen2.5-1.5B", "SmolLM2-1.7B"]:
    s_ = classification_summary(*llm_counts[("Bfull", m)])
    fpr_llm = 1 - s_["specificity"]
    row = {"model": m, "llm_fpr": fpr_llm, "llm_sensitivity": s_["sensitivity"]}
    for name in CLASSICAL:
        fpr_c, tpr_c = clf["Bfull"][name]["roc"]
        row[f"{name}_sensitivity_at_llm_fpr"] = float(np.interp(fpr_llm, fpr_c, tpr_c))
    op_rows.append(row)
op = pd.DataFrame(op_rows)
# Reverse direction: sensitivity of each LLM's P(yes) ROC curve at the false-positive rate of XGBoost at the
# training-prevalence threshold (i.e. what the LLM would detect if its threshold were moved to that point).
for i, m in enumerate(op.model):
    y, p = llm_proba[("Bfull", m)]
    fpr_l, tpr_l = roc_curve(y, p)[:2]
    fx = 1 - clf["Bfull"]["XGBoost"]["tprev"]["specificity"]
    op.loc[i, "xgb_tprev_fpr"] = fx
    op.loc[i, "xgb_tprev_sensitivity"] = clf["Bfull"]["XGBoost"]["tprev"]["sensitivity"]
    op.loc[i, "llm_sensitivity_at_xgb_tprev_fpr"] = float(np.interp(fx, fpr_l, tpr_l))
op.to_csv(RES / "llm_operating_points_vs_classical.csv", index=False)
print(op.round(4).to_string())

# Paired AUC comparisons (DeLong) of each LLM's P(yes) with XGBoost and logistic regression on the identical
# evaluation patients of Cohort B (Cohort A: six events, not tested).
dl_rows = []
for c in ["B10k", "Bfull"]:
    for m in NAME.values():
        y, p = llm_proba[(c, m)]
        for comp in ["LR", "XGBoost", "Random forest"]:
            d, pv = delong(y, p, clf[c][comp]["proba"])
            dl_rows.append({"cohort": c, "llm": m, "comparator": comp, "auc_diff": d, "p": pv})
delong_df = pd.DataFrame(dl_rows)
delong_df.to_csv(RES / "delong_llm_vs_classical.csv", index=False)
print(delong_df.round(4).to_string())

# Threshold analysis: every model at the event rate of the data it was trained on (fixed before the evaluation data
# are seen) and at a cross-fitted Youden cut-off. Oversampled Cohort A models saw 5 x positives during training.
_a_pos, _a_n = int(xa_tr["aki"].sum()), len(xa_tr)
TRAIN_RATE = {**{(c, "TinyLlama-1.1B (no oversampling)"): _a_pos / _a_n for c in ("A",)},
              **{(c, m): 5 * _a_pos / (_a_n + 4 * _a_pos) for c in ("A",) for m in NAME.values()},
              **{("B10k", m): rs_tr["aki"].mean() for m in NAME.values()},
              **{("Bfull", m): rep_tr["aki"].mean() for m in NAME.values()}}
thr_rows = []
# Youden cut-off chosen on the TRAINING data (language models: training-set P(yes); classical models: 5-fold
# cross-validated training-set predictions) and applied unchanged to the evaluation set.
for (c, m), (y, p_) in llm_proba.items():
    tr_ = TRAIN_RATE[(c, m)]
    thr_rows.append({"cohort": c, "model": m, "rule": "prev", "threshold": tr_, "t_min": tr_, "t_max": tr_,
                     **classification_summary(*confusion_at(y, p_, tr_))})
    if (c, m) in llm_train:
        ty = youden_t(*llm_train[(c, m)])
        thr_rows.append({"cohort": c, "model": m, "rule": "youden", "threshold": ty, "t_min": ty, "t_max": ty,
                         **classification_summary(*confusion_at(y, p_, ty))})
for c, models in clf.items():
    y = xa_ev["aki"].values if c == "A" else EVAL_Y[c]
    for name, r in models.items():
        s_ = r["tprev"]
        thr_rows.append({"cohort": c, "model": name, "rule": "prev", "threshold": r["threshold_prev"],
                         "t_min": r["threshold_prev"], "t_max": r["threshold_prev"],
                         **classification_summary(s_["tp"], s_["fp"], s_["tn"], s_["fn"])})
        ty = youden_t(r["y_train"], r["proba_train_cv"])
        thr_rows.append({"cohort": c, "model": name, "rule": "youden", "threshold": ty, "t_min": ty, "t_max": ty,
                         **classification_summary(*confusion_at(y, r["proba"], ty))})
thr = pd.DataFrame(thr_rows)
thr.to_csv(RES / "table3_thresholds.csv", index=False)
print(thr[["cohort", "model", "rule", "t_min", "t_max", "tp", "fp", "sensitivity", "specificity", "ppv", "accuracy"]].round(3).to_string())


# 4c. Calibration, precision-recall and decision curves (full Cohort B; TRIPOD+AI items 12e and 23).
# P(yes) is a two-token softmax, not a risk. It is recalibrated by Platt scaling (logistic regression on logit P(yes))
# fitted on the TRAINING-set P(yes) of the same adapter and applied unchanged to the evaluation set.
def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))


def cal_stats(y, p):
    lp = _logit(p)
    slope = sm.Logit(y, sm.add_constant(lp)).fit(disp=0).params[1]
    intercept = sm.GLM(y, np.ones((len(lp), 1)), offset=lp, family=sm.families.Binomial()).fit().params[0]
    return {"brier": brier_score_loss(y, p), "cal_intercept": float(intercept), "cal_slope": float(slope),
            "prauc": average_precision_score(y, p), "auc": roc_auc_score(y, p), "mean_pred": float(np.mean(p)),
            "event_rate": float(np.mean(y))}


def platt(c, m):
    """Recalibrated P(yes) on the evaluation set; None if the training-set P(yes) is not available."""
    if (c, m) not in llm_train:
        return None
    ty, tp_ = llm_train[(c, m)]
    lr_ = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(tp_).reshape(-1, 1), ty)
    return lr_.predict_proba(_logit(llm_proba[(c, m)][1]).reshape(-1, 1))[:, 1]


cal_rows, cal_curves = [], {}
for c in ["Bfull", "B10k"]:
    for m in NAME.values():
        y, p_ = llm_proba[(c, m)]
        cal_rows.append({"cohort": c, "model": m, "version": "P(yes), raw", **cal_stats(y, p_)})
        pr_ = platt(c, m)
        if pr_ is not None:
            cal_rows.append({"cohort": c, "model": m, "version": "P(yes), recalibrated", **cal_stats(y, pr_)})
            cal_curves[(c, m)] = pr_
    for name in CLASSICAL:
        y = (rep_ev if c == "Bfull" else rs_ev)["aki"].values
        cal_rows.append({"cohort": c, "model": name, "version": "predicted probability", **cal_stats(y, clf[c][name]["proba"])})
        if c in clf_default:
            cal_rows.append({"cohort": c, "model": f"{name} (untuned)", "version": "predicted probability",
                             **cal_stats(y, clf_default[c][name]["proba"])})
cal = pd.DataFrame(cal_rows)
cal.to_csv(RES / "table_calibration.csv", index=False)
print(cal.round(3).to_string())

# Recalibrated P(yes): cut-off chosen on the training data = Youden on the recalibrated training-set predictions is
# identical to Youden on raw P(yes) (monotone transformation), so the threshold table needs no extra rows.

# Decision curve analysis (full Cohort B): net benefit = TP/n − FP/n · pt/(1 − pt).
PT = np.round(np.arange(0.05, 0.51, 0.01), 2)


def net_benefit(y, p, pt):
    pred = p >= pt; n = len(y)
    return ((pred & (y == 1)).sum() - (pred & (y == 0)).sum() * pt / (1 - pt)) / n


y_full_ev = rep_ev["aki"].values
dca = {"Treat all": [np.mean(y_full_ev) - (1 - np.mean(y_full_ev)) * pt / (1 - pt) for pt in PT],
       "Treat none": [0.0] * len(PT)}
for m in NAME.values():
    if ("Bfull", m) in cal_curves:
        dca[f"{m} (recalibrated)"] = [net_benefit(y_full_ev, cal_curves[("Bfull", m)], pt) for pt in PT]
for name in CLASSICAL:
    dca[name] = [net_benefit(y_full_ev, clf["Bfull"][name]["proba"], pt) for pt in PT]
dca_df = pd.DataFrame(dca, index=PT).rename_axis("threshold")
dca_df.to_csv(RES / "table_dca.csv")
print(dca_df.loc[[0.1, 0.15, 0.2, 0.25, 0.3]].round(4).to_string())

# Seed variation (Qwen2.5, full Cohort B, seeds 42/43/44): AUC, generated answer, cut-off at the training event rate
seed_rows = []
for sd, f in SEED_FILES.items():
    if f.exists():
        r, y, p_ = load_llm(f, rep_ev["aki"].values)
        seed_rows.append({"seed": sd, "auc": roc_auc_score(y, p_), "prauc": average_precision_score(y, p_),
                          **{f"gen_{k}": v for k, v in classification_summary(r["tp"], r["fp"], r["tn"], r["fn"]).items()
                             if k in ("sensitivity", "specificity", "ppv")},
                          **{f"tprev_{k}": v for k, v in classification_summary(*confusion_at(y, p_, rep_tr.aki.mean())).items()
                             if k in ("sensitivity", "specificity", "ppv")}})
seeds = pd.DataFrame(seed_rows)
seeds.to_csv(RES / "table_seeds.csv", index=False)
print(seeds.round(4).to_string())

# Pre-training (zero-shot) probe of the untuned Qwen2.5 base model (run_lm2.sh): generated answers and the AUC of
# P(yes) on 2,000 real cases (evaluation set of the 10,000 sample) and 2,000 synthetic version 6 cases
# (run_zeroshot_v6.sh).
zs = {}
for k, f in {"real": LMO / "zeroshot_real.json", "synthetic": LMO / "zeroshot_synthetic_v6.json"}.items():
    if f.exists():
        r, y, p_ = load_llm(f, rs_ev["aki"].values if k == "real" else None)
        zs[k] = {"n": int(len(y)), "events": int(y.sum()), "pct_yes_predicted": 100 * (r["tp"] + r["fp"]) / len(y),
                 **dict(zip(["auc", "auc_lo", "auc_hi"], map(float, bootstrap_auc(y, p_))))}
print("Zero-shot probe:", zs)

# Training diagnostics: first logged training loss and non-finite gradient norms per run.
diag = []
for run, d in [*[(f"{c} {lab}", f"aki_cohortA_en_{inp}_{m}_os{o}") for c, inp in (("A", "struct"),)
                 for lab, m, o in [("TinyLlama (no OS)", "tinyllama", 1), ("TinyLlama", "tinyllama", 5),
                                   ("Qwen2.5", "qwen", 5), ("SmolLM2", "smollm2", 5)]],
               *[(f"{c} {NAME[m].split('-')[0]}", f"aki_lm_{d}_{m}") for c, d in (("B10k", "s10k"), ("Bfull", "full"))
                 for m in NAME]]:
    states = sorted((HOME / d).glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[1]))
    if states:
        log = json.load(open(states[-1]))["log_history"]
    elif (HOME / f"logs_{d}.txt").exists():         # Cohort B runs (no checkpoints): losses from the training log
        import ast
        log = [ast.literal_eval(m_) for m_ in re.findall(r"\{'loss'[^}]*\}", (HOME / f"logs_{d}.txt").read_text())]
        log = [dict({k_: float(v_) for k_, v_ in e.items()}, step=k + 1) for k, e in enumerate(log)]  # values logged as strings
    else:
        continue
    tl = [e for e in log if "loss" in e]
    diag.append({"run": run, "steps_logged_to": tl[-1]["step"] if tl else None,
                 "first_train_loss": tl[0]["loss"] if tl else None, "last_train_loss": tl[-1]["loss"] if tl else None,
                 "nan_grad_norm": sum(1 for e in tl if not np.isfinite(e.get("grad_norm", 0.0)))})
pd.DataFrame(diag).to_csv(RES / "training_diagnostics.csv", index=False)
print(pd.DataFrame(diag).to_string())

# 4d. Training versus evaluation sets (TRIPOD+AI item 20c) and performance by sex and age group in the full Cohort B
# (TRIPOD+AI items 14 and 23a). Uses its own random generator so that no earlier result changes.
def _summ(x, kind):
    x = pd.Series(x).dropna()
    if kind == "b":
        return f"{int(x.sum())} ({100 * x.mean():.1f}%)"
    return f"{x.median():.2f} ({x.quantile(.25):.2f}–{x.quantile(.75):.2f})" if x.median() < 10 else \
        f"{x.median():.0f} ({x.quantile(.25):.0f}–{x.quantile(.75):.0f})"


te_rows = []
for cname, tr_, ev_, spec in [("Cohort A", xa_tr, xa_ev, A_TABLE1 + [("aki", "AKI", "b")]),
                              ("Cohort B (full)", rep_tr.assign(female=1 - rep_tr["sex"],
                                                                baseline_creatinine_si=rep_tr["baseline_creatinine"] * 88.4,
                                                                admit_creatinine_si=rep_tr["admit_creatinine"] * 88.4,
                                                                bun_si=rep_tr["bun"] * 0.357),
                               rep_ev.assign(female=1 - rep_ev["sex"],
                                             baseline_creatinine_si=rep_ev["baseline_creatinine"] * 88.4,
                                             admit_creatinine_si=rep_ev["admit_creatinine"] * 88.4,
                                             bun_si=rep_ev["bun"] * 0.357),
                               [(v, l, "c") for v, l in LAB_ROWS[:1]] + [("female", "Female sex", "b")] +
                               [(v, l, "c") for v, l in LAB_ROWS[1:]] + [("aki", "AKI", "b")])]:
    te_rows.append({"Characteristic": cname, "Training": f"n={len(tr_):,}", "Evaluation": f"n={len(ev_):,}"})
    for var, lab, kind in spec:
        lab_ = lab + (", n (%)" if kind == "b" else ", median (IQR)")
        te_rows.append({"Characteristic": lab_, "Training": _summ(tr_[var], kind), "Evaluation": _summ(ev_[var], kind)})
pd.DataFrame(te_rows).to_csv(RES / "table_train_vs_eval.csv", index=False)

RNG_SUB = np.random.default_rng(2026)
SUB_MODELS = [(m, llm_proba[("Bfull", m)][1], TRAIN_RATE[("Bfull", m)]) for m in NAME.values()] + \
             [(n, clf["Bfull"][n]["proba"], clf["Bfull"][n]["threshold_prev"]) for n in CLASSICAL]
SUBGROUPS = [("Female", (1 - rep_ev["sex"]).values == 1), ("Male", rep_ev["sex"].values == 1),
             ("Age <65 years", rep_ev["age"].values < 65), ("Age ≥65 years", rep_ev["age"].values >= 65)]
sub_rows = []
for gname, mask in SUBGROUPS:
    yg = y_full_ev[mask]
    idx_b = [RNG_SUB.integers(0, mask.sum(), mask.sum()) for _ in range(N_BOOT)]   # 2 000, as for all AUCs
    for mname, p_all, t_ in SUB_MODELS:
        pg = p_all[mask]
        boots = [roc_auc_score(yg[b], pg[b]) for b in idx_b if 0 < yg[b].sum() < len(b)]
        cs = classification_summary(*confusion_at(yg, pg, t_))
        sub_rows.append({"subgroup": gname, "model": mname, "n": int(mask.sum()), "events": int(yg.sum()),
                         "auc": roc_auc_score(yg, pg), "auc_lo": np.percentile(boots, 2.5), "auc_hi": np.percentile(boots, 97.5),
                         "sensitivity": cs["sensitivity"], "ppv": cs["ppv"]})
sub_df = pd.DataFrame(sub_rows)
sub_df.to_csv(RES / "table_subgroups.csv", index=False)
print(sub_df.round(3).to_string())


# --- 5. Controlled simulation (Qwen2.5 only) -----------------------------------
# Simulation version 6 (estimate_sim_params_v6.py, simulate_scaling_data_v6.py, run_sim_v6.sh): data-generating
# parameters estimated on the training set of the revised Cohort B; full 3 x 3 grid (n = 100k/200k/400k x
# prevalence 5/10/20%) x 3 replicates, each with its own seed for data generation and split. Qwen2.5-1.5B was
# trained with the Cohort B pipeline (aki_validation_extra.py: final adapter after three epochs, greedy answer and
# P(yes)); its outputs are read from sim_v6_out/. The classical comparators (fixed untuned settings) are fitted on
# the identical synthetic training splits.
SIM_DIR, SIM_OUT = HOME / "sim_scaling_v6", HOME / "sim_v6_out"
SIM_SIZES, SIM_PREVS = [100000, 200000, 400000], [5, 10, 20]
SIM_REPS = [k for k in range(1, 10)
            if all((SIM_OUT / f"n{n}_p{p}_rep{k}.json").exists() for n in SIM_SIZES for p in SIM_PREVS)]
print("simulation v6 replicates found:", SIM_REPS)
simg_rows = []
for k in SIM_REPS:
    for n in SIM_SIZES:
        for p in SIM_PREVS:
            tag = f"n{n}_p{p}_rep{k}"
            tr = pd.read_csv(SIM_DIR / f"train_{tag}_structured.csv")
            ev = pd.read_csv(SIM_DIR / f"eval_{tag}_structured.csv")
            r, y, pq = load_llm(SIM_OUT / f"{tag}.json", ev["aki"].values)
            assert r["data"].endswith(f"eval_{tag}.json"), tag
            cm = fit_classical(tr, ev, FEATURES, f"v6 {tag}", boot=False)
            row = {"rep": k, "n_total": n, "prevalence": p / 100, "train_events": int(tr["aki"].sum()),
                   "qwen_auc": roc_auc_score(y, pq),
                   **{f"qwen_{kk}": v for kk, v in classification_summary(r["tp"], r["fp"], r["tn"], r["fn"]).items()}}
            # Same cut-offs for every model: generated answer / t=0.5, t=training event rate, cross-fitted Youden.
            SIM_KEYS = ["sensitivity", "specificity", "ppv", "tp", "fp"]
            qp = classification_summary(*confusion_at(y, pq, tr["aki"].mean()))
            qy_c, qy_lo, qy_hi = crossfit_youden(y, pq); qy = classification_summary(*qy_c)
            row.update({f"qwen_tprev_{kk}": qp[kk] for kk in SIM_KEYS})
            row.update({f"qwen_youden_{kk}": qy[kk] for kk in SIM_KEYS})
            row.update({"qwen_youden_t_min": qy_lo, "qwen_youden_t_max": qy_hi})
            for name in ["LR", "XGBoost", "Random forest"]:
                pre = name.split()[0].lower()
                row[f"{pre}_auc"] = cm[name]["auc"]
                for tk in ["t05", "tprev"]:
                    for kk in ["sensitivity", "sens_lo", "sens_hi", "specificity", "ppv", "tp", "events", "accuracy", "nir"]:
                        row[f"{pre}_{tk}_{kk}"] = cm[name][tk][kk]
                cy_c, cy_lo, cy_hi = crossfit_youden(y, cm[name]["proba"]); cy = classification_summary(*cy_c)
                row.update({f"{pre}_youden_{kk}": cy[kk] for kk in SIM_KEYS})
                row.update({f"{pre}_youden_t_min": cy_lo, f"{pre}_youden_t_max": cy_hi})
            simg_rows.append(row)
simg = pd.DataFrame(simg_rows)
simg["qwen_acc_minus_nir"] = simg["qwen_accuracy"] - simg["qwen_nir"]
simg.to_csv(RES / "table4_simulation.csv", index=False)

# Per-cell summary across replicates (mean, SD, min, max).
SUMMARY_COLS = ["qwen_sensitivity", "qwen_ppv", "qwen_acc_minus_nir", "qwen_auc", "lr_auc", "xgboost_auc", "random_auc",
                "lr_tprev_sensitivity", "xgboost_tprev_sensitivity", "random_tprev_sensitivity"] + \
               [f"{m}_{t}_{k}" for m in ("qwen", "lr", "xgboost", "random") for t in ("tprev", "youden")
                for k in ("sensitivity", "specificity", "ppv")] + \
               [f"{m}_t05_{k}" for m in ("lr", "xgboost", "random") for k in ("sensitivity", "specificity")]
simg_sum = simg.groupby(["n_total", "prevalence"])[SUMMARY_COLS].agg(["mean", "std", "min", "max"])
simg_sum.columns = [f"{c}_{st}" for c, st in simg_sum.columns]
simg_sum["n_reps"] = simg.groupby(["n_total", "prevalence"]).size()
simg_sum = simg_sum.reset_index()
simg_sum.to_csv(RES / "table4_simulation_summary.csv", index=False)
print(simg[["rep", "n_total", "prevalence", "qwen_tp", "qwen_events", "qwen_sensitivity", "qwen_ppv",
          "lr_auc", "xgboost_auc", "random_auc", "lr_tprev_sensitivity", "xgboost_tprev_sensitivity",
          "random_tprev_sensitivity"]].round(4).to_string())
print(simg_sum[["n_total", "prevalence", "n_reps", "qwen_sensitivity_mean", "qwen_sensitivity_min",
              "qwen_sensitivity_max"]].round(4).to_string())

# 5c. Additional validation (aki_validation_extra.py; run_validation_extra.sh). Qwen2.5 only, greedy answer and
# P(yes); classical comparators refitted on the identical training data and evaluated on the identical stays.
#   E1  simulation -> real: version 6 replicate-1 adapters and classical models trained on the synthetic training
#       sets, applied to the real Cohort B evaluation set
#   E2  prevalence enrichment: all Cohort B training events + random non-events (AKI 20%), same evaluation set
#   E3  leave-one-site-out: MIMIC (III + IV, one hospital) vs eICU-CRD (208 hospitals); training on the
#       training-split stays of one site, testing on the evaluation-split stays of either site
val_rows, val_proba = [], {}
site_tr = np.where(rep_tr["Source Dataset"] == "eICU-CRD", "eicu", "mimic")
site_ev = np.where(rep_ev["Source Dataset"] == "eICU-CRD", "eicu", "mimic")
SITE_NAME = {"mimic": "MIMIC", "eicu": "eICU-CRD"}


def val_add(exp, train, test, model, y, counts=None, p=None, threshold=None, boot=True):
    row = {"experiment": exp, "train": train, "test": test, "model": model, "threshold": threshold}
    if counts is not None:
        row.update(classification_summary(*counts))
    if p is not None:
        auc, lo, hi = bootstrap_auc(y, p) if boot else (roc_auc_score(y, p), np.nan, np.nan)
        row.update(auc=auc, auc_lo=lo, auc_hi=hi)
    val_rows.append(row)


def val_classical(exp, train, test, tr, ev, boot=True, spec="default"):
    """spec="tuned": comparators of the main Cohort B analysis (spline LR; XGBoost and random forest with the settings
    tuned on the full Cohort B training set, read from TUNED_FILE, not re-tuned on the validation training data)."""
    for name, r in fit_classical(tr, ev, FEATURES, f"{exp} {train}->{test}", boot=boot, spec=spec, tune_tag="Bfull").items():
        val_proba[(exp, train, test, name)] = r["proba"]
        for tk, t in [("t05", 0.5), ("tprev", r["threshold_prev"])]:
            s_ = r[tk]
            val_add(exp, train, test, f"{name} (t={'0.5' if tk == 't05' else 'prev.'})", None,
                    (s_["tp"], s_["fp"], s_["tn"], s_["fn"]), threshold=t)
            val_rows[-1].update(auc=r["auc"], auc_lo=r["auc_lo"], auc_hi=r["auc_hi"])


y_full = rep_ev["aki"].values
# Reference: full-cohort Qwen2.5 (trained on all sites), overall and per test site
r, y, p = load_llm(LMO / "full_qwen.json", y_full)
_PREV_TXT = f"All sites ({100 * rep_tr.aki.mean():.1f}%)"
val_add("Reference", _PREV_TXT, "All sites", "Qwen2.5-1.5B", y, (r["tp"], r["fp"], r["tn"], r["fn"]), p)
for site in ["mimic", "eicu"]:
    mk = site_ev == site; pred = np.array(r["pred"])[mk] == "yes"; ys = y[mk]
    val_add("Reference", _PREV_TXT, SITE_NAME[site], "Qwen2.5-1.5B", ys,
            (int((pred & (ys == 1)).sum()), int((pred & (ys == 0)).sum()), int((~pred & (ys == 0)).sum()),
             int((~pred & (ys == 1)).sum())), p[mk])
# E1
for pr in SIM_PREVS:
    for n in SIM_SIZES:
        tag = f"n{n}_p{pr}_rep1"
        r, y, p = load_llm(LMO / f"E1v6_n{n}_p{pr}.json", y_full)
        val_add("E1", f"Synthetic n={th(n)}, {pr}%", "All sites", "Qwen2.5-1.5B", y, (r["tp"], r["fp"], r["tn"], r["fn"]), p)
        val_add("E1", f"Synthetic n={th(n)}, {pr}%", "All sites", "Qwen2.5-1.5B (t=prev.)", y, confusion_at(y, p, pr / 100),
                p, threshold=pr / 100, boot=False)
        trs = pd.read_csv(SIM_DIR / f"train_{tag}_structured.csv")
        val_classical("E1", f"Synthetic n={th(n)}, {pr}%", "All sites", trs, rep_ev, boot=False)
# E2: enriched training set (prepare_reprodicu_lm_data.py), matched to the structured training rows by ICU stay ID
_e2_ids = [t["id"] for t in json.load(open(LM / "E2_train_enriched20.json"))]
_pos = {sid: k for k, sid in enumerate(rep_tr["Global ICU Stay ID"].astype(str))}
e2_idx = [_pos[sid] for sid in _e2_ids]
assert abs(rep_tr.iloc[e2_idx].aki.mean() - 0.2) < 1e-3
r, y, p = load_llm(LMO / "E2_qwen.json", y_full)
val_add("E2", "All sites, enriched (20%)", "All sites", "Qwen2.5-1.5B", y, (r["tp"], r["fp"], r["tn"], r["fn"]), p)
val_add("E2", "All sites, enriched (20%)", "All sites", "Qwen2.5-1.5B (t=prev.)", y, confusion_at(y, p, 0.2), p,
        threshold=0.2, boot=False)
val_proba[("E2", "All sites, enriched (20%)", "All sites", "Qwen2.5-1.5B")] = p
val_classical("E2", "All sites, enriched (20%)", "All sites", rep_tr.iloc[e2_idx], rep_ev, spec="tuned")
# E3
for src in ["mimic", "eicu"]:
    for tgt in ["mimic", "eicu"]:
        mk = site_ev == tgt
        r, y, p = load_llm(LMO / f"E3_{src}_on_{tgt}.json", y_full[mk])
        val_add("E3", SITE_NAME[src], SITE_NAME[tgt], "Qwen2.5-1.5B", y, (r["tp"], r["fp"], r["tn"], r["fn"]), p)
        _rate = rep_tr[site_tr == src]["aki"].mean()
        val_add("E3", SITE_NAME[src], SITE_NAME[tgt], "Qwen2.5-1.5B (t=prev.)", y, confusion_at(y, p, _rate), p,
                threshold=_rate, boot=False)
        val_proba[("E3", SITE_NAME[src], SITE_NAME[tgt], "Qwen2.5-1.5B")] = p
        val_classical("E3", SITE_NAME[src], SITE_NAME[tgt], rep_tr[site_tr == src], rep_ev[mk], spec="tuned")
val = pd.DataFrame(val_rows)
val.to_csv(RES / "table5_validation.csv", index=False)
print(val[["experiment", "train", "test", "model", "tp", "fp", "sensitivity", "ppv", "auc", "auc_lo", "auc_hi"]]
      .round(3).to_string())

# --- 6. Figure Generation --------------------------------------------------------
# Rule: NO bar charts. Dot plots with CIs and ROC curves.
# Layout for readability when placed at page width (6.5 in): figures are drawn about 8–10.5 in wide
# with 2 x 2 panel grids, so 13-pt labels print at roughly 8 pt.

# Figure 1 — study design schematic (8 in wide, short lines, 10-pt text -> ~8 pt at page width).
fig, ax = plt.subplots(figsize=(8, 8.6)); ax.axis("off"); ax.set_xlim(0, 12); ax.set_ylim(0, 12.9)


def box(x, y, w, h, text, fc, fs=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", fc=fc, ec="0.3", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.35)


light = [tuple(0.6 + 0.4 * np.array(c)) for c in palette]
box(0.1, 8.7, 3.8, 3.9, f"Cohort A\nSingle-centre hospital\nn={len(xl)}; AKI {xl.aki.mean():.1%}\n20 structured\nadmission variables", light[0])
box(4.1, 8.7, 3.8, 3.9, f"Cohort B\nreprodICU: MIMIC-III,\nMIMIC-IV, eICU-CRD\n10 000-patient sample\nand {th(len(rep))} full cohort\nAKI {rep.aki.mean():.1%}\n10 structured variables", light[2])
box(8.1, 8.7, 3.8, 3.9, "Simulation\nSemi-synthetic data\nn=100 000–400 000\nprevalence\n5%, 10%, 20%\n10 structured variables", light[4])
box(0.1, 4.1, 7.8, 3.6, "Binary task\nLoRA fine-tuning of TinyLlama-1.1B,\nQwen2.5-1.5B and SmolLM2-1.7B\non serialized text → generated 'yes'/'no'\nand probability of 'yes' (AUC)\n"
    "Comparators: logistic regression,\nXGBoost, random forest\n(threshold 0.5 and training event rate)", light[7])
box(8.1, 4.1, 3.8, 3.6, f"Qwen2.5-1.5B only\n3 × 3 grid,\n{len(SIM_REPS)} replicates;\nzero-shot probe;\ntransfer to\nreal Cohort B", light[4])
box(0.1, 0.2, 11.8, 2.9, "Stratified 80/20 train/evaluation split in every cohort;\nall models evaluated on the identical held-out set\n"
    "Endpoints: accuracy vs no-information rate, sensitivity, PPV\n(Wilson 95% CI), F1; AUC for all models (DeLong comparison)\n"
    "Cohort B, Qwen2.5: 20% prevalence enrichment; MIMIC ↔ eICU-CRD", "0.95")
for x0 in [2.0, 6.0, 10.0]:
    ax.annotate("", xy=(x0, 7.75), xytext=(x0, 8.65), arrowprops=dict(arrowstyle="->", color="0.3", lw=1.3))
for x0 in [6.0, 10.0]:
    ax.annotate("", xy=(x0, 3.15), xytext=(x0, 4.05), arrowprops=dict(arrowstyle="->", color="0.3", lw=1.3))
plt.savefig(FIG / "figure1_study_design.png", dpi=500, bbox_inches="tight"); plt.close()

# Larger type for the data figures (drawn ~10 in wide, printed at 6.5 in).
plt.rcParams.update({"font.size": 13, "axes.titlesize": 13.5, "axes.labelsize": 13,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 11.5})

# Proportions are plotted on their 0-1 scale but labelled in %, matching the text and tables (Figure 3: conventional ROC axes).
PCT_TICKS = FuncFormatter(lambda v, _: f"{100 * v:.0f}")

# Figure 2 — sensitivity, PPV (Wilson 95% CIs) and accuracy gain; 2 x 2 grid, shared legend in panel D position.
order_models = ["TinyLlama-1.1B", "Qwen2.5-1.5B", "SmolLM2-1.7B", "LR", "XGBoost", "Random forest"]
order_cohorts = ["A", "B10k", "Bfull"]
# Language models: generated answer and P(yes) at the training event rate; classical models at the training event rate
# (t=0.5 results are in Table 2).
fp2 = perf[perf.model.isin(order_models[:3] + [f"{m} (t=prev.)" for m in CLASSICAL])].copy()
fp2["model"] = fp2["model"].str.replace(" (t=prev.)", "", regex=False)
XT_LAB = {c: COHORT_LABEL[c].replace("10 000-patient sample", "10 000-patient\nsample") for c in COHORT_LABEL}
xt = {c: f"{XT_LAB[c]}\n(n={th(fp2[fp2.cohort==c].n.iloc[0])};\nAKI={th(fp2[fp2.cohort==c].events.iloc[0])})" for c in order_cohorts}
fig, axs = plt.subplots(2, 2, figsize=(10.5, 10))
offs = np.linspace(-0.33, 0.33, len(order_models))


def fig2_points(m, c):
    """(x shift, row, marker, filled) per model and cohort: language models as generated answer (filled circle) and at
    the training event rate (open diamond); classical models at the training event rate (open diamond)."""
    if m in CLASSICAL:
        r = fp2[(fp2.model == m) & (fp2.cohort == c)]
        return [] if r.empty else [(0.0, r.iloc[0], "D", False)]
    g = fp2[(fp2.model == m) & (fp2.cohort == c)]; t = thr[(thr.cohort == c) & (thr.model == m) & (thr.rule == "prev")]
    assert len(g) == 1 and len(t) == 1, (m, c)
    return [(-0.035, g.iloc[0], "o", True), (0.035, t.iloc[0], "D", False)]


for ax, (metric, lo, hi, title) in zip([axs[0, 0], axs[0, 1]],
                                       [("sensitivity", "sens_lo", "sens_hi", "a  Sensitivity (recall)"),
                                        ("ppv", "ppv_lo", "ppv_hi", "b  Positive predictive value")]):
    for j, m in enumerate(order_models):
        for i, c in enumerate(order_cohorts):
            for dx, r, mk, filled in fig2_points(m, c):
                x = i + offs[j] + dx
                if pd.isna(r[metric]):  # no positive predictions -> PPV undefined
                    ax.scatter(x, 0, marker="x", color=MODEL_COLORS[m], s=60, zorder=3)
                    continue
                ax.errorbar(x, r[metric], yerr=[[max(0, r[metric] - r[lo])], [max(0, r[hi] - r[metric])]], fmt=mk,
                            color=MODEL_COLORS[m], mfc=MODEL_COLORS[m] if filled else "white", mec=MODEL_COLORS[m],
                            mew=1.6, ms=7 if filled else 6.5, capsize=2.5, elinewidth=1.2, zorder=3 if filled else 4)
    ax.set_xticks(range(3)); ax.set_xticklabels([xt[c] for c in order_cohorts])
    ax.set_ylim(-0.03, 1.03); ax.yaxis.set_major_formatter(PCT_TICKS)
    ax.set_ylabel({"sensitivity": "Sensitivity, % (95% CI)", "ppv": "Positive predictive value, % (95% CI)"}[metric])
    ax.set_title(title, loc="left", fontweight="bold")
    sns.despine(ax=ax)
# Panel C: accuracy minus no-information rate with one-sided exact binomial test stars.
ax = axs[1, 0]
for j, m in enumerate(order_models):
    for i, c in enumerate(order_cohorts):
        for dx, r, mk, filled in fig2_points(m, c):
            x = i + offs[j] + dx; d = 100 * (r.accuracy - r.nir)
            ax.scatter(x, d, marker=mk, color=MODEL_COLORS[m] if filled else "white", edgecolor=MODEL_COLORS[m],
                       linewidth=1.6, s=55 if filled else 45, zorder=3)
            if r.p_acc_vs_nir < 0.05:                 # staggered heights so neighbouring stars do not merge
                ax.text(x, d + 1.3 + 2.6 * (j % 2), stars(r.p_acc_vs_nir), ha="center", fontsize=11)
ax.axhline(0, color="0.4", lw=1, ls="--")
ax.set_ylim(top=9)                                  # headroom for the significance stars
ax.set_xticks(range(3)); ax.set_xticklabels([xt[c] for c in order_cohorts])
ax.set_ylabel("Accuracy − NIR (percentage points)")
ax.set_title("c  Accuracy above majority-class baseline", loc="left", fontweight="bold"); sns.despine(ax=ax)
axs[1, 1].axis("off")
handles = [plt.Line2D([], [], marker="s", ls="", ms=10, color=MODEL_COLORS[m],
                      label="Logistic regression" if m == "LR" else m) for m in order_models]
handles += [plt.Line2D([], [], marker="o", ls="", ms=9, color="0.4", label="Generated answer\n(language models)"),
            plt.Line2D([], [], marker="D", ls="", ms=8, mfc="white", mec="0.4", mew=1.6, label="t = training event rate"),
            plt.Line2D([], [], marker="x", ls="", ms=9, color="0.3", label="No positive predictions\n(PPV undefined)")]
axs[1, 1].legend(handles=handles, loc="center", frameon=False, fontsize=12, labelspacing=1.0)
plt.tight_layout()
plt.savefig(FIG / "figure2_classification.png", dpi=500, bbox_inches="tight"); plt.close()

# Figure 3 — ROC curves of the LLMs (P(yes), solid) and classical models (dashed); 2 x 2 grid, shared legend.
LLMS = ["TinyLlama-1.1B", "Qwen2.5-1.5B", "SmolLM2-1.7B"]
fig, axs = plt.subplots(2, 2, figsize=(10.5, 10.5))
for ax, c in zip([axs[0, 0], axs[0, 1], axs[1, 0]], order_cohorts):
    for m in LLMS:
        y, p_ = llm_proba[(c, m)]; fpr, tpr = roc_curve(y, p_)[:2]
        rr = perf[(perf.cohort == c) & (perf.model == m)].iloc[0]
        ax.plot(fpr, tpr, color=MODEL_COLORS[m], lw=2.2, label=f"{m.split('-')[0]}: {rr.auc:.3f} ({rr.auc_lo:.3f}–{rr.auc_hi:.3f})")
        s = classification_summary(*llm_counts[(c, m)])
        ax.scatter(1 - s["specificity"], s["sensitivity"], color=MODEL_COLORS[m], s=80, edgecolor="black", zorder=5)
        s = confusion_at(y, p_, TRAIN_RATE[(c, m)]); s = classification_summary(*s)
        ax.scatter(1 - s["specificity"], s["sensitivity"], marker="D", facecolor="white", edgecolor=MODEL_COLORS[m],
                   linewidth=1.8, s=55, zorder=4)
    for name in CLASSICAL:
        r = clf[c][name]; fpr, tpr = r["roc"]
        ax.plot(fpr, tpr, color=MODEL_COLORS[name], lw=1.8, ls="--",
                label=f"{'LR' if name == 'LR' else 'RF' if name == 'Random forest' else name}: {r['auc']:.3f} ({r['auc_lo']:.3f}–{r['auc_hi']:.3f})")
        s = r["tprev"]
        ax.scatter(1 - s["specificity"], s["sensitivity"], marker="D", facecolor="white", edgecolor=MODEL_COLORS[name],
                   linewidth=1.8, s=55, zorder=4)
    ax.plot([0, 1], [0, 1], ls=":", color="0.6")
    n_ev = clf[c]["LR"]["t05"]["n"]; n_pos = clf[c]["LR"]["t05"]["events"]
    ax.set_title(f"{COHORT_LABEL[c]} (n={th(n_ev)}; AKI={th(n_pos)})")
    ax.text(-0.13, 1.06, "abc"[order_cohorts.index(c)], transform=ax.transAxes, fontsize=15, fontweight="bold", va="bottom")
    ax.set_xlabel("1 − specificity"); ax.set_ylabel("Sensitivity"); ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.legend(title="AUC (95% CI)", fontsize=9, title_fontsize=9.5, loc="lower right", frameon=True, labelspacing=0.3)
    sns.despine(ax=ax)
axs[1, 1].axis("off")
handles = ([plt.Line2D([], [], color=MODEL_COLORS[m], lw=2.5, label=f"{m} (P[yes])") for m in LLMS] +
           [plt.Line2D([], [], color=MODEL_COLORS[n], lw=2, ls="--", label=("Logistic regression (LR)" if n == "LR" else
            "Random forest (RF)" if n == "Random forest" else n)) for n in CLASSICAL] +
           [plt.Line2D([], [], marker="o", ls="", ms=9, color="0.5", markeredgecolor="black",
                       label="Generated answer\n(language model)"),
            plt.Line2D([], [], marker="D", ls="", ms=8, markerfacecolor="white", markeredgecolor="0.3",
                       label="Model at t = training\nevent rate"),
            plt.Line2D([], [], ls=":", color="0.6", label="Chance")])
axs[1, 1].legend(handles=handles, loc="center", frameon=False, fontsize=12, labelspacing=0.9)
plt.tight_layout(); plt.savefig(FIG / "figure3_roc_operating_points.png", dpi=500, bbox_inches="tight"); plt.close()

# Figure 5 — simulation (main grid): AUC (a-c, left column) and sensitivity at the training event rate (d-f, right
# column) with increasing sample size, one row per prevalence. All four models (Qwen2.5: P(yes)); points = replicates, lines = means of the three
# replicates (real-data AUCs are compared in the text). No tests: three replicates per cell.
def sim_col(pre, ck):
    return "qwen_sensitivity" if (pre == "qwen" and ck == "t05") else f"{pre}_{ck}_sensitivity"
xlog = {n: np.log2(n / SIM_SIZES[0]) for n in SIM_SIZES}            # 0, 1, 2 -> doubling steps
SER4 = [("Qwen2.5-1.5B", "qwen"), ("LR", "lr"), ("XGBoost", "xgboost"), ("Random forest", "random")]
ROWS4 = [("AUC", lambda pre: f"{pre}_auc", 1, (0.66, 0.74)),
         ("Sensitivity, %", lambda pre: sim_col(pre, "tprev"), 100, (0, 100))]
fig, axs = plt.subplots(3, 2, figsize=(12, 13), sharey="col")
for r, (ylab, colf, scale, ylim) in enumerate(ROWS4):
    for c, prv in enumerate(SIM_PREVS):
        ax = axs[c, r]
        cell = simg[simg.prevalence == prv / 100]
        for j, (lab, pre) in enumerate(SER4):
            colr = MODEL_COLORS[lab]; col = colf(pre); off = (j - 1.5) * 0.05
            ax.scatter([xlog[n] + off for n in cell.n_total], scale * cell[col], s=26, color=colr, edgecolor=colr,
                       linewidth=1.1, alpha=0.8, zorder=2)
            m = scale * cell.groupby("n_total")[col].mean()
            ax.plot([xlog[n] + off for n in m.index], m.values, color=colr, lw=2, zorder=3)
        ax.set_xticks([xlog[n] for n in SIM_SIZES])
        ax.set_xticklabels([f"{th(n)}\n(n=3)" for n in SIM_SIZES])
        ax.set_xlim(-0.35, 2.35); ax.set_ylim(*ylim)
        ax.set_xlabel("Synthetic cohort size (80% training)" if c == len(SIM_PREVS) - 1 else "")
        ax.set_ylabel(ylab)
        ax.set_title(f"{'abcdef'[3 * r + c]}  {'AUC' if r == 0 else 'Sensitivity'}, prevalence {prv}%", loc="left",
                     fontweight="bold")
        sns.despine(ax=ax)
handles = ([plt.Line2D([], [], color=MODEL_COLORS[l], lw=3, label="Logistic regression" if l == "LR" else l)
            for l, _ in SER4])
plt.tight_layout(rect=(0, 0.04, 1, 1))
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=12, columnspacing=1.6)
plt.savefig(FIG / "figure5_simulation.png", dpi=500, bbox_inches="tight"); plt.close()

# Figure 6 — additional validation: AUC (a) and sensitivity (b) of Qwen2.5 and the classical models by experiment.
VAL_ROWS = [("Reference", _PREV_TXT, "All sites", "Full cohort\n(internal)"),
            ("E2", "All sites, enriched (20%)", "All sites", "Enriched\ntraining (20%)"),
            ("E3", "MIMIC", "MIMIC", "MIMIC → MIMIC"), ("E3", "MIMIC", "eICU-CRD", "MIMIC → eICU"),
            ("E3", "eICU-CRD", "eICU-CRD", "eICU → eICU"), ("E3", "eICU-CRD", "MIMIC", "eICU → MIMIC"),
            ("E1", None, "All sites", "Synthetic → real\n(9 models)")]
SER5 = [("Qwen2.5-1.5B", "Qwen2.5-1.5B")] + [(f"{c} (t=prev.)", c) for c in CLASSICAL]
MK6 = {"Qwen2.5-1.5B": "o", "LR": "s", "XGBoost": "D", "Random forest": "^"}
fig, axs = plt.subplots(1, 2, figsize=(12, 7.2), sharey=True)
off5 = np.linspace(-0.27, 0.27, len(SER5))
for i, (exp, trn, tst, lab) in enumerate(VAL_ROWS):
    for j, (mname, col) in enumerate(SER5):
        sub = val[(val.experiment == exp) & (val.test == tst) & (val.model == mname)]
        if exp == "Reference" and mname != "Qwen2.5-1.5B":            # classical reference = Table 2 (full cohort)
            r_ = clf["Bfull"][col]; sub = pd.DataFrame([{"auc": r_["auc"], "auc_lo": r_["auc_lo"], "auc_hi": r_["auc_hi"],
                                                        **r_["tprev"]}])
        elif trn is not None:
            sub = sub[sub.train == trn]
        if sub.empty:
            continue
        yy = i + off5[j]
        if len(sub) == 1:
            rr = sub.iloc[0]
            if not pd.isna(rr.auc_lo):
                axs[0].errorbar(rr.auc, yy, xerr=[[rr.auc - rr.auc_lo], [rr.auc_hi - rr.auc]], fmt=MK6[col],
                                color=MODEL_COLORS[col], ms=7, capsize=2.5)
            else:
                axs[0].scatter(rr.auc, yy, color=MODEL_COLORS[col], marker=MK6[col], s=45)
            axs[1].errorbar(rr.sensitivity, yy, xerr=[[rr.sensitivity - rr.sens_lo], [rr.sens_hi - rr.sensitivity]],
                            fmt=MK6[col], color=MODEL_COLORS[col], ms=7, capsize=2.5)
        else:                                                          # E1: nine models -> individual points
            axs[0].scatter(sub.auc, [yy] * len(sub), color=MODEL_COLORS[col], marker=MK6[col], s=30, alpha=0.8, edgecolor="black", linewidth=0.3)
            axs[1].scatter(sub.sensitivity, [yy] * len(sub), color=MODEL_COLORS[col], marker=MK6[col], s=30, alpha=0.8, edgecolor="black", linewidth=0.3)
ytl = []
for exp, trn, tst, lab in VAL_ROWS:
    sub = val[(val.experiment == exp) & (val.test == tst) & (val.model == "Qwen2.5-1.5B")]
    if trn is not None:
        sub = sub[sub.train == trn]
    ytl.append(f"{lab}\n(n={th(sub.n.iloc[0])}; AKI={th(sub.events.iloc[0])})")
axs[0].set_yticks(range(len(VAL_ROWS))); axs[0].set_yticklabels(ytl, fontsize=11); axs[0].invert_yaxis()
axs[0].set_xlim(0.645, 0.745)
axs[0].set_xlabel("AUC (95% CI)"); axs[0].set_title("a  Discrimination", loc="left", fontweight="bold")
# Qwen2.5 at the training event rate: open circles in panel b, one row above the filled generated-answer marker
for i, (exp, trn, tst, lab) in enumerate(VAL_ROWS):
    if exp == "Reference":
        sub = pd.DataFrame([classification_summary(*confusion_at(*llm_proba[("Bfull", "Qwen2.5-1.5B")],
                                                                 TRAIN_RATE[("Bfull", "Qwen2.5-1.5B")]))])
    else:
        sub = val[(val.experiment == exp) & (val.test == tst) & (val.model == "Qwen2.5-1.5B (t=prev.)")]
        if trn is not None:
            sub = sub[sub.train == trn]
    yy = i + off5[0] - 0.13
    if len(sub) == 1:
        rr = sub.iloc[0]
        axs[1].errorbar(rr.sensitivity, yy, xerr=[[rr.sensitivity - rr.sens_lo], [rr.sens_hi - rr.sensitivity]], fmt="o",
                        mfc="white", mec=MODEL_COLORS["Qwen2.5-1.5B"], color=MODEL_COLORS["Qwen2.5-1.5B"], ms=7, capsize=2.5)
    else:
        axs[1].scatter(sub.sensitivity, [yy] * len(sub), facecolor="white", edgecolor=MODEL_COLORS["Qwen2.5-1.5B"], s=28)
axs[1].xaxis.set_major_formatter(PCT_TICKS); axs[1].set_xlabel("Sensitivity, % (95% CI)"); axs[1].set_xlim(-0.03, 1.0)
axs[1].set_title("b  Sensitivity", loc="left", fontweight="bold")
for ax in axs:
    ax.grid(axis="y", visible=False); sns.despine(ax=ax)
fig.legend(handles=[plt.Line2D([], [], marker=MK6[c], ls="", ms=8, color=MODEL_COLORS[c],
                               label=("Qwen2.5-1.5B (a: P[yes]; b: generated answer)" if c == "Qwen2.5-1.5B" else
                                      ("Logistic regression" if c == "LR" else c) + " (b: t = training event rate)"))
                    for _, c in SER5] + [plt.Line2D([], [], marker="o", ls="", ms=8, mfc="white", mec=MODEL_COLORS["Qwen2.5-1.5B"],
                                                    label="Qwen2.5-1.5B (b: P[yes], t = training event rate)")],
           loc="lower center", ncol=2, fontsize=11, frameon=False, bbox_to_anchor=(0.6, -0.11))
plt.tight_layout(); plt.savefig(FIG / "figure6_validation.png", dpi=500, bbox_inches="tight"); plt.close()

# Figure 4 — calibration (deciles of predicted risk) and decision curves in the full Cohort B.
fig, axs = plt.subplots(1, 2, figsize=(12, 5.6))
ax = axs[0]
cal_sets = [(f"{m.split('-')[0]}, P(yes) raw", llm_proba[("Bfull", m)][1], MODEL_COLORS[m], ":", "o")
            for m in ["Qwen2.5-1.5B"]]
cal_sets += [(f"{m.split('-')[0]}, recalibrated", cal_curves[("Bfull", m)], MODEL_COLORS[m], "-", "o")
             for m in NAME.values() if ("Bfull", m) in cal_curves]
cal_sets += [(n if n != "LR" else "Logistic regression", clf["Bfull"][n]["proba"], MODEL_COLORS[n], "--", "D")
             for n in CLASSICAL]
for lab, p_, col, ls, mk in cal_sets:
    q = pd.qcut(p_, 10, duplicates="drop")
    g = pd.DataFrame({"p": p_, "y": y_full_ev}).groupby(q, observed=True).mean()
    ax.plot(g.p, g.y, ls=ls, marker=mk, color=col, ms=5, lw=1.8, label=lab)
lim = max(0.6, float(np.nanmax([np.max(x[1]) for x in cal_sets])) if False else 0.6)
ax.plot([0, 1], [0, 1], color="0.5", lw=1, ls="-", zorder=0)
ax.set_xlim(0, 0.55); ax.set_ylim(0, 0.55)
ax.xaxis.set_major_formatter(PCT_TICKS); ax.yaxis.set_major_formatter(PCT_TICKS)
ax.set_xlabel("Predicted risk, % (decile mean)"); ax.set_ylabel("Observed AKI, %")
ax.set_title("a  Calibration", loc="left", fontweight="bold"); ax.legend(frameon=False, fontsize=10)
ax = axs[1]
for col_ in dca_df.columns:
    if col_ == "Treat none":
        ax.plot(PT, dca_df[col_], color="0.2", lw=1, label="Treat none")
    elif col_ == "Treat all":
        ax.plot(PT, dca_df[col_], color="0.5", lw=1.2, ls="-.", label="Treat all")
    else:
        base = col_.replace(" (recalibrated)", "")
        ax.plot(PT, dca_df[col_], color=MODEL_COLORS[base], lw=2 if base in NAME.values() else 1.6,
                ls="-" if base in NAME.values() else "--",
                label=(base.split("-")[0] + ", recalibrated") if base in NAME.values()
                else ("Logistic regression" if base == "LR" else base))
ax.set_ylim(-0.01, max(0.02, float(dca_df.drop(columns=["Treat none"]).max().max()) * 1.15))
ax.set_xlim(PT[0], PT[-1]); ax.xaxis.set_major_formatter(PCT_TICKS)
ax.set_xlabel("Threshold probability, %"); ax.set_ylabel("Net benefit")
ax.set_title("b  Decision curves", loc="left", fontweight="bold"); ax.legend(frameon=False, fontsize=10)
sns.despine(); plt.tight_layout()
plt.savefig(FIG / "figure4_calibration_dca.png", dpi=500, bbox_inches="tight"); plt.close()

# restore default type size for anything plotted later
plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 11})

# --- 7. Export summary numbers for the manuscript ------------------------------
summary = {"clf": {c: {m: {k: v for k, v in r.items() if k not in ("roc", "proba")} for m, r in d.items()} for c, d in clf.items()},
           "cohort_sizes": {"A": len(xl), "A_aki": int(xl.aki.sum()),
                            "B": len(rep), "B_aki": int(rep.aki.sum()),
                            "B_sources": rep["Source Dataset"].value_counts().to_dict(),
                            "B_train": len(rep_tr), "B_eval": len(rep_ev), "B_train_aki": int(rep_tr.aki.sum()),
                            "B_eval_aki": int(rep_ev.aki.sum()), "B10k_train_aki": int(rs_tr.aki.sum()),
                            "B10k_eval_aki": int(rs_ev.aki.sum()), "A_train_aki": int(xa_tr.aki.sum()),
                            "A_eval_aki": int(xa_ev.aki.sum())},
           "zeroshot": zs, "llm_auc": {f"{c}|{m}": perf[(perf.cohort == c) & (perf.model == m)][["auc", "auc_lo", "auc_hi"]].iloc[0].to_dict()
                                        for (c, m) in llm_counts},
           "cohortA_aki_probs": sorted(map(float, proba_a[xa_ev["aki"].values == 1]))}
with open(RES / "summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
print("Done.")
