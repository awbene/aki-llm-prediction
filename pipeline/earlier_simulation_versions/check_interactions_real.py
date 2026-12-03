"""Prueft, ob es in der echten reprodICU-Kohorte signifikante Interaktionseffekte
gibt, die das additive LogReg-Modell (aus logreg_reprodicu_full.py) nicht erfasst."""
import itertools
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

FEATURE_COLS = [
    "age", "sex", "baseline_creatinine", "admit_creatinine",
    "bun", "bun_creat_ratio", "sodium", "potassium", "chloride", "bicarbonate",
]

train = pd.read_csv("/path/to/project/reprodicu_full_train_structured.csv")
eval_ = pd.read_csv("/path/to/project/reprodicu_full_eval_structured.csv")

# Standardisieren fuer numerisch stabile Interaktionsterme
means = train[FEATURE_COLS].mean()
stds = train[FEATURE_COLS].std()
train_z = (train[FEATURE_COLS] - means) / stds
eval_z = (eval_[FEATURE_COLS] - means) / stds

# --- Baseline: rein additiv ---
model_add = LogisticRegression(max_iter=1000).fit(train_z, train["aki"])
auc_add = roc_auc_score(eval_["aki"], model_add.predict_proba(eval_z)[:, 1])
print(f"Additiv (nur Haupteffekte): AUC = {auc_add:.4f}")

# --- Klinisch plausible Interaktionen einzeln testen (statsmodels fuer p-Werte) ---
candidate_pairs = [
    ("bicarbonate", "baseline_creatinine"),
    ("bicarbonate", "bun"),
    ("age", "baseline_creatinine"),
    ("age", "bicarbonate"),
    ("potassium", "bicarbonate"),
    ("chloride", "bicarbonate"),
    ("bun_creat_ratio", "bicarbonate"),
    ("sodium", "chloride"),
    ("age", "bun"),
    ("baseline_creatinine", "bun"),
]

print("\n=== Einzelne Interaktionsterme (je zusaetzlich zum additiven Modell) ===")
sig_pairs = []
for a, b in candidate_pairs:
    X = train_z.copy()
    X[f"{a}_x_{b}"] = train_z[a] * train_z[b]
    X_sm = sm.add_constant(X)
    m = sm.Logit(train["aki"], X_sm).fit(disp=0)
    coef = m.params[f"{a}_x_{b}"]
    p = m.pvalues[f"{a}_x_{b}"]
    flag = "***" if p < 0.001 else ("*" if p < 0.05 else "")
    print(f"{a} x {b}: coef={coef:+.4f}  p={p:.4g}  {flag}")
    if p < 0.05:
        sig_pairs.append((a, b))

# --- Volles Modell mit allen signifikanten Interaktionen ---
if sig_pairs:
    X_train = train_z.copy()
    X_eval = eval_z.copy()
    for a, b in sig_pairs:
        X_train[f"{a}_x_{b}"] = train_z[a] * train_z[b]
        X_eval[f"{a}_x_{b}"] = eval_z[a] * eval_z[b]
    model_int = LogisticRegression(max_iter=1000).fit(X_train, train["aki"])
    auc_int = roc_auc_score(eval_["aki"], model_int.predict_proba(X_eval)[:, 1])
    print(f"\nMit {len(sig_pairs)} signifikanten Interaktionen: AUC = {auc_int:.4f}  "
          f"(Delta vs. additiv: {auc_int - auc_add:+.4f})")
else:
    print("\nKeine der getesteten Interaktionen war signifikant (p<0.05).")
