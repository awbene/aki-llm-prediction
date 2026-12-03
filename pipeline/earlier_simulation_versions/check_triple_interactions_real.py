"""Prueft, ob es in der echten reprodICU-Kohorte signifikante DREIFACH-Interaktionen
gibt, die ueber die bereits bekannten paarweisen Effekte (check_interactions_real.py)
hinausgehen. Kandidaten-Tripel werden aus den 6 Variablen gebildet, die bereits an
mindestens einer signifikanten paarweisen Interaktion beteiligt waren."""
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

means = train[FEATURE_COLS].mean()
stds = train[FEATURE_COLS].std()
train_z = (train[FEATURE_COLS] - means) / stds
eval_z = (eval_[FEATURE_COLS] - means) / stds

# Baseline 1: additiv
model_add = LogisticRegression(max_iter=1000).fit(train_z, train["aki"])
auc_add = roc_auc_score(eval_["aki"], model_add.predict_proba(eval_z)[:, 1])
print(f"Additiv (nur Haupteffekte): AUC = {auc_add:.4f}")

# Baseline 2: additiv + die 8 bekannten paarweisen Interaktionen (aus v2-DGP)
pair_terms = [
    ("bicarbonate", "baseline_creatinine"), ("bicarbonate", "bun"),
    ("age", "baseline_creatinine"), ("age", "bicarbonate"),
    ("chloride", "bicarbonate"), ("sodium", "chloride"),
    ("age", "bun"), ("baseline_creatinine", "bun"),
]
X_train_pairs = train_z.copy()
X_eval_pairs = eval_z.copy()
for a, b in pair_terms:
    X_train_pairs[f"{a}_x_{b}"] = train_z[a] * train_z[b]
    X_eval_pairs[f"{a}_x_{b}"] = eval_z[a] * eval_z[b]
model_pairs = LogisticRegression(max_iter=1000).fit(X_train_pairs, train["aki"])
auc_pairs = roc_auc_score(eval_["aki"], model_pairs.predict_proba(X_eval_pairs)[:, 1])
print(f"Additiv + 8 paarweise Interaktionen: AUC = {auc_pairs:.4f}  (Delta: {auc_pairs - auc_add:+.4f})")

# Kandidaten-Tripel: aus den 6 Variablen, die an >=1 signifikanter paarweiser
# Interaktion beteiligt waren (age, baseline_creatinine, bun, bicarbonate, chloride, sodium),
# klinisch plausible Dreier-Kombinationen.
candidate_triples = [
    ("age", "baseline_creatinine", "bun"),
    ("age", "bicarbonate", "bun"),
    ("bicarbonate", "baseline_creatinine", "bun"),
    ("age", "chloride", "bicarbonate"),
    ("chloride", "bicarbonate", "sodium"),
    ("age", "bicarbonate", "baseline_creatinine"),
    ("age", "sodium", "chloride"),
]

print("\n=== Einzelne Dreifach-Interaktionsterme (je zusaetzlich zum additiv+paarweise-Modell) ===")
sig_triples = []
for a, b, c in candidate_triples:
    X = X_train_pairs.copy()
    X[f"{a}_x_{b}_x_{c}"] = train_z[a] * train_z[b] * train_z[c]
    X_sm = sm.add_constant(X)
    m = sm.Logit(train["aki"], X_sm).fit(disp=0)
    coef = m.params[f"{a}_x_{b}_x_{c}"]
    p = m.pvalues[f"{a}_x_{b}_x_{c}"]
    flag = "***" if p < 0.001 else ("*" if p < 0.05 else "")
    print(f"{a} x {b} x {c}: coef={coef:+.4f}  p={p:.4g}  {flag}")
    if p < 0.05:
        sig_triples.append((a, b, c))

if sig_triples:
    X_train_full = X_train_pairs.copy()
    X_eval_full = X_eval_pairs.copy()
    for a, b, c in sig_triples:
        X_train_full[f"{a}_x_{b}_x_{c}"] = train_z[a] * train_z[b] * train_z[c]
        X_eval_full[f"{a}_x_{b}_x_{c}"] = eval_z[a] * eval_z[b] * eval_z[c]
    model_full = LogisticRegression(max_iter=1000).fit(X_train_full, train["aki"])
    auc_full = roc_auc_score(eval_["aki"], model_full.predict_proba(X_eval_full)[:, 1])
    print(f"\nMit {len(sig_triples)} signifikanten Dreifach-Interaktionen zusaetzlich: AUC = {auc_full:.4f}  "
          f"(Delta vs. additiv+paarweise: {auc_full - auc_pairs:+.4f})")
else:
    print("\nKeine der getesteten Dreifach-Interaktionen war signifikant (p<0.05).")
