"""
Simulation version 6: parameters of the data-generating process estimated on the TRAINING set of the revised
Cohort B (24-hour landmark, one ICU stay per patient; lm/full_train_structured.csv). Same method as for version 5,
which used the original Cohort B extraction:
  marginals      mean and SD of every predictor; creatinine and BUN log-normal (mean/SD matched)
  dependence     Gaussian copula: Pearson correlation of the latent variables (log creatinine, log BUN, others raw)
  first vs median creatinine   SD of log(first / median creatinine) (version 5: fixed 0.08)
  outcome        logistic regression on standardized predictors (L2, C=1) with the main effects and those of ten
                 prespecified pairwise interactions that are significant (P < 0.05, each added singly to the additive
                 model, statsmodels Logit)
Output: sim_params_v6.json
"""
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

FEATURES = ["age", "sex", "baseline_creatinine", "admit_creatinine", "bun", "bun_creat_ratio", "sodium", "potassium",
            "chloride", "bicarbonate"]
LATENT = ["age", "baseline_creatinine", "bun", "sodium", "potassium", "chloride", "bicarbonate"]
PAIRS = [("bicarbonate", "baseline_creatinine"), ("bicarbonate", "bun"), ("age", "baseline_creatinine"),
         ("age", "bicarbonate"), ("potassium", "bicarbonate"), ("chloride", "bicarbonate"),
         ("bun_creat_ratio", "bicarbonate"), ("sodium", "chloride"), ("age", "bun"), ("baseline_creatinine", "bun")]

tr = pd.read_csv("/path/to/project/lm/full_train_structured.csv")
ev = pd.read_csv("/path/to/project/lm/full_eval_structured.csv")
means, stds = tr[FEATURES].mean(), tr[FEATURES].std()
z, zev = (tr[FEATURES] - means) / stds, (ev[FEATURES] - means) / stds

lat = tr[LATENT].copy()
lat["baseline_creatinine"] = np.log(lat["baseline_creatinine"]); lat["bun"] = np.log(lat["bun"])
corr = lat.corr().values
assert np.all(np.linalg.eigvalsh(corr) > 0)
admit_sd = float(np.log(tr["admit_creatinine"] / tr["baseline_creatinine"]).std())

add = LogisticRegression(max_iter=2000).fit(z, tr["aki"])
auc_add = roc_auc_score(ev["aki"], add.predict_proba(zev)[:, 1])
tests, sig = [], []
for a, b in PAIRS:
    X = z.copy(); X["ab"] = z[a] * z[b]
    m = sm.Logit(tr["aki"], sm.add_constant(X)).fit(disp=0)
    tests.append({"pair": [a, b], "coef": float(m.params["ab"]), "p": float(m.pvalues["ab"])})
    if m.pvalues["ab"] < 0.05:
        sig.append((a, b))
Xf, Xfe = z.copy(), zev.copy()
for a, b in sig:
    Xf[f"{a}*{b}"] = z[a] * z[b]; Xfe[f"{a}*{b}"] = zev[a] * zev[b]
full = LogisticRegression(max_iter=2000).fit(Xf, tr["aki"])
auc_int = roc_auc_score(ev["aki"], full.predict_proba(Xfe)[:, 1])
coef = dict(zip(Xf.columns, full.coef_[0]))

params = {
    "source": "lm/full_train_structured.csv (revised Cohort B, training split)", "n": int(len(tr)),
    "prevalence": float(tr["aki"].mean()),
    "means": {c: float(means[c]) for c in FEATURES}, "stds": {c: float(stds[c]) for c in FEATURES},
    "latent_vars": LATENT, "corr": np.round(corr, 4).tolist(), "sex_prev": float(tr["sex"].mean()),
    "admit_noise_sd": admit_sd,
    "main_coef": {c: float(coef[c]) for c in FEATURES},
    "interactions": [[a, b, float(coef[f"{a}*{b}"])] for a, b in sig],
    "interaction_tests": tests, "auc_additive_eval": float(auc_add), "auc_with_interactions_eval": float(auc_int)}
json.dump(params, open("/path/to/project/sim_params_v6.json", "w"), indent=1)
print(json.dumps({k: params[k] for k in ("n", "prevalence", "admit_noise_sd", "auc_additive_eval",
                                         "auc_with_interactions_eval")}, indent=1))
print("significant interactions:", [(a, b, round(c, 4)) for a, b, c in params["interactions"]])
print("main effects:", {k: round(v, 3) for k, v in params["main_coef"].items()})
