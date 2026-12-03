"""LogReg, XGBoost und Random Forest auf allen 9 v5-Zellen (3 Fallzahlen x 3
Praevalenzen, je 1 Wiederholung) -- klassische ML-Baselines als Kontrast zum
LoRA-Finetuning mit generativem Ja/Nein-Format."""
import itertools
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from xgboost import XGBClassifier

FEATURE_COLS = [
    "age", "sex", "baseline_creatinine", "admit_creatinine",
    "bun", "bun_creat_ratio", "sodium", "potassium", "chloride", "bicarbonate",
]
SIZES = [100_000, 200_000, 400_000]
PREVS = [5, 10, 20]

results = {}
for size, prev in itertools.product(SIZES, PREVS):
    tag = f"n{size}_p{prev}_rep3"
    train = pd.read_csv(f"/path/to/project/sim_scaling_v5/train_{tag}_structured.csv")
    eval_ = pd.read_csv(f"/path/to/project/sim_scaling_v5/eval_{tag}_structured.csv")
    X_train, y_train = train[FEATURE_COLS], train["aki"]
    X_eval, y_eval = eval_[FEATURE_COLS], eval_["aki"]

    cell = {}
    for name, model in [
        ("logreg", LogisticRegression(max_iter=1000)),
        ("xgboost", XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1,
                                   eval_metric="logloss", n_jobs=-1, random_state=42)),
        ("random_forest", RandomForestClassifier(n_estimators=300, max_depth=8,
                                                  n_jobs=-1, random_state=42)),
    ]:
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_eval)[:, 1]
        auc = roc_auc_score(y_eval, proba)

        def metrics_at(thresh):
            pred = (proba >= thresh).astype(int)
            tp = int(((pred == 1) & (y_eval == 1)).sum()); fp = int(((pred == 1) & (y_eval == 0)).sum())
            tn = int(((pred == 0) & (y_eval == 0)).sum()); fn = int(((pred == 0) & (y_eval == 1)).sum())
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            acc = (tp + tn) / len(y_eval)
            return {"threshold": float(thresh), "accuracy": acc, "precision": prec,
                    "recall": rec, "tp": tp, "fp": fp, "tn": tn, "fn": fn}

        m05 = metrics_at(0.5)
        fpr, tpr, thresholds = roc_curve(y_eval, proba)
        youden_idx = np.argmax(tpr - fpr)
        m_youden = metrics_at(thresholds[youden_idx])

        cell[name] = {"auc": auc, "at_0.5": m05, "at_youden": m_youden}
        print(f"n={size:>7} p={prev:>2}% {name:>13}: AUC={auc:.3f}  "
              f"@0.5 Rec={m05['recall']:.1%} Prec={m05['precision']:.1%}  "
              f"@Youden(thr={thresholds[youden_idx]:.3f}) Rec={m_youden['recall']:.1%} "
              f"Prec={m_youden['precision']:.1%}", flush=True)
    results[tag] = cell

with open("/path/to/project/sim_scaling_v5_ml_baselines_rep3.json", "w") as f:
    json.dump(results, f, indent=2)
print("\nGespeichert: /path/to/project/sim_scaling_v5_ml_baselines_rep3.json")
