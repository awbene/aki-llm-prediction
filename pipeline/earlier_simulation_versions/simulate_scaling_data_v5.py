"""
Version 5: volles Fallzahl x Praevalenz-Gitter. Gleiche DGP-Struktur wie v2/v3/v4
(log-normale Verteilungen + 8 empirisch signifikante Interaktionsterme), aber
diesmal alle 3 zuvor in v1 verwendeten Fallzahlen (100T/200T/400T) gekreuzt mit
3 Praevalenzen (5%/10%/20%), je 1 Wiederholung (9 Zellen total).

Zweck: v3 (n=100.000, 20%) und v4 (n=100.000, 10%) zeigten einen graduellen
Uebergang zwischen Kollaps (5%) und echtem Signal (20%) -- aber nur bei einer
einzigen Fallzahl. Dieses Gitter prueft, ob sich der Kollaps bei gleicher
relativer Praevalenz durch groessere absolute Fallzahl (mehr positive Faelle in
absoluten Zahlen) verschieben laesst, oder ob er ausschliesslich von der
relativen Praevalenz abhaengt. Zusaetzlich werden fuer jede Zelle klassische
ML-Baselines (LogReg, XGBoost, Random Forest) mitgefuehrt (siehe
check_ml_baselines_v5.py), da diese Methoden erwartungsgemaess robust gegenueber
Klassenungleichgewicht sein sollten -- ein Kontrast zum LoRA-Finetuning mit
generativem Ja/Nein-Format.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.model_selection import train_test_split as sk_split

SIZES = [100_000, 200_000, 400_000]
PREVALENCES = [0.05, 0.10, 0.20]
N_REPS = 1
BASE_SEED = 5050
N_SITES = 3
SITE_EFF_SD = 0.35

OUT_DIR = "/path/to/project/sim_scaling_v5"
os.makedirs(OUT_DIR, exist_ok=True)

FEATURE_COLS = [
    "age", "sex", "baseline_creatinine", "admit_creatinine",
    "bun", "bun_creat_ratio", "sodium", "potassium", "chloride", "bicarbonate",
]

MEANS = {
    "age": 63.277343, "sex": 0.540683, "baseline_creatinine": 1.225527,
    "admit_creatinine": 1.239623, "bun": 24.980565, "bun_creat_ratio": 21.440968,
    "sodium": 138.128984, "potassium": 4.087203, "chloride": 104.286118,
    "bicarbonate": 23.847778,
}
STDS = {
    "age": 17.528146, "sex": 0.498344, "baseline_creatinine": 1.050862,
    "admit_creatinine": 1.097389, "bun": 28.259584, "bun_creat_ratio": 22.701548,
    "sodium": 6.329966, "potassium": 0.548373, "chloride": 6.063957,
    "bicarbonate": 4.613605,
}

MAIN_COEF = {
    "age": 0.00390, "sex": -0.02215, "baseline_creatinine": 0.20059,
    "admit_creatinine": 0.09020, "bun": 0.09490, "bun_creat_ratio": -0.04979,
    "sodium": 0.05376, "potassium": 0.00181, "chloride": -0.17899,
    "bicarbonate": -0.31278,
}
INTERACTIONS = [
    ("bicarbonate", "baseline_creatinine", 0.01610),
    ("bicarbonate", "bun", 0.02549),
    ("age", "baseline_creatinine", -0.04316),
    ("age", "bicarbonate", 0.02662),
    ("chloride", "bicarbonate", -0.08420),
    ("sodium", "chloride", 0.02946),
    ("age", "bun", -0.10893),
    ("baseline_creatinine", "bun", -0.24720),
]

LATENT_VARS = ["age", "baseline_creatinine", "bun", "sodium", "potassium", "chloride", "bicarbonate"]
CORR = np.array([
    [1.00, 0.11, 0.21, 0.00, 0.10, -0.04, 0.06],
    [0.11, 1.00, 0.51, -0.07, 0.28, -0.08, -0.23],
    [0.21, 0.51, 1.00, -0.18, 0.23, -0.04, -0.12],
    [0.00, -0.07, -0.18, 1.00, -0.12, 0.56, 0.07],
    [0.10, 0.28, 0.23, -0.12, 1.00, -0.06, -0.13],
    [-0.04, -0.08, -0.04, 0.56, -0.06, 1.00, -0.36],
    [0.06, -0.23, -0.12, 0.07, -0.13, -0.36, 1.00],
])
SEX_PREV = 0.541


def lognormal_params(mean, std):
    sigma2 = np.log(1 + (std / mean) ** 2)
    mu = np.log(mean) - sigma2 / 2
    return mu, np.sqrt(sigma2)


CR_MU, CR_SIGMA = lognormal_params(MEANS["baseline_creatinine"], STDS["baseline_creatinine"])
BUN_MU, BUN_SIGMA = lognormal_params(MEANS["bun"], STDS["bun"])


def calibrate_b0(lp: np.ndarray, target_prev: float) -> float:
    f = lambda b0: np.mean(expit(b0 + lp)) - target_prev
    return brentq(f, -30, 30, xtol=1e-6)


def generate_cohort(nobs: int, prevalence: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    Z = rng.multivariate_normal(np.zeros(7), CORR, size=nobs)
    z = dict(zip(LATENT_VARS, Z.T))

    age = np.clip(np.round(z["age"] * STDS["age"] + MEANS["age"]), 18, 100)
    baseline_creatinine = np.clip(np.exp(z["baseline_creatinine"] * CR_SIGMA + CR_MU), 0.15, 20)
    bun = np.clip(np.exp(z["bun"] * BUN_SIGMA + BUN_MU), 2, 400)
    sodium = np.clip(z["sodium"] * STDS["sodium"] + MEANS["sodium"], 100, 180)
    potassium = np.clip(z["potassium"] * STDS["potassium"] + MEANS["potassium"], 2.0, 8.0)
    chloride = np.clip(z["chloride"] * STDS["chloride"] + MEANS["chloride"], 70, 140)
    bicarbonate = np.clip(z["bicarbonate"] * STDS["bicarbonate"] + MEANS["bicarbonate"], 5, 45)

    sex = rng.binomial(1, SEX_PREV, size=nobs)

    admit_creatinine = np.clip(
        baseline_creatinine * np.exp(rng.normal(0, 0.08, size=nobs)), 0.15, 20
    )
    bun_creat_ratio = np.clip(bun / baseline_creatinine, 0.5, 300)

    raw = {
        "age": age, "sex": sex, "baseline_creatinine": baseline_creatinine,
        "admit_creatinine": admit_creatinine, "bun": bun,
        "bun_creat_ratio": bun_creat_ratio, "sodium": sodium, "potassium": potassium,
        "chloride": chloride, "bicarbonate": bicarbonate,
    }

    zsc = {c: (raw[c] - MEANS[c]) / STDS[c] for c in FEATURE_COLS}

    lp = np.zeros(nobs)
    for c, coef in MAIN_COEF.items():
        lp += coef * zsc[c]
    for a, b, coef in INTERACTIONS:
        lp += coef * zsc[a] * zsc[b]

    site_id = rng.integers(0, N_SITES, size=nobs)
    site_effects = rng.normal(0, SITE_EFF_SD, size=N_SITES)
    lp += site_effects[site_id]

    b0 = calibrate_b0(lp, prevalence)
    y = rng.binomial(1, expit(b0 + lp))

    raw["aki"] = y
    return pd.DataFrame(raw)


def serialize(row) -> str:
    sex = "male" if row["sex"] == 1 else "female"
    parts = [
        f"The age is {row['age']:.0f} years.",
        f"The sex is {sex}.",
        f"The baseline serum creatinine before admission is {row['baseline_creatinine']:.2f} mg/dL.",
        f"The serum creatinine at admission is {row['admit_creatinine']:.2f} mg/dL.",
        f"The blood urea nitrogen (BUN) is {row['bun']:.1f} mg/dL.",
        f"The BUN-to-creatinine ratio is {row['bun_creat_ratio']:.1f}.",
        f"The serum sodium is {row['sodium']:.0f} mmol/L.",
        f"The serum potassium is {row['potassium']:.1f} mmol/L.",
        f"The serum chloride is {row['chloride']:.0f} mmol/L.",
        f"The serum bicarbonate is {row['bicarbonate']:.0f} mmol/L.",
    ]
    return " ".join(parts)


if __name__ == "__main__":
    import argparse
    _ap = argparse.ArgumentParser()
    _ap.add_argument("--rep", type=int, default=None,
                     help="nur diese Wiederholung erzeugen (Default: 1..N_REPS)")
    _reps = [_ap.parse_args().rep] if _ap.parse_args().rep else list(range(1, N_REPS + 1))
    for size in SIZES:
        for prev in PREVALENCES:
            for rep in _reps:
                seed = BASE_SEED * 1000 + size + round(prev * 1000) + rep
                df = generate_cohort(size, prev, seed)
                train_df, eval_df = sk_split(
                    df, test_size=0.2, stratify=df["aki"], random_state=seed
                )
                tag = f"n{size}_p{round(prev*100)}_rep{rep}"
                train_df.to_csv(f"{OUT_DIR}/train_{tag}_structured.csv", index=False)
                eval_df.to_csv(f"{OUT_DIR}/eval_{tag}_structured.csv", index=False)

                train_rows = [{"text": serialize(r), "label": "yes" if r["aki"] == 1 else "no"}
                              for _, r in train_df.iterrows()]
                eval_rows = [{"text": serialize(r), "label": "yes" if r["aki"] == 1 else "no"}
                             for _, r in eval_df.iterrows()]
                with open(f"{OUT_DIR}/train_{tag}.json", "w") as f:
                    json.dump(train_rows, f)
                with open(f"{OUT_DIR}/eval_{tag}.json", "w") as f:
                    json.dump(eval_rows, f)

                print(f"n={size:>7} p={prev:.0%} rep={rep}  train={len(train_df):>6} (aki={train_df['aki'].mean():.1%})  "
                      f"eval={len(eval_df):>6} (aki={eval_df['aki'].mean():.1%})")

    print("\nAlle Datensaetze gespeichert in", OUT_DIR)
