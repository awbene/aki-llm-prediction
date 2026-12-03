"""
Semi-synthetische Skalierungs-Simulation, kalibriert auf die echte reprodICU-
AKI-Kohorte (136.943 Patient:innen, MIMIC-III+MIMIC-IV+eICU-CRD).

Design:
  - 7 korrelierte kontinuierliche Praediktoren (age, baseline_creatinine, bun,
    sodium, potassium, chloride, bicarbonate) via multivariater Normalverteilung,
    Momente/Korrelationen aus der echten Kohorte (BUN robust getrimmt, 1.-99.
    Perzentil, wegen Extremwerten in den Rohdaten).
  - admit_creatinine = baseline_creatinine + Rauschen (r~0.98 wie in echten Daten).
  - bun_creat_ratio = bun / baseline_creatinine (wie in der echten Vorverarbeitung
    berechnet, nicht separat gezogen).
  - sex unabhaengig Bernoulli(0.54).
  - Rauschen von Beginn an eingebaut: 3 "Standort"-Zufallseffekte (analog zu den
    3 echten Quelldatenbanken MIMIC-III/MIMIC-IV/eICU-CRD), Effekt ~ N(0, 0.35)
    -- identischer Mechanismus/SD wie der "logistic_complex"-DGP der bestehenden
    R-Simulationsstudie (n_centers-Zufallseffekt).
  - Linearer Praediktor nutzt die ECHTEN geschaetzten Koeffizienten aus der
    reprodICU-Logistik-Regression (logreg_reprodicu_full.py), Achsenabschnitt
    kalibriert auf 5.0% Praevalenz (wie real beobachtet).

Split: 80/20 Train/Test, stratifiziert -- identisch zur vorherigen LLM-Analyse
(train_aki_reprodicu_full.py), nicht der 50/50-Split der R-Simulation.
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit
from sklearn.model_selection import train_test_split as sk_split

SIZES = [100_000, 200_000, 400_000]
N_REPS = 3
BASE_SEED = 777
PREVALENCE = 0.050  # wie real beobachtet
N_SITES = 3
SITE_EFF_SD = 0.35  # identisch zum rand_eff der R-Simulation

OUT_DIR = "/path/to/project/sim_scaling"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Empirische Momente aus der echten reprodICU-Kohorte (reprodicu_aki_cohort.csv,
# n=136.943). BUN robust getrimmt (1.-99. Perzentil) wegen Extremwerten.
# Reihenfolge: age, baseline_creatinine, bun, sodium, potassium, chloride, bicarbonate
# ---------------------------------------------------------------------------
VAR_NAMES = ["age", "baseline_creatinine", "bun", "sodium", "potassium", "chloride", "bicarbonate"]
MEANS = np.array([63.27, 1.228, 24.17, 138.12, 4.088, 104.28, 23.84])
SDS = np.array([17.53, 1.056, 19.88, 6.31, 0.549, 6.06, 4.61])
CORR = np.array([
    #  age    basecr   bun    na     k      cl     bicarb
    [1.00,   0.11,   0.21,  0.00,  0.10, -0.04,  0.06],
    [0.11,   1.00,   0.51, -0.07,  0.28, -0.08, -0.23],
    [0.21,   0.51,   1.00, -0.18,  0.23, -0.04, -0.12],
    [0.00,  -0.07,  -0.18,  1.00, -0.12,  0.56,  0.07],
    [0.10,   0.28,   0.23, -0.12,  1.00, -0.06, -0.13],
    [-0.04, -0.08,  -0.04,  0.56, -0.06,  1.00, -0.36],
    [0.06,  -0.23,  -0.12,  0.07, -0.13, -0.36,  1.00],
])
SEX_PREV = 0.541

# Echte gefittete Logit-Koeffizienten (logreg_reprodicu_full.py, n=109.554 Training)
COEF = {
    "age": 0.0017, "sex": -0.0131, "baseline_creatinine": 0.0956,
    "admit_creatinine": 0.0338, "bun": -0.0057, "bun_creat_ratio": 0.0064,
    "sodium": 0.0076, "potassium": 0.0076, "chloride": -0.0270, "bicarbonate": -0.0615,
}


def calibrate_b0(lp: np.ndarray, target_prev: float) -> float:
    f = lambda b0: np.mean(expit(b0 + lp)) - target_prev
    return brentq(f, -30, 30, xtol=1e-6)


def generate_cohort(nobs: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    Sigma = np.diag(SDS) @ CORR @ np.diag(SDS)
    cont = rng.multivariate_normal(MEANS, Sigma, size=nobs)
    age = np.clip(np.round(cont[:, 0]), 18, 100)
    baseline_creatinine = np.clip(cont[:, 1], 0.1, 15)
    bun = np.clip(cont[:, 2], 1, 150)
    sodium = np.clip(cont[:, 3], 100, 180)
    potassium = np.clip(cont[:, 4], 2.0, 8.0)
    chloride = np.clip(cont[:, 5], 70, 140)
    bicarbonate = np.clip(cont[:, 6], 5, 45)

    sex = rng.binomial(1, SEX_PREV, size=nobs)

    # admit_creatinine: baseline + Rauschen, kalibriert auf r~0.98 wie real beobachtet
    admit_noise_sd = baseline_creatinine.std() * np.sqrt(1 / 0.98 ** 2 - 1)
    admit_creatinine = np.clip(
        baseline_creatinine + rng.normal(0, admit_noise_sd, size=nobs), 0.1, 15
    )

    bun_creat_ratio = np.clip(bun / baseline_creatinine, 0.5, 100)

    # Rauschen von Beginn an: 3 Standorteffekte (analog MIMIC-III/MIMIC-IV/eICU-CRD)
    site_id = rng.integers(0, N_SITES, size=nobs)
    site_effects = rng.normal(0, SITE_EFF_SD, size=N_SITES)
    site_eff = site_effects[site_id]

    lp = (
        COEF["age"] * age + COEF["sex"] * sex
        + COEF["baseline_creatinine"] * baseline_creatinine
        + COEF["admit_creatinine"] * admit_creatinine
        + COEF["bun"] * bun + COEF["bun_creat_ratio"] * bun_creat_ratio
        + COEF["sodium"] * sodium + COEF["potassium"] * potassium
        + COEF["chloride"] * chloride + COEF["bicarbonate"] * bicarbonate
        + site_eff
    )
    b0 = calibrate_b0(lp, PREVALENCE)
    y = rng.binomial(1, expit(b0 + lp))

    return pd.DataFrame({
        "age": age, "sex": sex, "baseline_creatinine": baseline_creatinine,
        "admit_creatinine": admit_creatinine, "bun": bun,
        "bun_creat_ratio": bun_creat_ratio, "sodium": sodium, "potassium": potassium,
        "chloride": chloride, "bicarbonate": bicarbonate, "site": site_id, "aki": y,
    })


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
    for size in SIZES:
        for rep in range(1, N_REPS + 1):
            seed = BASE_SEED * 1000 + size + rep
            df = generate_cohort(size, seed)
            train_df, eval_df = sk_split(
                df, test_size=0.2, stratify=df["aki"], random_state=seed
            )
            tag = f"n{size}_rep{rep}"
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

            print(f"n={size:>7} rep={rep}  train={len(train_df):>6} (aki={train_df['aki'].mean():.1%})  "
                  f"eval={len(eval_df):>6} (aki={eval_df['aki'].mean():.1%})")

    print("\nAlle Datensaetze gespeichert in", OUT_DIR)
