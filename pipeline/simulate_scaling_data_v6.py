"""
Simulation version 6 (main simulation of the revised manuscript): full grid of three sample sizes (100,000, 200,000,
400,000) x three prevalences (5%, 10%, 20%) x three replicates. Data-generating process as in version 5 (Gaussian
copula, log-normal creatinine and BUN, logistic outcome with significant pairwise interactions, three random site
effects), but all parameters are estimated on the training set of the revised Cohort B (estimate_sim_params_v6.py ->
sim_params_v6.json), the noise between first and median creatinine is estimated from the data, and the text template
is that of the revised Cohort B. Each replicate generates new data and a new split from its own seed:
seed = BASE_SEED * 1000 + n + round(prevalence * 1000) + rep.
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
N_REPS = 3
BASE_SEED = 6060
N_SITES = 3
SITE_EFF_SD = 0.35

OUT_DIR = "/path/to/project/sim_scaling_v6"
os.makedirs(OUT_DIR, exist_ok=True)

FEATURE_COLS = [
    "age", "sex", "baseline_creatinine", "admit_creatinine",
    "bun", "bun_creat_ratio", "sodium", "potassium", "chloride", "bicarbonate",
]

P6 = json.load(open("/path/to/project/sim_params_v6.json"))     # estimate_sim_params_v6.py (revised Cohort B, training split)
MEANS, STDS = P6["means"], P6["stds"]
MAIN_COEF = P6["main_coef"]
INTERACTIONS = [tuple(x) for x in P6["interactions"]]
ADMIT_NOISE_SD = P6["admit_noise_sd"]
LATENT_VARS = ["age", "baseline_creatinine", "bun", "sodium", "potassium", "chloride", "bicarbonate"]
CORR = np.array(P6["corr"])
assert P6["latent_vars"] == LATENT_VARS
SEX_PREV = P6["sex_prev"]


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
        baseline_creatinine * np.exp(rng.normal(0, ADMIT_NOISE_SD, size=nobs)), 0.15, 20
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
    """Same template as the revised Cohort B (prepare_reprodicu_lm_data.py)."""
    return " ".join([
        f"The age is {row['age']:.0f} years.",
        f"The sex is {'male' if row['sex'] == 1 else 'female'}.",
        f"The median serum creatinine in the first 24 hours of the ICU stay is {row['baseline_creatinine']:.2f} mg/dL.",
        f"The first serum creatinine of the ICU stay is {row['admit_creatinine']:.2f} mg/dL.",
        f"The blood urea nitrogen (BUN) is {row['bun']:.1f} mg/dL.",
        f"The BUN-to-creatinine ratio is {row['bun_creat_ratio']:.1f}.",
        f"The serum sodium is {row['sodium']:.0f} mmol/L.",
        f"The serum potassium is {row['potassium']:.1f} mmol/L.",
        f"The serum chloride is {row['chloride']:.0f} mmol/L.",
        f"The serum bicarbonate is {row['bicarbonate']:.0f} mmol/L.",
    ])


if __name__ == "__main__":
    import argparse
    _ap = argparse.ArgumentParser()
    _ap.add_argument("--rep", type=int, default=None,
                     help="generate only this replicate (default: 1..N_REPS)")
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

    print("\nAll data sets saved in", OUT_DIR)
