"""
Cohort B, revised design (response to review): 24-hour landmark, full KDIGO creatinine criteria, one ICU stay per
patient, no MIMIC-III/MIMIC-IV overlap.

Prediction time (landmark) = 24 h after ICU admission.
  Predictors   laboratory values from 0-24 h of the ICU stay (time relative to ICU admission):
               median serum creatinine, first serum creatinine, median BUN, sodium, potassium, chloride,
               bicarbonate; BUN-to-creatinine ratio; age; sex.
  Reference    lowest serum creatinine 0-24 h.
  Outcome      AKI (KDIGO creatinine criteria) after the landmark, >24 h to 7 days:
               any creatinine >= 1.5 x reference, or a rise >= 0.3 mg/dl within 48 h
               (compared with the lowest value in the preceding 48 h, including values before the landmark).
  Exclusions   (in this order) NWICU (bicarbonate not mapped) and MIMIC-III MetaVision/mixed stays (2008-2012; same
               hospital and period as MIMIC-IV); age <18 or >100 years; CKD stage 5 / ESKD; missing predictor in
               0-24 h; no serum creatinine after the landmark (ICU stay <24 h, death or discharge, or no measurement);
               AKI criteria already met within 0-24 h; implausible creatinine (<=0.1 or >15 mg/dl); all but the first
               eligible ICU stay of each patient.
Output: reprodicu_lm_cohort.csv (one row per patient) and reprodicu_lm_flow.json (participant flow).
"""
import json

import numpy as np
import pandas as pd
import polars as pl

P = "/path/to/project/reprodICU_output/reprodICU/"
OUT = "/path/to/project/reprodicu_lm_cohort.csv"
FLOW = "/path/to/project/reprodicu_lm_flow.json"
H = 3600
L = 24 * H                      # landmark
END = 7 * 24 * H                # end of outcome window
flow = []


def step(label, n):
    flow.append({"step": label, "n": int(n)})
    print(f"{label}: {n:,}", flush=True)


# --- stays and patient information --------------------------------------------------------------------------
pi = pl.read_parquet(P + "patient_information.parquet").select(
    "Global Person ID", "Global Hospital Stay ID", "Global ICU Stay ID", "Source Dataset", "Source Dataset Version",
    pl.col("Time Relative to First ICU Admission (seconds)").alias("t_first"),
    pl.col("Admission Age (years)").alias("age"), pl.col("Gender").alias("sex"),
    pl.col("ICU Length of Stay (days)").alias("icu_los"), pl.col("Mortality in ICU").alias("icu_death"),
    pl.col("Mortality in Hospital").alias("hosp_death"))
step("ICU stays in reprodICU", len(pi))
pi = pi.filter(pl.col("Source Dataset") != "NWICU")
step("after excluding NWICU (bicarbonate not mapped)", len(pi))
pi = pi.filter(~((pl.col("Source Dataset") == "MIMIC-III") & (pl.col("Source Dataset Version") != "v1.4 (CareVue)")))
step("after excluding MIMIC-III MetaVision/mixed stays (overlap with MIMIC-IV)", len(pi))
pi = pi.filter((pl.col("age") >= 18) & (pl.col("age") <= 100))
step("after excluding age <18 or >100 years", len(pi))
dx = pl.scan_parquet(P + "diagnoses.parquet")
ckd5 = (dx.filter(pl.col("Diagnosis ICD-9 Code").str.starts_with("5856")
                  | pl.col("Diagnosis ICD-10 Code").str.starts_with("N186")
                  | pl.col("Diagnosis Description").str.to_lowercase().str.contains(
                      "end stage renal|esrd|stage 5 chronic kidney"))
        .select("Global Hospital Stay ID").unique().collect().to_series())
pi = pi.filter(~pl.col("Global Hospital Stay ID").is_in(ckd5))
step("after excluding CKD stage 5 / end-stage kidney disease", len(pi))

# --- laboratory values 0-7 days ------------------------------------------------------------------------------
cols = {"Creatinine": "creatinine", "Urea nitrogen": "bun", "Sodium": "sodium", "Potassium": "potassium",
        "Chloride": "chloride", "Bicarbonate": "bicarbonate"}
ex = [pl.col("Global ICU Stay ID"), pl.col("Time Relative to Admission (seconds)").alias("t")]
for c, s in cols.items():
    v = pl.col(c).struct.field("value")
    ex.append((pl.when(pl.col(c).struct.field("system") == "Serum or Plasma").then(v) if c == "Creatinine" else v)
              .alias(s))
ids = pi.select("Global ICU Stay ID")
labs = (pl.scan_parquet(P + "timeseries_labs.parquet").select(ex)
        .filter((pl.col("t") >= 0) & (pl.col("t") <= END))
        .join(ids.lazy(), on="Global ICU Stay ID", how="semi").collect())
pre = labs.filter(pl.col("t") <= L).sort("Global ICU Stay ID", "t")
feat = pre.group_by("Global ICU Stay ID").agg(
    pl.col("creatinine").drop_nulls().median().alias("baseline_creatinine"),
    pl.col("creatinine").drop_nulls().first().alias("admit_creatinine"),
    *[pl.col(s).drop_nulls().median().alias(s) for s in ["bun", "sodium", "potassium", "chloride", "bicarbonate"]])
d = pi.join(feat, on="Global ICU Stay ID", how="inner")
FEATS = ["age", "sex", "baseline_creatinine", "admit_creatinine", "bun", "sodium", "potassium", "chloride",
         "bicarbonate"]
d = d.drop_nulls(subset=FEATS)
step("after excluding stays with a missing predictor in the first 24 h", len(d))

# --- creatinine series: AKI before and after the landmark ----------------------------------------------------
cr = (labs.filter(pl.col("creatinine").is_not_null())
      .join(d.select("Global ICU Stay ID"), on="Global ICU Stay ID", how="semi")
      .select("Global ICU Stay ID", "t", "creatinine").sort("Global ICU Stay ID", "t").to_pandas())
res = {}
for sid, g in cr.groupby("Global ICU Stay ID", sort=False):
    t, c = g["t"].to_numpy(), g["creatinine"].to_numpy()
    pre_m = t <= L
    ref = c[pre_m].min()
    # rise >= 0.3 mg/dl relative to the lowest value in the preceding 48 h; ratio >= 1.5 x reference
    rise = np.array([c[j] - c[(t >= t[j] - 48 * H) & (t < t[j])].min() if ((t >= t[j] - 48 * H) & (t < t[j])).any()
                     else 0.0 for j in range(len(t))])
    crit = (rise >= 0.3) | (c >= 1.5 * ref)
    post = t > L
    res[sid] = {"ref_creatinine": ref, "aki_pre": bool(crit[pre_m].any()), "n_cr_post": int(post.sum()),
                "aki": int(crit[post].any()) if post.any() else None,
                "peak_creatinine": float(c[post].max()) if post.any() else None,
                "t_aki_h": float(t[post][crit[post]][0] / H) if post.any() and crit[post].any() else None}
r = pd.DataFrame.from_dict(res, orient="index").rename_axis("Global ICU Stay ID").reset_index()
df = d.to_pandas().merge(r, on="Global ICU Stay ID", how="inner")
df = df[df["n_cr_post"] > 0]
step("after excluding stays without serum creatinine after the landmark", len(df))
df = df[~df["aki_pre"]]
step("after excluding stays meeting AKI criteria within the first 24 h", len(df))
ok = df[["baseline_creatinine", "admit_creatinine", "ref_creatinine"]].gt(0.1).all(axis=1) & \
     df[["baseline_creatinine", "admit_creatinine", "ref_creatinine"]].le(15).all(axis=1)
df = df[ok]
step("after excluding implausible creatinine values", len(df))
df = df.sort_values(["Global Person ID", "t_first"]).groupby("Global Person ID", as_index=False).head(1)
step("after keeping the first eligible ICU stay per patient", len(df))

df["sex"] = df["sex"].astype(str).str.lower().str.startswith("m").astype(int)
df["bun_creat_ratio"] = df["bun"] / df["baseline_creatinine"]
df["aki"] = df["aki"].astype(int)
print(df.groupby("Source Dataset")["aki"].agg(["size", "mean"]))
print(f"AKI after the landmark: {df.aki.sum():,} ({df.aki.mean():.1%})")
df.to_csv(OUT, index=False)
summ = {"flow": flow, "aki": int(df.aki.sum()), "prevalence": float(df.aki.mean()),
        "by_source": df.groupby("Source Dataset")["aki"].agg(["size", "sum"]).to_dict(),
        "n_cr_post_median": float(df.n_cr_post.median()), "n_cr_post_iqr": df.n_cr_post.quantile([.25, .75]).tolist(),
        "icu_los_median": float(df.icu_los.median()), "icu_los_lt7d": float((df.icu_los < 7).mean()),
        "icu_death": float(df.icu_death.mean()),
        "t_aki_median_h": float(df.t_aki_h.median())}
json.dump(summ, open(FLOW, "w"), indent=2, default=str)
print("Saved", OUT, FLOW)
