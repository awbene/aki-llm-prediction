"""
Baut eine AKI-Kohorte aus dem reprodICU-harmonisierten Datensatz (MIMIC-III,
MIMIC-IV, eICU-CRD, NWICU kombiniert -- 385.461 ICU-Aufenthalte).

Methodische Anpassung ggue. der reinen-MIMIC-IV-Pipeline (aki_prediction.py):
Die harmonisierten Laborzeitreihen sind pro ICU-Aufenthalt zeitindiziert
("Time Relative to Admission"), nicht longitudinal ueber alle Aufnahmen eines
Patienten hinweg. Baseline-Kreatinin wird daher aus den ersten 24h des
jeweiligen Aufenthalts bestimmt (Median), statt aus einem 7-365-Tage-Vorlauf
vor Aufnahme wie beim MIMIC-IV-only-Ansatz. AKI-Definition vereinfacht auf
das ratio-basierte KDIGO-Kriterium (peak/baseline >= 1.5), ohne die
48h-Absolutanstiegs-Klausel.
"""
import polars as pl

REPRODICU_PATH = "/path/to/project/reprodICU_output/reprodICU/"
OUT_STRUCTURED = "/path/to/project/reprodicu_aki_cohort.csv"

# ---------------------------------------------------------------------------
# 1. CKD5/ESRD-Ausschluss ueber Diagnosen (ICD9 585.6, ICD10 N18.6, N186)
# ---------------------------------------------------------------------------
diagnoses = pl.scan_parquet(REPRODICU_PATH + "diagnoses.parquet")
ckd5_hosp_ids = (
    diagnoses.filter(
        pl.col("Diagnosis ICD-9 Code").str.starts_with("5856")
        | pl.col("Diagnosis ICD-10 Code").str.starts_with("N186")
        | pl.col("Diagnosis Description").str.to_lowercase().str.contains(
            "end stage renal|esrd|stage 5 chronic kidney"
        )
    )
    .select("Global Hospital Stay ID")
    .unique()
    .collect()
    .to_series()
)
print(f"CKD5/ESRD-Aufnahmen zum Ausschluss: {len(ckd5_hosp_ids)}")

# ---------------------------------------------------------------------------
# 2. Laborwerte extrahieren (Serum/Plasma-Kreatinin, BUN, Elektrolyte)
# ---------------------------------------------------------------------------
labs_raw = pl.scan_parquet(REPRODICU_PATH + "timeseries_labs.parquet")

LAB_COLS = {
    "Creatinine": "creatinine",
    "Urea nitrogen": "bun",
    "Sodium": "sodium",
    "Potassium": "potassium",
    "Chloride": "chloride",
    "Bicarbonate": "bicarbonate",
}

exprs = [pl.col("Global ICU Stay ID"), pl.col("Time Relative to Admission (seconds)").alias("t")]
for col, short in LAB_COLS.items():
    if col == "Creatinine":
        # Nur Serum/Plasma-Kreatinin (nicht Urin-Kreatinin, andere Groessenordnung/Bedeutung)
        exprs.append(
            pl.when(pl.col(col).struct.field("system") == "Serum or Plasma")
            .then(pl.col(col).struct.field("value"))
            .alias(short)
        )
    else:
        exprs.append(pl.col(col).struct.field("value").alias(short))

labs = labs_raw.select(exprs)

DAY = 24 * 3600
first24h = labs.filter((pl.col("t") >= 0) & (pl.col("t") <= DAY))
first7d = labs.filter((pl.col("t") >= 0) & (pl.col("t") <= 7 * DAY))

baseline = first24h.group_by("Global ICU Stay ID").agg(
    pl.col("creatinine").median().alias("baseline_creatinine"),
    pl.col("creatinine").first().alias("admit_creatinine"),
    pl.col("bun").median().alias("bun"),
    pl.col("sodium").median().alias("sodium"),
    pl.col("potassium").median().alias("potassium"),
    pl.col("chloride").median().alias("chloride"),
    pl.col("bicarbonate").median().alias("bicarbonate"),
)
peak = first7d.group_by("Global ICU Stay ID").agg(
    pl.col("creatinine").max().alias("peak_creatinine"),
)

cohort_labs = baseline.join(peak, on="Global ICU Stay ID", how="inner")

# ---------------------------------------------------------------------------
# 3. Demografie + AKI-Label
# ---------------------------------------------------------------------------
patient_info = pl.scan_parquet(REPRODICU_PATH + "patient_information.parquet").select(
    "Global ICU Stay ID", "Global Hospital Stay ID", "Source Dataset",
    pl.col("Admission Age (years)").alias("age"),
    pl.col("Gender").alias("sex"),
)

cohort = (
    cohort_labs.join(patient_info, on="Global ICU Stay ID", how="inner")
    .filter(~pl.col("Global Hospital Stay ID").is_in(ckd5_hosp_ids))
    .with_columns(
        (pl.col("peak_creatinine") / pl.col("baseline_creatinine")).alias("cr_ratio"),
        (pl.col("bun") / pl.col("baseline_creatinine")).alias("bun_creat_ratio"),
    )
    .with_columns(
        (pl.col("cr_ratio") >= 1.5).alias("aki_bool"),
    )
    .with_columns(
        pl.when(pl.col("baseline_creatinine").is_null() | pl.col("peak_creatinine").is_null())
        .then(None)
        .otherwise(pl.col("aki_bool").cast(pl.Int8))
        .alias("aki")
    )
    .drop("cr_ratio", "aki_bool")
)

df = cohort.collect()
print(f"\nVor Vollstaendigkeits-Filter: {len(df)} ICU-Aufenthalte")

FEATURE_COLS = [
    "age", "sex", "baseline_creatinine", "admit_creatinine",
    "bun", "bun_creat_ratio", "sodium", "potassium", "chloride", "bicarbonate",
]
df = df.drop_nulls(subset=FEATURE_COLS + ["aki"])
print(f"Complete-case (Labels + alle Praediktoren vorhanden): {len(df)}")

# Physiologische Plausibilitaets-Filter: vereinzelte Platzhalter-/Fehlwerte
# (Kreatinin=0 -> bun_creat_ratio=inf; Alter=0 in Erwachsenen-ICU-Datenbanken
# ist ein Missing-Value-Artefakt, kein reales Neugeborenes) ausschliessen.
n_before = len(df)
df = df.filter(
    (pl.col("age") >= 18) & (pl.col("age") <= 100)
    & (pl.col("baseline_creatinine") > 0.1) & (pl.col("baseline_creatinine") <= 15)
    & (pl.col("admit_creatinine") > 0.1) & (pl.col("admit_creatinine") <= 15)
    & pl.col("bun_creat_ratio").is_finite()
)
print(f"Nach Plausibilitaets-Filter: {len(df)} (verworfen: {n_before - len(df)})")
print(df.group_by("Source Dataset").len().sort("Source Dataset"))
print(f"AKI-Praevalenz gesamt: {df['aki'].mean():.1%}")

# Sex zu 0/1 numerisch (wie im MIMIC-IV-only Pipeline: 1 = male)
df = df.with_columns(
    pl.when(pl.col("sex").cast(pl.Utf8).str.to_lowercase().str.starts_with("m"))
    .then(1).otherwise(0).alias("sex")
)

df.write_csv(OUT_STRUCTURED)
print(f"\nGespeichert: {OUT_STRUCTURED}")
