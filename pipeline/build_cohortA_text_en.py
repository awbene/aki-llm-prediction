"""
Cohort A: English serialisation of the structured admission data in the TabLLM style used for Cohort B
(prepare_reprodicu_llm_data_full.py: "The age is 70 years. The sex is female. ...").

Input : AKI_RTS_Prediktion_Data_300_textfixed.xlsx (300 patients; structured columns, 'Anamnese Text' = free-text
        German admission note, AKI_KDIGO)
Output: cohortA_text_en.csv with id, label and two model inputs
        text_struct  20 structured admission variables (main analysis; the classical models get the same variables)
        text_note    free-text German admission note followed by the same English sentence (exploratory analysis)

Missing values are written as "not available". Blood gas values are given without the sample type (venous or
capillary), which the classical models do not receive either. Values below the CRP detection limit ('<0,6') are
written as the detection limit.
"""
import re

import numpy as np
import pandas as pd

SRC = "/path/to/project/AKI_RTS_Prediktion_Data_300_textfixed.xlsx"
OUT = "/path/to/project/cohortA_text_en.csv"


def parse_num(x):
    """'-' -> missing; decimal comma; sample-type prefix ('venös 7,27' -> 7.27); '<0,6' -> 0.6 (as in analysis.py)."""
    if pd.isna(x):
        return np.nan
    if isinstance(x, (int, float, np.number)):
        return float(x)
    m = re.search(r"-?\d+(?:[.,]\d+)?", str(x))
    return float(m.group(0).replace(",", ".")) if m else np.nan


def first_digit(x):
    """Comorbidity codes 0/1, some with comments ('1 pankreopriv'); '?' -> missing (as in analysis.py)."""
    s = str(x).strip()
    return float(s[0]) if s[:1] in ("0", "1") else np.nan


def fmt(v, dec):
    return "not available" if pd.isna(v) else f"{v:.{dec}f}"


def unit(v, dec, u):
    return "not available" if pd.isna(v) else f"{v:.{dec}f} {u}"


def yesno(v):
    return "not available" if pd.isna(v) else ("yes" if v == 1 else "no")


def serialize(r) -> str:
    sex = {"w": "female", "m": "male"}.get(str(r["sex"]).strip().lower()[:1], "not available")
    return " ".join([
        f"The age is {unit(r['age'], 0, 'years')}.",
        f"The sex is {sex}.",
        f"The height is {unit(r['size'], 2, 'm')}.",
        f"The weight is {unit(r['Gew_initial'], 0, 'kg')}.",
        f"The systolic blood pressure is {unit(r['RRsys_Aufn'], 0, 'mmHg')}.",
        f"The diastolic blood pressure is {unit(r['RRdia_Aufn'], 0, 'mmHg')}.",
        f"The heart rate is {unit(r['HF_Aufn'], 0, 'beats/min')}.",
        f"The oxygen saturation is {unit(r['SpO2_Aufn'], 0, '%')}.",
        f"The respiratory rate is {unit(r['AF_Aufn'], 0, 'breaths/min')}.",
        f"Known heart failure: {yesno(r['Heart failure'])}.",
        f"Known chronic kidney disease: {yesno(r['CKD'])}.",
        f"Known arterial hypertension: {yesno(r['aHT'])}.",
        f"Known diabetes mellitus: {yesno(r['diabetes'])}.",
        f"The blood gas pH is {fmt(r['pH_Aufn'], 2)}.",
        f"The pO2 is {unit(r['pO2_Aufn'], 1, 'mmHg')}.",
        f"The pCO2 is {unit(r['pCO2_Aufn'], 1, 'mmHg')}.",
        f"The bicarbonate is {unit(r['HCO3_Aufn'], 1, 'mmol/L')}.",
        f"The hemoglobin is {unit(r['HB_Aufn'], 0, 'g/L')}.",
        f"The C-reactive protein is {unit(r['CRP_Aufn'], 1, 'mg/L')}.",
        f"The eGFR at admission is {unit(r['eGFR_Aufn'], 0, 'mL/min/1.73 m2')}.",
    ])


df = pd.read_excel(SRC)
for c in ["age", "size", "Gew_initial", "RRsys_Aufn", "RRdia_Aufn", "HF_Aufn", "SpO2_Aufn", "AF_Aufn", "pH_Aufn",
          "pO2_Aufn", "pCO2_Aufn", "HCO3_Aufn", "HB_Aufn", "CRP_Aufn", "eGFR_Aufn"]:
    df[c] = df[c].map(parse_num)
for c in ["Heart failure", "CKD", "aHT", "diabetes"]:
    df[c] = df[c].map(first_digit)

rows = []
for _, r in df.iterrows():
    if pd.isna(r["AKI_KDIGO"]) or pd.isna(r["Text"]):          # same inclusion as train_aki_cohortA_v2.py
        continue
    s = serialize(r)
    rows.append({"id": str(r["id"]), "label": "yes" if float(r["AKI_KDIGO"]) > 0 else "no", "text_struct": s,
                 "text_note": f"Admission note (German): {str(r['Anamnese Text']).strip()}\n\n{s}"})
out = pd.DataFrame(rows)
out.to_csv(OUT, index=False)
print(f"{len(out)} patients, AKI={int((out.label == 'yes').sum())} -> {OUT}")
print(out.text_struct.iloc[0])
