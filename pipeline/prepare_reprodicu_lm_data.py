"""
Serialisation and splits for the revised Cohort B (reprodicu_lm_cohort.csv; one ICU stay per patient, so the split
is at patient level). TabLLM-style English text as before, with the creatinine wording corrected (the values come
from the first 24 h of the ICU stay, not from before admission).

Files (all in /path/to/project/lm/):
  full_{train,eval}.json / _structured.csv     stratified 80/20 split of the full cohort (random_state 42)
  s10k_{train,eval}.json / _structured.csv     stratified random sample of 10,000 patients, split 80/20
  E2_train_enriched20.json                     all training events + random non-events so that AKI = 20%
  E3_train_{mimic,eicu}.json, E3_test_{mimic,eicu}.json   leave-one-site-out (MIMIC-III + MIMIC-IV vs eICU-CRD)
  eval_source_dataset.json                     source database of every evaluation row
"""
import json
import random
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

OUT = Path("/path/to/project/lm"); OUT.mkdir(exist_ok=True)
SEED = 42
df = pd.read_csv("/path/to/project/reprodicu_lm_cohort.csv")
print(f"Cohort: {len(df):,} patients, AKI {df.aki.sum():,} ({df.aki.mean():.1%})")


def serialize(r) -> str:
    return " ".join([
        f"The age is {r['age']:.0f} years.",
        f"The sex is {'male' if r['sex'] == 1 else 'female'}.",
        f"The median serum creatinine in the first 24 hours of the ICU stay is {r['baseline_creatinine']:.2f} mg/dL.",
        f"The first serum creatinine of the ICU stay is {r['admit_creatinine']:.2f} mg/dL.",
        f"The blood urea nitrogen (BUN) is {r['bun']:.1f} mg/dL.",
        f"The BUN-to-creatinine ratio is {r['bun_creat_ratio']:.1f}.",
        f"The serum sodium is {r['sodium']:.0f} mmol/L.",
        f"The serum potassium is {r['potassium']:.1f} mmol/L.",
        f"The serum chloride is {r['chloride']:.0f} mmol/L.",
        f"The serum bicarbonate is {r['bicarbonate']:.0f} mmol/L.",
    ])


def rows(d):
    return [{"text": serialize(r), "label": "yes" if r["aki"] == 1 else "no", "id": r["Global ICU Stay ID"]}
            for _, r in d.iterrows()]


def dump(obj, name):
    json.dump(obj, open(OUT / name, "w"))
    if isinstance(obj, list) and obj and isinstance(obj[0], dict):
        n = sum(r["label"] == "yes" for r in obj)
        print(f"{name}: n={len(obj):,}, AKI={n:,} ({n / len(obj):.1%})")


tr, ev = train_test_split(df, test_size=0.2, stratify=df["aki"], random_state=SEED)
tr.to_csv(OUT / "full_train_structured.csv", index=False); ev.to_csv(OUT / "full_eval_structured.csv", index=False)
dump(rows(tr), "full_train.json"); dump(rows(ev), "full_eval.json")
dump(list(ev["Source Dataset"]), "eval_source_dataset.json")

s, _ = train_test_split(df, train_size=10000, stratify=df["aki"], random_state=SEED)
s_tr, s_ev = train_test_split(s, test_size=0.2, stratify=s["aki"], random_state=SEED)
s_tr.to_csv(OUT / "s10k_train_structured.csv", index=False); s_ev.to_csv(OUT / "s10k_eval_structured.csv", index=False)
dump(rows(s_tr), "s10k_train.json"); dump(rows(s_ev), "s10k_eval.json")

rng = random.Random(SEED)
tr_rows = rows(tr)
yes = [r for r in tr_rows if r["label"] == "yes"]; no = [r for r in tr_rows if r["label"] == "no"]
e2 = yes + rng.sample(no, 4 * len(yes)); rng.shuffle(e2)
dump(e2, "E2_train_enriched20.json")

site = lambda d: d["Source Dataset"].map(lambda x: "eicu" if x == "eICU-CRD" else "mimic")
for sname in ("mimic", "eicu"):
    dump(rows(tr[site(tr) == sname]), f"E3_train_{sname}.json")
    dump(rows(ev[site(ev) == sname]), f"E3_test_{sname}.json")
