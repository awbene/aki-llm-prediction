"""
Supplementary Figure S3: participant flow of the revised Cohort B (TRIPOD+AI item 20a), drawn from
reprodicu_lm_flow.json (build_reprodicu_landmark_cohort.py) and the split files in /path/to/project/lm/.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

HOME = Path("/path/to/project")
OUT = Path(__file__).parent / "figures" / "figureS3_flow_cohortB.png"
flow = json.load(open(HOME / "reprodicu_lm_flow.json"))
steps = flow["flow"]
tr = pd.read_csv(HOME / "lm" / "full_train_structured.csv", usecols=["aki"])
ev = pd.read_csv(HOME / "lm" / "full_eval_structured.csv", usecols=["aki"])
s_tr = pd.read_csv(HOME / "lm" / "s10k_train_structured.csv", usecols=["aki"])
s_ev = pd.read_csv(HOME / "lm" / "s10k_eval_structured.csv", usecols=["aki"])

EXCL = ["NWICU (bicarbonate not mapped)", "MIMIC-III MetaVision or mixed stays\n(same hospital and period as MIMIC-IV)",
        "Age <18 or >100 years", "CKD stage 5 / end-stage kidney disease", "Missing predictor in the first 24 h",
        "No serum creatinine after the 24-h landmark", "AKI criteria met within the first 24 h",
        "Implausible creatinine value", "Later ICU stays of the same patient"]
assert len(steps) == len(EXCL) + 1
f = lambda n: f"{n:,}".replace(",", "\u2009")   # thin space as thousands separator, as in the main text

fig, ax = plt.subplots(figsize=(9, 12))
ax.set_xlim(0, 10); ax.set_ylim(0, 13.2); ax.axis("off")
box = dict(boxstyle="round,pad=0.4", fc="#EAF2F8", ec="#2C3E50", lw=1)
ebox = dict(boxstyle="round,pad=0.3", fc="white", ec="#7F8C8D", lw=0.8)
y = 12.6
ax.text(3, y, f"ICU stays in reprodICU\n(MIMIC-III, MIMIC-IV, eICU-CRD, NWICU)\nn={f(steps[0]['n'])}", ha="center",
        va="center", fontsize=11, bbox=box)
for i, lab in enumerate(EXCL, start=1):
    y_next = y - 1.12
    ax.annotate("", xy=(3, y_next + 0.32), xytext=(3, y - 0.42), arrowprops=dict(arrowstyle="-|>", color="#2C3E50"))
    ax.annotate("", xy=(5.4, y - 0.56), xytext=(3, y - 0.56), arrowprops=dict(arrowstyle="-|>", color="#7F8C8D"))
    ax.text(5.5, y - 0.56, f"Excluded: {lab}\nn={f(steps[i - 1]['n'] - steps[i]['n'])}", ha="left", va="center",
            fontsize=9.5, bbox=ebox)
    y = y_next
    if i == len(EXCL):
        txt = (f"Final cohort: patients (first eligible ICU stay)\nn={f(steps[i]['n'])}; AKI {f(flow['aki'])} "
               f"({100 * flow['prevalence']:.1f}%)")
    else:
        txt = f"n={f(steps[i]['n'])}"
    ax.text(3, y, txt, ha="center", va="center", fontsize=10.5 if i < len(EXCL) else 11, bbox=box)

# splits
for x, ttl, a, b in [(1.6, "Full cohort", tr, ev), (5.4, "10\u2009000-patient sample", s_tr, s_ev)]:
    ax.annotate("", xy=(x + 1.0, y - 0.95), xytext=(3, y - 0.42), arrowprops=dict(arrowstyle="-|>", color="#2C3E50"))
    ax.text(x + 1.0, y - 1.35, f"{ttl}\nTraining n={f(len(a))} (AKI {f(int(a.aki.sum()))})\n"
            f"Evaluation n={f(len(b))} (AKI {f(int(b.aki.sum()))})", ha="center", va="center", fontsize=10, bbox=box)
fig.savefig(OUT, dpi=300, bbox_inches="tight")
print("saved", OUT)
