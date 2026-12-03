# Supplementary Figure S1a: participant flow in Cohort A (counts from the screening log of the emergency department,
# January 2024; provided by the study team). Output: figures/figureS1a_flow_cohortA.png
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).parent / "figures" / "figureS1a_flow_cohortA.png"
ELIGIBLE = 490
EXCL = [("CKD stage 5", 14), ("AKI at arrival", 54),
        ("AKI criteria not assessable (no creatinine\n   within 24 h, stay <48 h, creatinine\n   measurement impaired, e.g., by high\n   bilirubin)", 101),
        ("Other reasons (mostly administrative\n   cases without an emergency\n   department visit)", 21)]
INCLUDED, AKI, TRAIN, TRAIN_AKI, EVAL, EVAL_AKI = 300, 32, 240, 26, 60, 6
assert ELIGIBLE - sum(n for _, n in EXCL) == INCLUDED and TRAIN + EVAL == INCLUDED and TRAIN_AKI + EVAL_AKI == AKI

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"]})
fig, ax = plt.subplots(figsize=(8, 7.2)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 9.4)


def box(x, y, w, h, text, fc="#F2F2F2", fs=10.5, ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec="0.3", lw=1))
    ax.text(x + (w / 2 if ha == "center" else 0.15), y + h / 2, text, ha=ha, va="center", fontsize=fs, linespacing=1.3)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color="0.3", lw=1.3))


box(0.3, 8.1, 4.4, 1.0, f"Adults admitted through the emergency\ndepartment, 1–27 January 2024\n(n={ELIGIBLE})", "#DCE9F5")
excl_txt = f"Excluded (n={ELIGIBLE - INCLUDED})\n" + "\n".join(f"• {lab}: {n}" for lab, n in EXCL)
box(5.1, 4.2, 4.8, 3.8, excl_txt, fs=9.5, ha="left")
box(0.3, 3.6, 4.4, 1.0, f"Cohort A\n(n={INCLUDED}; AKI {AKI} [{100 * AKI / INCLUDED:.1f}%])", "#DCE9F5")
box(0.1, 0.4, 2.3, 1.2, f"Training set\nn={TRAIN}\nAKI {TRAIN_AKI}")
box(2.6, 0.4, 2.3, 1.2, f"Evaluation set\nn={EVAL}\nAKI {EVAL_AKI}")
arrow(2.5, 8.05, 2.5, 4.65)
arrow(2.5, 6.1, 5.15, 6.1)
arrow(2.5, 3.55, 1.25, 1.65); arrow(2.5, 3.55, 3.75, 1.65)
ax.text(2.5, 2.45, "stratified 80/20 split", fontsize=9.5, color="0.3", ha="center",
        bbox=dict(fc="white", ec="none", pad=1.5))
plt.savefig(OUT, dpi=300, bbox_inches="tight"); plt.close()
print("saved", OUT)
