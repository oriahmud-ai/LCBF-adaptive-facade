"""Fig. 1 (v2): closed-loop framework schematic, drawn from the components actually implemented in this revision."""
import os, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "figures_v3")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig, ax = plt.subplots(figsize=(7.48, 5.6)); ax.set_xlim(0, 100); ax.set_ylim(0, 76); ax.axis("off")

def panel(x, y, w, h, fc, ec, title):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", weight="bold", fontsize=9)

def box(x, y, w, h, txt, fs=6.2, fc="white", ec="#333333", lw=0.9, weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.0", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, linespacing=1.25, weight=weight)

def arrow(x1, y1, x2, y2, ls="-", c="#333333"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.9, ls=ls, color=c, shrinkA=0, shrinkB=0))

panel(1, 18, 29, 57, "#ece4f3", "#8e6fb0", "Modelling")
panel(31, 18, 40, 57, "#e2efdd", "#6a9c55", "Optimisation")
panel(72, 18, 27, 57, "#dde8f5", "#6f97c9", "Control and distance")

# modelling column
box(3, 58, 25, 11, "Semantic BIM model B(x)\nIFC4, seven property sets\n(incl. LCBF_Provenance);\nexternal IFC import")
box(3, 41.5, 25, 13.5, "Physics\nmulti-zone 5R1C + EnergyPlus-\ntrained GP correction (Eq. 4)\nPV; split-flux daylight\nRadiance-calibrated glare rule")
box(3, 21.5, 25, 16.5, "Structure and carbon\nOpenSeesPy 3D frame\nFORM, β ≥ 3.8 (Eq. 7)\nEN 15978 WLC, A1–C4\n(Eq. 8), D separate")
for y in (58, 41.5):
    arrow(15.5, y, 15.5, y - 3.5 + (0 if y == 58 else 0))

# optimisation column
box(33, 63.5, 36, 6.5, "Design vector x (9–13 variables): EC, G₁, G₂,\nlouvres, hood, PV, BIPV, materials, retrofit")
box(33, 52.5, 36, 8.5, "Surrogates (GBT, RF, GP, MLP, RS)\n600/200/200/200 split; conformal margins\ncalibrated feasibility classifier (Eq. 11)")
box(33, 44, 36, 6, "NSGA-II · GA · DE · PSO · SA · Random\nDIRECT · Gurobi; 30 seeds, equal budgets")
box(33, 35, 17, 6.5, "Objective 1\nwhole-life carbon")
box(52, 35, 17, 6.5, "Objective 2\ncontrol distance L₁")
box(33, 26.5, 36, 6, "PHYSICS GATE: re-simulate every proposal,\nrepair, design frame + anchors → physics front")
box(40, 19.5, 22, 5, "Tolerance α (Eq. 14)\nTOPSIS for O1, O2")
arrow(51, 63.5, 51, 61); arrow(51, 52.5, 51, 50); arrow(45, 44, 41.5, 41.5); arrow(57, 44, 60.5, 41.5)
arrow(41.5, 35, 45, 32.5); arrow(60.5, 35, 57, 32.5); arrow(51, 26.5, 51, 24.5)

# control column
box(74, 50, 23, 15, "Hourly EC tint $s_t$ and\nlouvre $l_t$ per façade\n(controller, Eq. 9)\nsimulated in every\nevaluation")
box(74, 28, 23, 15, "Per-actuator movement\n$m_{f,t}$, area-weighted\n$L_1$, $L_2$ (Eq. 10)\nEC changes, louvre\nmoves per façade")
arrow(85.5, 50, 85.5, 43)

# links modelling -> objectives, control -> objective 2
for y in (63.5, 48, 30):
    ax.plot([28.3, 30.2], [y, y], ls="--", lw=0.8, color="#333")
ax.plot([30.2, 30.2], [30, 63.5], ls="--", lw=0.8, color="#333"); arrow(30.2, 38.2, 32.7, 38.2, ls="--")
ax.plot([73.7, 71.5], [35.5, 35.5], ls="--", lw=0.8, color="#333"); arrow(71.5, 35.5, 69.3, 38.2, ls="--")

# bottom: write-back and evidence
box(22, 7, 38, 8, "Decision records written to IFC4 ($\\varepsilon_{RT}=0$, Eq. 1),\nre-run in EnergyPlus and Radiance\n(explicit EC states)", fs=6.3)
box(63, 7, 35, 8, "Evidence levels: E1 verification,\nE2 calibration, E3 validation (measured\nenergy, monitored PV); MC 10⁴ + Sobol;\nPython–MATLAB–Stata checks", fs=6.0, fc="#fff8e6", ec="#b8902e")
box(1.5, 7, 18, 8, "Measured energy,\nhistorical weather,\nÖKOBAUDAT,\ngrid factors", fs=6.0, fc="#fff8e6", ec="#b8902e")
arrow(51, 19.5, 45, 15.2)
ax.plot([41, 41, 0.6, 0.6], [7, 3.5, 3.5, 63.5], ls="--", lw=0.8, color="#333"); arrow(0.6, 63.5, 2.7, 63.5, ls="--")
ax.text(12, 2.0, "closed, verification-gated loop", rotation=0, fontsize=6.5, va="center", style="italic", color="#555")
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(OUT, f"fig01_framework_v4.{ext}"), dpi=600, bbox_inches="tight")
print("ok")
