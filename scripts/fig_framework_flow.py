"""Framework figure, stage-flow layout (numbered dashed stages, filled blocks, inter-stage arrows).
Content = the implemented LCBF method; stand-alone figure."""
import os, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrow, FancyArrowPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/fw"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "font.size": 7})
BL = "#2e6da4"; NAVY = "#1f3d5c"; GR = "#4caf50"; OR = "#f0a868"; ED = "#3a6f9e"
fig, ax = plt.subplots(figsize=(14.8, 6.5)); ax.set_xlim(0, 210); ax.set_ylim(0, 92); ax.axis("off")

def stage(x, y, w, h, t):
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=ED, lw=1.3, ls=(0, (4, 2.5))))
    ax.text(x + w / 2, y + h - 2.6, t, ha="center", va="center", weight="bold", fontsize=8.6, color="#111")

def group(x, y, w, h, t):
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=NAVY, lw=0.9))
    ax.text(x + w / 2, y + h - 2.3, t, ha="center", va="center", fontsize=7.6, color="#111")

def blk(x, y, w, h, t, fc=BL, tc="white", fs=6.5):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec="white", lw=0.8))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=tc, linespacing=1.15)

def arr(x1, y1, x2, y2, c=NAVY, lw=1.0):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>,head_length=0.4,head_width=0.2", lw=lw, color=c, shrinkA=0, shrinkB=0))

def big(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="simple,head_length=7,head_width=9,tail_width=4", color=OR, lw=0))

# ---------------- (1) semantic BIM model
stage(2, 6, 52, 84, "(1) Semantic BIM model construction")
group(5, 55, 46, 30, "BIM data and semantics")
blk(7, 70, 20, 7, "Architectural IFC\n(drawn / external)"); blk(29, 70, 20, 7, "IFC4 import and\nschema repair")
blk(7, 62, 42, 6, "Seven property sets incl. LCBF_Provenance")
blk(7, 57, 42, 4, "Round-trip check  $\\varepsilon_{RT}=0$  (Eq. 1)", fs=6.2)
group(5, 30, 46, 22, "Physics models generated from IFC")
blk(7, 40, 20, 6.5, "5R1C + GP\ncorrection (Eq. 4)"); blk(29, 40, 20, 6.5, "EnergyPlus 25.2\n(training, re-run)")
blk(7, 32, 20, 6.5, "Radiance daylight\nand glare"); blk(29, 32, 20, 6.5, "PV (pvlib,\nHay–Davies)")
group(5, 9, 46, 18, "Structure and carbon")
blk(7, 17, 20, 6, "OpenSeesPy 3D\nsupport frame"); blk(29, 17, 20, 6, "FORM  $\\beta\\geq3.8$\n(Eq. 7)")
blk(7, 10.5, 42, 5.5, "EN 15978 whole-life carbon A1–C4;\nmodule D separate (Eq. 8)", fs=6.2)
arr(28, 55, 28, 52); arr(28, 30, 28, 27)

# ---------------- (2) surrogate optimisation
stage(60, 52, 70, 38, "(2) Surrogate-assisted optimisation")
group(63, 56, 30, 29, "Design space and surrogates")
blk(65, 72, 26, 7.5, "Design vector $\\mathbf{x}$\n(9–13 variables)")
blk(65, 66, 26, 5, "GBT · RF · GP · MLP · RS")
blk(65, 58, 26, 7, "Conformal margins;\nfeasibility classifier (Eq. 11)", fc=GR, tc="#0b2a0b", fs=6.2)
group(97, 56, 30, 29, "Multi-objective search")
blk(99, 72, 26, 7.5, "NSGA-II · GA · DE · PSO\nSA · DIRECT · Gurobi")
blk(99, 66, 26, 5, "30 seeds, equal budgets")
blk(99, 58, 12.5, 7, "WLC", fc=GR, tc="#0b2a0b"); blk(112.5, 58, 12.5, 7, "$L_1$ (Eq. 10)", fc=GR, tc="#0b2a0b")
arr(93, 70, 97, 70)

# ---------------- (3) control in the loop
stage(136, 52, 72, 38, "(3) Adaptive façade control in the loop")
group(139, 56, 31, 29, "Rule-based controller")
blk(141, 72, 27, 7.5, "Hourly EC tint $s_t$ and\nlouvre position $l_t$ (Eq. 9a–e)")
blk(141, 66, 27, 5, "Irradiance thresholds $G_1$, $G_2$")
blk(141, 58, 27, 7, "Radiance-calibrated\nglare rule", fc=GR, tc="#0b2a0b")
group(174, 56, 31, 29, "Actuation metrics")
blk(176, 72, 27, 7.5, "Per-actuator movement\n$m_{f,t}$")
blk(176, 66, 27, 5, "Area-weighted $L_1$, $L_2$")
blk(176, 58, 27, 7, "EC changes and louvre\nmoves per façade", fc=GR, tc="#0b2a0b")
arr(170, 70, 174, 70)

# ---------------- (4) physics gate, write-back and validation
stage(60, 6, 148, 36, "(4) Physics gate, IFC write-back and multi-level validation")
group(63, 9, 44, 27, "Physics gate")
blk(65, 25, 40, 6, "Re-simulate every proposal\n(EnergyPlus, Radiance)")
blk(65, 18, 19.5, 6, "Repair infeasible\ndesigns"); blk(85.5, 18, 19.5, 6, "Size frame\nand anchors")
blk(65, 11, 40, 6, "Tolerance $\\alpha$ (Eq. 14); TOPSIS selection", fc=GR, tc="#0b2a0b")
group(111, 9, 44, 27, "Decision write-back")
blk(113, 25, 40, 6, "Decision records into IFC4 property sets")
blk(113, 18, 40, 6, "Re-import; GUIDs and properties preserved")
blk(113, 11, 40, 6, "Re-run with explicit EC states", fc=GR, tc="#0b2a0b")
group(159, 9, 46, 27, "Evidence levels")
blk(161, 25, 42, 6, "E1 verification (ASHRAE 140, equations)")
blk(161, 18, 42, 6, "E2 calibration (measured energy, Bayesian)")
blk(161, 11, 42, 6, "E3 validation (façade irradiance, PV)", fc=GR, tc="#0b2a0b")
arr(107, 22.5, 111, 22.5); arr(155, 22.5, 159, 22.5)

# inter-stage arrows
big(54.5, 70, 59.5, 70); big(130.5, 70, 135.5, 70); big(95, 51.5, 95, 42.5)
big(59.5, 20, 54.5, 20)
ax.text(57, 17.5, "update", ha="center", va="top", fontsize=5.8, color="#8a5a2b", style="italic")
for ext in ("png", "pdf", "svg"):
    fig.savefig(os.path.join(OUT, f"fig01_framework_flow.{ext}"), dpi=600, bbox_inches="tight", facecolor="white")
print("ok")
