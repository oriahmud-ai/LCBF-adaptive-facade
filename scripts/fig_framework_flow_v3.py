"""Framework figure (detailed, full-page): stage-flow layout of the implemented LCBF method.
Every block names a step that is implemented in scripts/ and reported in the manuscript."""
import os, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/fw3"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "font.size": 8})
BL = "#2e6da4"; NAVY = "#1f3d5c"; GR = "#4caf50"; GRT = "#0b2a0b"; OR = "#f0a868"; ED = "#3a6f9e"; GY = "#e9eef4"
W, H = 240, 150
fig, ax = plt.subplots(figsize=(12.0, 7.5)); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
TXT = []

def stage(x, y, w, h, t):
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=ED, lw=1.6, ls=(0, (5, 3))))
    ax.text(x + w / 2, y + h - 3.2, t, ha="center", va="center", weight="bold", fontsize=10.2, color="#111")

def group(x, y, w, h, t):
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=NAVY, lw=1.0))
    ax.text(x + w / 2, y + h - 2.8, t, ha="center", va="center", fontsize=8.8, weight="bold", color="#111")

def blk(x, y, w, h, t, kind="b", fs=7.6):
    fc, tc = {"b": (BL, "white"), "g": (GR, GRT), "l": (GY, "#14283c")}[kind]
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec="white", lw=1.0))
    TXT.append((ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=tc, linespacing=1.2), (x, y, w, h)))

def arr(x1, y1, x2, y2, c=NAVY, lw=1.1):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", lw=lw, color=c, shrinkA=0, shrinkB=0))

def big(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="simple,head_length=7,head_width=10,tail_width=4.5", color=OR, lw=0))

# ---------------- (1) semantic BIM model and physics chain
stage(2, 3, 64, 145, "(1) Semantic BIM and physics")
group(5, 112, 58, 29, "Inputs")
blk(7, 131, 54, 5.2, "IFC: 3 case models, 3 external models", "l", fs=7.2)
blk(7, 125, 54, 5.2, "Weather: TMYx, CSWD, DWD, ISD, POWER", "l", fs=6.9)
blk(7, 119, 54, 5.2, "Measured: energy, PV, façade irradiance", "l", fs=7.0)
blk(7, 113, 54, 5.2, "LCA: ÖKOBAUDAT; grid factors, pathways", "l", fs=7.0)
group(5, 80, 58, 29, "BIM data")
blk(7, 94, 26, 8, "IFC4 import;\nIFC2X3 migration"); blk(35, 94, 26, 8, "Schema repair\n(EXPRESS R1–R8)")
blk(7, 88, 54, 4.8, "Seven LCBF property sets")
blk(7, 82, 54, 4.8, "Round trip $\\varepsilon_{RT}=0$ (Eq. 1)", "g")
group(5, 45, 58, 32, "Physics models")
blk(7, 63, 26, 8, "Façade irradiance,\nshading (Eq. 2)"); blk(35, 63, 26, 8, "5R1C thermal\nmodel (Eq. 3)")
blk(7, 55, 26, 6.5, "EnergyPlus 25.2\ncorrection (Eq. 4–5)", fs=7.0); blk(35, 55, 26, 6.5, "Radiance, explicit\nEC states", fs=7.0)
blk(7, 47, 54, 6, "Bayesian calibration (emcee)", "g")
group(5, 7, 58, 35, "Structure and carbon")
blk(7, 26, 26, 8, "OpenSeesPy 3D\nframe (Eq. 6)"); blk(35, 26, 26, 8, "FORM, IS, MC\n$\\beta\\geq3.8$ (Eq. 7)")
blk(7, 17.5, 54, 6.5, "Anchors (EN 1992-4); PV yield (pvlib)")
blk(7, 9, 54, 6.5, "WLC, EN 15978, 60 years (Eq. 8)", "g")
arr(34, 112, 34, 109); arr(34, 80, 34, 77); arr(34, 45, 34, 42)

# ---------------- (2) surrogate optimisation
stage(72, 86, 82, 62, "(2) Surrogate-based AI optimisation")
group(75, 90, 37, 50, "Surrogates")
blk(77, 125, 33, 8, "1,200 LHS designs, 9–13\ndesign variables", fs=7.2)
blk(77, 116, 33, 7, "Split 600/200/200/200", fs=7.4)
blk(77, 107, 33, 7, "GBT, RF, GP, MLP,\nresponse surface", fs=7.2)
blk(77, 99, 33, 6, "Split-conformal margins", "g", fs=7.2)
blk(77, 92, 33, 5.5, "Classifier (Eq. 11)", "g", fs=7.2)
group(115, 90, 36, 50, "Optimisers")
blk(117, 125, 32, 8, "NSGA-II, GA, DE, PSO,\nSA, random search", fs=7.2)
blk(117, 116, 32, 7, "DIRECT; Gurobi (RS)", fs=7.4)
blk(117, 107, 32, 7, "30 seeds, $10^4$\nevaluations each", fs=7.2)
blk(117, 99, 32, 6, "B1–B4, O1/O2 (Eq. 12–13)", "g", fs=6.6)
blk(117, 92, 15.5, 5.5, "WLC", "g"); blk(133.5, 92, 15.5, 5.5, "$L_1$, LCC", "g", fs=7.0)
arr(112, 115, 115, 115)

# ---------------- (3) adaptive facade control
stage(160, 86, 78, 62, "(3) Adaptive façade control")
group(163, 90, 35, 50, "Controller (hourly)")
blk(165, 125, 31, 8, "EC tint $s_t\\in\\{0,1,2\\}$\nthresholds $G_1$, $G_2$ (9a)", fs=7.0)
blk(165, 116, 31, 7, "Glare check DGPs\n(9b–c)", fs=7.2)
blk(165, 107, 31, 7, "Unoccupied rule (9d);\nlouvre $l_t$ (9e)", fs=7.0)
blk(165, 92, 31, 13, "Glare constant $k$\ncalibrated to\nRadiance", "g", fs=7.2)
group(201, 90, 34, 50, "Actuation metrics")
blk(203, 125, 30, 8, "Movement per façade\n$m_{f,t}$ (10a)", fs=7.0)
blk(203, 116, 30, 7, "Area-weighted\n$\\bar m_t$ (10b)", fs=7.2)
blk(203, 107, 30, 7, "$L_1$, $L_2$ (10c)", fs=7.4)
blk(203, 92, 30, 13, "EC switches and\nlouvre moves per\nfaçade", "g", fs=7.2)
arr(198, 115, 201, 115)

# ---------------- (4) physics gate, write-back, evidence
stage(72, 3, 166, 73, "(4) Physics gate, IFC write-back and evidence")
group(75, 7, 38, 59, "Physics gate")
blk(77, 47, 34, 9, "Re-simulate every\nproposal (full chain)")
blk(77, 36, 34, 9, "EnergyPlus re-simulation\nof selected designs", fs=7.0)
blk(77, 25, 16.5, 9, "Repair\ninfeasible", fs=7.2); blk(94.5, 25, 16.5, 9, "Size frame,\nanchors", fs=7.2)
blk(77, 9, 34, 14, "Tolerance-based\nselection $\\alpha$ (Eq. 14);\nTOPSIS", "g")
group(116, 7, 38, 59, "Decision write-back")
blk(118, 47, 34, 9, "Decision records\nin IFC4")
blk(118, 36, 34, 9, "Re-import; GUIDs\nand values kept", fs=7.4)
blk(118, 25, 34, 9, "Radiance re-run with\nexplicit EC states", fs=7.2)
blk(118, 9, 34, 14, "Provenance register\n(measured, published,\ncalculated, assumed)", "g", fs=7.2)
group(157, 7, 38, 59, "Evidence levels")
blk(159, 47, 34, 9, "E1 verification:\nequations, MATLAB, Stata", fs=6.9)
blk(159, 36, 34, 9, "E2 calibration:\nRegensburg, Xi'an", fs=7.2)
blk(159, 25, 34, 9, "E3 validation on\nunseen data", fs=7.2)
blk(159, 9, 34, 14, "Held-out years,\nPV (PVDAQ), façade\nirradiance (Burgos)", "g", fs=7.2)
group(198, 7, 37, 59, "Uncertainty")
blk(200, 47, 33, 9, "Monte Carlo,\nN = 10,000")
blk(200, 36, 33, 9, "Sobol indices\n(Saltelli, N = 512)", fs=7.2)
blk(200, 25, 33, 9, "Grid pathways:\nstatic, moderate, deep", fs=7.0)
blk(200, 9, 33, 14, "Probability of lower\nWLC than the\nreference design", "g", fs=7.2)
arr(113, 34, 116, 34); arr(154, 34, 157, 34); arr(195, 34, 198, 34)

# inter-stage arrows
big(66.5, 118, 71.5, 118); big(154.5, 118, 159.5, 118); big(113, 85.5, 113, 76.5)
big(71.5, 40, 66.5, 40)
ax.text(69, 35.2, "update\nIFC", ha="center", va="top", fontsize=7.4, color="#8a5a2b", style="italic", linespacing=1.0)

# text-fit check
fig.canvas.draw(); r = fig.canvas.get_renderer(); bad = 0
for t, (x, y, w, h) in TXT:
    bb = t.get_window_extent(r).transformed(ax.transData.inverted())
    if bb.width > w - 0.8 or bb.height > h - 0.4: bad += 1; print("overflow:", repr(t.get_text()), round(bb.width, 1), w, round(bb.height, 1), h)
print("overflows:", bad)
for ext in ("png", "pdf", "svg"):
    fig.savefig(os.path.join(OUT, f"fig01_framework_flow_v3.{ext}"), dpi=600, bbox_inches="tight", facecolor="white")
