"""Framework schematic in journal style (serif type, greyscale, orthogonal connectors).
Same content as fig_framework_v4.py; stand-alone figure, not inserted into the manuscript."""
import os, sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "figures_v3")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "Liberation Serif", "mathtext.fontset": "stix", "font.size": 10})
K = "#1a1a1a"; G = "#6e6e6e"
fig, ax = plt.subplots(figsize=(7.48, 7.4)); ax.set_xlim(0, 100); ax.set_ylim(0, 74); ax.axis("off")

def panel(x, y, w, h, title):
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec=K, lw=0.8))
    ax.add_patch(Rectangle((x, y + h - 4.2), w, 4.2, fc="#e6e6e6", ec=K, lw=0.8))
    ax.text(x + 1.2, y + h - 2.1, title, ha="left", va="center", weight="bold", fontsize=10.5)

def box(x, y, w, h, head, body="", fc="white", lw=0.7, fs=9.6):
    ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=K, lw=lw))
    if body:
        ax.text(x + w / 2, y + h - 1.0, head, ha="center", va="top", fontsize=fs, weight="bold")
        ax.text(x + w / 2, y + (h - 2.6) / 2, body, ha="center", va="center", fontsize=fs - 0.6, linespacing=1.2)
    else:
        ax.text(x + w / 2, y + h / 2, head, ha="center", va="center", fontsize=fs - 0.6, linespacing=1.2)

def arr(pts, ls="-", c=K):
    xs, ys = zip(*pts)
    if len(pts) > 2: ax.plot(xs[:-1], ys[:-1], ls=ls, lw=0.75, color=c, solid_capstyle="butt")
    ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="-|>,head_length=0.45,head_width=0.22", lw=0.75, ls=ls, color=c, shrinkA=0, shrinkB=0))

# panels
panel(1, 19, 28, 54, "(a) BIM and analysis")
panel(31, 19, 40, 54, "(b) Gated optimisation")
panel(73, 19, 26, 54, "(c) Façade control")

# (a)
box(3, 55, 24, 12.5, "BIM model $\\mathcal{B}(\\mathbf{x})$", "IFC4, seven property\nsets; external IFC\nimport")
box(3, 38.5, 24, 13.5, "Physics models", "5R1C + GP correction\n(Eq. 4); PV; daylight;\nglare rule")
box(3, 21, 24, 14.5, "Structure and carbon", "OpenSeesPy frame;\nFORM $\\beta \\geq 3.8$ (Eq. 7);\nWLC A1–C4 (Eq. 8)")
arr([(15, 55), (15, 52)]); arr([(15, 38.5), (15, 35.5)])

# (b)
box(33, 61, 36, 6.5, "Design vector $\\mathbf{x}$ (9–13 variables):\nEC, $G_1$, $G_2$, louvres, PV, BIPV")
box(33, 51.5, 36, 7, "Surrogates with conformal margins;\nfeasibility classifier (Eq. 11)")
box(33, 44, 36, 5, "NSGA-II and 7 other optimisers;\n30 seeds, equal budgets")
box(33, 35, 17, 6.5, "Objective 1", "whole-life carbon", fs=9.2)
box(52, 35, 17, 6.5, "Objective 2", "actuation $L_1$", fs=9.2)
box(33, 26.5, 36, 6, "Physics gate", "re-simulate, repair, size frame", fc="#d9d9d9", lw=1.1, fs=9.2)
box(36, 20.5, 30, 4, "tolerance $\\alpha$ (Eq. 14); TOPSIS")
arr([(51, 61), (51, 58.5)]); arr([(51, 51.5), (51, 49)])
arr([(41.5, 44), (41.5, 41.5)]); arr([(60.5, 44), (60.5, 41.5)])
arr([(41.5, 35), (41.5, 32.5)]); arr([(60.5, 35), (60.5, 32.5)])
arr([(51, 26.5), (51, 24.5)])

# (c)
box(75, 48, 22, 16, "Controller (Eq. 9)", "hourly EC tint $s_t$\nand louvre $l_t$\nper façade")
box(75, 26.5, 22, 15, "Actuation metrics", "movement $m_{f,t}$;\n$L_1$, $L_2$ (Eq. 10);\nswitches per façade")
arr([(86, 48), (86, 41.5)])

# couplings (dashed)
for y in (61.25, 45.25, 28.25):
    ax.plot([27, 30], [y, y], ls="--", lw=0.75, color=K)
ax.plot([30, 30], [28.25, 61.25], ls="--", lw=0.75, color=K); arr([(30, 38.25), (33, 38.25)], ls="--")
arr([(75, 34), (72, 34), (72, 38.25), (69, 38.25)], ls="--")

# bottom row
box(1, 5, 20, 10.5, "Input data", "measured energy;\nweather; grid factors;\nÖKOBAUDAT", fs=9.2)
box(26, 5, 36, 10.5, "IFC4 write-back", "decision records ($\\varepsilon_{RT}=0$, Eq. 1);\nre-run in EnergyPlus and Radiance", fs=9.2)
box(67, 5, 32, 10.5, "Evidence levels", "E1 verification;\nE2 calibration;\nE3 validation", fs=9.2)
arr([(51, 20.5), (51, 15.5)])
arr([(11, 15.5), (11, 19)])
ax.plot([44, 44, 0.3, 0.3], [5, 2.0, 2.0, 61.25], ls="--", lw=0.75, color=K); arr([(0.3, 61.25), (3, 61.25)], ls="--")
ax.text(22, 2.0, "  closed verification-gated loop  ", ha="center", va="center", fontsize=9, style="italic", color=G, bbox=dict(fc="white", ec="none", pad=0.2))

# legend
h = [Line2D([], [], color=K, lw=0.75, ls="-"), Line2D([], [], color=K, lw=0.75, ls="--"), Rectangle((0, 0), 1, 1, fc="#d9d9d9", ec=K, lw=1.1)]
ax.legend(h, ["process flow", "coupling / feedback", "physics check"], loc="lower right", bbox_to_anchor=(1.0, -0.035), ncol=3, frameon=False, fontsize=9, handlelength=2.2)
for ext in ("png", "pdf", "svg"):
    fig.savefig(os.path.join(OUT, f"fig01_framework_academic_large.{ext}"), dpi=600, bbox_inches="tight")
print("ok")
