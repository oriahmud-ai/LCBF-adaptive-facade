"""Replacement for Fig. 2: case-building overview. (a) element inventory counted from the written-back IFC4 files
(best B1 design); (b)-(d) Radiance renders of the same files on a white ground (rerender_white_v7.py)."""
import warnings; warnings.filterwarnings("ignore")
import sys, os, numpy as np, ifcopenshell, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from fig_renders_white_v7 import crop
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUTD = sys.argv[1] if len(sys.argv) > 1 else "/tmp/fw"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
C = ["Harare", "Regensburg", "Xian"]; NM = ["Harare", "Regensburg", "Xi'an"]
CLS = [("IfcBuildingStorey", "Levels (incl. roof)"), ("IfcSpace", "Spaces"), ("IfcWall", "Walls"), ("IfcWindow", "Windows"), ("IfcDoor", "Doors"),
       ("IfcSlab", "Slabs"), ("IfcShadingDevice", "Shading devices"), ("IfcSolarDevice", "PV arrays"), ("IfcMember", "Frame members")]
fs = [ifcopenshell.open(os.path.join(ROOT, "outputs", c.lower(), "bim_v3", f"{c}_B1_best.ifc")) for c in C]
rows = [[lab] + [str(len(f.by_type(k))) for f in fs] for k, lab in CLS if any(len(f.by_type(k)) for f in fs)]
rows.append(["Property sets"] + [f"{len(f.by_type('IfcPropertySet')):,}" for f in fs])
rows.append(["All products"] + [f"{len(f.by_type('IfcProduct')):,}" for f in fs])
fig = plt.figure(figsize=(7.48, 3.3))
axt = fig.add_axes([0.0, 0.03, 0.27, 0.87]); axt.axis("off"); axt.set_title("(a) IFC4 inventory, B1 design", loc="left", fontsize=7.5, fontweight="bold")
tb = axt.table(cellText=rows, colLabels=["Class"] + NM, loc="upper center", cellLoc="center", colWidths=[0.34, 0.18, 0.30, 0.18])
tb.auto_set_font_size(False); tb.set_fontsize(6.0); tb.scale(1, 1.2)
for (r, c), cell in tb.get_celld().items():
    cell.set_edgecolor("white"); cell.set_linewidth(0.8)
    if r == 0: cell.set_facecolor("#e8743b"); cell.get_text().set_color("white"); cell.get_text().set_fontweight("bold")
    elif r >= len(rows) - 1: cell.set_facecolor("#f3c6ad"); cell.get_text().set_fontweight("bold")
    else: cell.set_facecolor("#fbe3d6" if r % 2 else "#f8d3c0")
T = ["(b) Harare dwelling", "(c) Regensburg office", "(d) Xi'an residential"]
for k, c in enumerate(C):
    fig.text(0.295 + 0.237 * k, 0.93, T[k], fontsize=7.5, fontweight="bold")
    for j, (d, lab) in enumerate((("D0", "as found (D0)"), ("B1_best", "best B1"))):
        ax = fig.add_axes([0.29 + 0.237 * k, 0.48 - 0.46 * j, 0.225, 0.42]); ax.axis("off")
        im = crop(os.path.join(ROOT, "outputs", c.lower(), "bim_v3", f"{c}_{d}_render_white.png")); m = im.min(2) > 225; im[m] = 255; ax.imshow(im)
        ax.text(0.02, 0.98, lab, transform=ax.transAxes, fontsize=6.3, va="top", style="italic", color="#333")
for ext in ("png", "pdf"): fig.savefig(os.path.join(OUTD, f"fig02_case_overview_v7.{ext}"), dpi=500, bbox_inches="tight", facecolor="white")
print(rows)
