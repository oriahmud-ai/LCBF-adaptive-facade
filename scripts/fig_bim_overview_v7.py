"""BIM overview of the three independently authored IFC models: (a) element inventory counted from the files,
(b)-(d) 3D views of the written-back IFC4 geometry (same renderer as fig_ifc_architecture_v7)."""
import warnings; warnings.filterwarnings("ignore")
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import fig_ifc_architecture_v7 as A
import ifcopenshell, matplotlib.pyplot as plt
from matplotlib.patches import Patch
OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/fw"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
TAGS = list(A.LAB); NAMES = ["House", "Office", "Duplex"]
CLS = [("IfcSpace", "Spaces"), ("IfcWall", "Walls"), ("IfcWindow", "Windows"), ("IfcDoor", "Doors"), ("IfcSlab", "Slabs"),
       ("IfcRoof", "Roofs"), ("IfcCurtainWall", "Curtain walls"), ("IfcColumn", "Columns"), ("IfcBeam", "Beams"),
       ("IfcStair", "Stairs"), ("IfcShadingDevice", "Shading (LCBF)"), ("IfcSolarDevice", "PV (LCBF)"), ("IfcMember", "Frame (LCBF)")]
files = [ifcopenshell.open(os.path.join(A.OD, t, t + "_LCBF_IFC4_valid.ifc")) for t in TAGS]
rows = []
for c, lab in CLS:
    n = [len(f.by_type(c)) for f in files]
    if any(n): rows.append([lab] + [f"{x:,}" for x in n])
rows.append(["Property sets"] + [f"{len(f.by_type('IfcPropertySet')):,}" for f in files])
rows.append(["All products"] + [f"{len(f.by_type('IfcProduct')):,}" for f in files])
fig = plt.figure(figsize=(7.48, 3.3))
axt = fig.add_axes([0.0, 0.04, 0.29, 0.86]); axt.axis("off")
axt.set_title("(a) IFC inventory", loc="left", fontsize=8, fontweight="bold")
tb = axt.table(cellText=rows, colLabels=["Class"] + NAMES, loc="upper center", cellLoc="center", colWidths=[0.34, 0.22, 0.22, 0.22])
tb.auto_set_font_size(False); tb.set_fontsize(6.2); tb.scale(1, 1.08)
for (r, c), cell in tb.get_celld().items():
    cell.set_edgecolor("white"); cell.set_linewidth(0.8)
    if r == 0: cell.set_facecolor("#e8743b"); cell.get_text().set_color("white"); cell.get_text().set_fontweight("bold")
    elif r >= len(rows) - 1: cell.set_facecolor("#f3c6ad"); cell.get_text().set_fontweight("bold")
    else: cell.set_facecolor("#fbe3d6" if r % 2 else "#f8d3c0")
for k, (t, f) in enumerate(zip(TAGS, files)):
    ax = fig.add_axes([0.30 + 0.235 * k, 0.0, 0.25, 0.95], projection="3d"); ax.set_facecolor("none"); ax.patch.set_alpha(0); A.axo(ax, f)
    fig.text(0.30 + 0.245 * k, 0.9, ["(b) Xbim sample house", "(c) Revit 2021 office", "(d) Revit 2011 duplex"][k], fontsize=8, fontweight="bold")
h = [Patch(color="#c8c2b8", label="authored IFC elements"), Patch(color="#08306b", label="shading, PV and frame written back by LCBF")]
fig.legend(handles=h, loc="lower center", ncol=2, fontsize=7, frameon=False, bbox_to_anchor=(0.65, -0.01))
for ext in ("png", "pdf"): fig.savefig(os.path.join(OUT, f"fig_bim_overview_v7.{ext}"), dpi=500, bbox_inches="tight", facecolor="white")
print(rows)
