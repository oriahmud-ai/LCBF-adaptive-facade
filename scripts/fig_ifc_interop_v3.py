"""3D figure of the three independently authored IFC models after LCBF import, analysis and IFC4 write-back.
Geometry is tessellated by IfcOpenShell from the written files; windows that received the LCBF_AdaptiveFacade property set
are coloured by the orientation assigned by the importer. Output: outputs/figures_v3/fig_ifc_interop_v3.{png,pdf}"""
import warnings; warnings.filterwarnings("ignore")
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import ifcopenshell, ifcopenshell.geom, ifcopenshell.util.element as UE
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.patches import Patch
from lcbf_mc import OUT

OD = os.path.join(OUT, "ifc_interop_v3"); FD = os.path.join(OUT, "figures_v3"); os.makedirs(FD, exist_ok=True)
GS = ifcopenshell.geom.settings(); GS.set("use-world-coords", True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
OC = {"N": "#1f77b4", "E": "#2ca02c", "S": "#d62728", "W": "#ff7f0e"}
REP = {r["model"]: r for r in json.load(open(os.path.join(OD, "report.json")))}
LAB = {"Ifc4_SampleHouse": "(a) Xbim sample house, IFC4", "Ifc4_Revit_ARC": "(b) Revit 2021 export, IFC4", "Ifc2x3_Duplex_Architecture": "(c) Revit 2011 duplex, IFC2X3 → IFC4"}


def tris(el):
    try:
        s = ifcopenshell.geom.create_shape(GS, el)
    except Exception:
        return None
    v = np.array(s.geometry.verts).reshape(-1, 3); f = np.array(s.geometry.faces).reshape(-1, 3)
    return v[f] if len(f) else None


def panel(ax, tag):
    f = ifcopenshell.open(os.path.join(OD, tag, tag + "_LCBF_IFC4.ifc")); rep = REP[tag]
    groups = [("IfcSlab", "#d9d9d9", 0.35), ("IfcRoof", "#bdbdbd", 0.25), ("IfcWall", "#9e9e9e", 0.55), ("IfcCurtainWall", "#6baed6", 0.5), ("IfcPlate", "#6baed6", 0.5)]
    allv = []
    for cls, col, a in groups:
        T = [t for e in f.by_type(cls) for t in [tris(e)] if t is not None]
        if not T: continue
        T = np.concatenate(T); allv.append(T.reshape(-1, 3))
        ax.add_collection3d(Poly3DCollection(T, facecolor=col, edgecolor="none", alpha=a))
    n_lcbf = 0
    for w in f.by_type("IfcWindow"):
        ps = UE.get_psets(w).get("LCBF_AdaptiveFacade"); t = tris(w)
        if t is None: continue
        col = OC.get(ps["Orientation"], "k") if ps else "#444444"; n_lcbf += bool(ps)
        ax.add_collection3d(Poly3DCollection(t, facecolor=col, edgecolor="none", alpha=0.95)); allv.append(t.reshape(-1, 3))
    V = np.concatenate(allv); lo, hi = V.min(0), V.max(0); c = (lo + hi) / 2; r = (hi - lo).max() / 2
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    ax.set_box_aspect(tuple(hi - lo), zoom=1.15); ax.view_init(elev=24, azim=-58)
    ax.set_xlabel("x (m)", labelpad=-6); ax.set_ylabel("y (m)", labelpad=-6); ax.set_zlabel("z (m)", labelpad=-6); ax.tick_params(labelsize=5, pad=-3)
    rt = rep["roundtrip"]; mig = rep.get("migration")
    txt = (f"GUIDs kept {rt['guids_preserved']:,}/{rt['guids_orig']:,}; properties lost {rt['props_changed_or_lost']}/{rt['props_orig']:,}\n"
           f"geometry Δvolume {rt['geom_max_rel_vol']:.0f} ({rt['geom_common']} elements)\n"
           f"write-back: {n_lcbf} windows, {rep['n_new_elements']} new elements\n"
           f"schema issues in/out: {rep['validation_input']['n_issues']}/{rep['validation_output']['n_issues']}")
    ax.set_title(LAB[tag] + "\n" + txt, loc="left", fontsize=6)


if __name__ == "__main__":
    fig = plt.figure(figsize=(7.2, 3.4))
    for k, tag in enumerate(LAB):
        panel(fig.add_subplot(1, 3, k + 1, projection="3d"), tag)
    fig.legend(handles=[Patch(color=c, label=f"window, {o}-facing") for o, c in OC.items()] + [Patch(color="#6baed6", label="curtain wall"), Patch(color="#9e9e9e", label="wall")],
               loc="lower center", ncol=6, fontsize=6, frameon=False)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.80, bottom=0.08, wspace=0.12)
    for ext in ("png", "pdf"): fig.savefig(os.path.join(FD, f"fig_ifc_interop_v3.{ext}"), dpi=500)
