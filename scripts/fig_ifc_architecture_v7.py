"""Architectural figure of the three independently authored IFC models (authentic BIM geometry, not reconstructed).
Row 1: orthographic axonometric of the written-back IFC4 file (after schema repair), tessellated by IfcOpenShell with
       Lambert shading; windows coloured by the true orientation stored in LCBF_AdaptiveFacade; elements added by LCBF
       (IfcShadingDevice, IfcSolarDevice, IfcMember) in dark blue.
Row 2: plan of the external walls (coloured by true orientation) with the LCBF thermal-model rectangle (dashed),
       true-north arrow and 5 m scale bar; per-orientation wall-area deviation of the rectangle from report.json.
Output: outputs/figures_v3/fig_ifc_architecture_v7.{png,pdf}"""
import warnings; warnings.filterwarnings("ignore")
import sys, os, json, math, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import ifcopenshell, ifcopenshell.geom, ifcopenshell.util.element as UE
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.patches import Patch, Polygon
from matplotlib.lines import Line2D
from scipy.spatial import ConvexHull
from lcbf_mc import OUT

OD = os.path.join(OUT, "ifc_interop_v3"); FD = os.path.join(OUT, "figures_v3")
GS = ifcopenshell.geom.settings(); GS.set("use-world-coords", True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
OC = {"N": "#2166ac", "E": "#1b9e77", "S": "#d95f02", "W": "#7570b3"}
REP = {r["model"]: r for r in json.load(open(os.path.join(OD, "report.json")))}
LAB = {"Ifc4_SampleHouse": "(a) Xbim sample house (IFC4)", "Ifc4_Revit_ARC": "(b) Revit 2021 office model (IFC4)",
       "Ifc2x3_Duplex_Architecture": "(c) Revit 2011 duplex (IFC2X3 → IFC4)"}
LIGHT = np.array([-0.4, -0.6, 0.7]); LIGHT /= np.linalg.norm(LIGHT)


def tris(el):
    try: s = ifcopenshell.geom.create_shape(GS, el)
    except Exception: return None
    v = np.array(s.geometry.verts).reshape(-1, 3); f = np.array(s.geometry.faces).reshape(-1, 3)
    return v[f] if len(f) else None


def shade(T, rgb):
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    k = 0.55 + 0.45 * np.abs(n @ LIGHT); return np.clip(np.outer(k, np.array(matplotlib.colors.to_rgb(rgb))), 0, 1)


def label(az): return ["N", "E", "S", "W"][int(((az + 45) % 360) // 90)]


def axo(ax, f):
    allv = []
    for cls, col, a in (("IfcSlab", "#e6e1d8", 1.0), ("IfcRoof", "#b9a99a", 1.0), ("IfcWall", "#efece6", 1.0), ("IfcColumn", "#cfcac2", 1.0),
                        ("IfcBeam", "#cfcac2", 1.0), ("IfcStair", "#d8d3cb", 1.0), ("IfcRailing", "#9a948c", 1.0), ("IfcDoor", "#8c6d4f", 1.0),
                        ("IfcCurtainWall", "#a6cee3", 0.75), ("IfcPlate", "#a6cee3", 0.75)):
        T = [t for e in f.by_type(cls) for t in [tris(e)] if t is not None]
        if not T: continue
        T = np.concatenate(T); allv.append(T.reshape(-1, 3))
        ax.add_collection3d(Poly3DCollection(T, facecolors=shade(T, col), edgecolor=(0.25, 0.25, 0.25, 0.25), linewidths=0.05, alpha=a))
    for w in f.by_type("IfcWindow"):
        t = tris(w)
        if t is None: continue
        ps = UE.get_psets(w).get("LCBF_AdaptiveFacade"); col = OC.get(ps.get("Orientation"), "#555555") if ps else "#555555"
        ax.add_collection3d(Poly3DCollection(t, facecolors=shade(t, col), edgecolor="none")); allv.append(t.reshape(-1, 3))
    for cls in ("IfcShadingDevice", "IfcSolarDevice", "IfcMember"):
        for e in f.by_type(cls):
            if not UE.get_psets(e).get("LCBF_Provenance") and not any(k.startswith("LCBF") for k in UE.get_psets(e)): continue
            t = tris(e)
            if t is not None: ax.add_collection3d(Poly3DCollection(t, facecolors=shade(t, "#08306b"), edgecolor="none")); allv.append(t.reshape(-1, 3))
    V = np.concatenate(allv); lo, hi = V.min(0), V.max(0)
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2]); ax.set_box_aspect(tuple(np.maximum(hi - lo, 1e-3)), zoom=1.15)
    ax.set_proj_type("ortho"); ax.view_init(elev=28, azim=-55); ax.set_axis_off()


def plan(ax, f, rep):
    tn = rep["import_summary"]["true_north_deg"]; walls = [w for w in f.by_type("IfcWall")]
    geo = {w.GlobalId: tris(w) for w in walls}; geo = {k: v for k, v in geo.items() if v is not None}
    xy = np.vstack([v.reshape(-1, 3)[:, :2] for v in geo.values()]); hull = xy[ConvexHull(xy).vertices]
    for w in walls:
        T = geo.get(w.GlobalId)
        if T is None: continue
        v = T.reshape(-1, 3); ie = UE.get_psets(w).get("Pset_WallCommon", {}).get("IsExternal")
        P = v[:, :2]; c = P.mean(0)
        if ie is None:
            d = min(np.linalg.norm(c - (hull[i] + np.clip(np.dot(c - hull[i], hull[(i + 1) % len(hull)] - hull[i]) / max(np.dot(hull[(i + 1) % len(hull)] - hull[i], hull[(i + 1) % len(hull)] - hull[i]), 1e-12), 0, 1) * (hull[(i + 1) % len(hull)] - hull[i]))) for i in range(len(hull)))
            ie = d < 1.0
        if len(P) >= 3:
            try: hp = P[ConvexHull(P).vertices]
            except Exception: continue
        else: continue
        col = "#d9d9d9"
        if ie:
            q = P - c; _, _, vt = np.linalg.svd(q, full_matrices=False); dd = vt[0]; nrm = np.array([dd[1], -dd[0]])
            if np.dot(c - hull.mean(0), nrm) < 0: nrm = -nrm
            col = OC[label((math.degrees(math.atan2(nrm[0], nrm[1])) + tn) % 360)]
        ax.add_patch(Polygon(hp, closed=True, facecolor=col, edgecolor="none"))
    b = rep["b_dict"]; L, W, na = b["L"], b["W"], b["north_axis"]; a = math.radians(-na)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]); cen = hull.mean(0)
    rect = (np.array([[-L / 2, -W / 2], [L / 2, -W / 2], [L / 2, W / 2], [-L / 2, W / 2]]) @ R.T) + cen
    ax.add_patch(Polygon(rect, closed=True, fill=False, ls="--", lw=0.8, edgecolor="k"))
    lo, hi = xy.min(0), xy.max(0); span = (hi - lo).max(); ax.set_xlim(lo[0] - 0.08 * span, hi[0] + 0.08 * span); ax.set_ylim(lo[1] - 0.12 * span, hi[1] + 0.08 * span)
    ax.set_aspect("equal"); ax.set_axis_off()
    x0, y0 = lo[0], lo[1] - 0.09 * span; ax.plot([x0, x0 + 5], [y0, y0], "k-", lw=1.5); ax.text(x0 + 2.5, y0 + 0.015 * span, "5 m", ha="center", va="bottom", fontsize=6.5)
    xa, ya = hi[0] + 0.02 * span, hi[1] - 0.12 * span; t = math.radians(tn)
    ax.annotate("", xy=(xa + 0.1 * span * math.sin(-t), ya + 0.1 * span * math.cos(t)), xytext=(xa, ya), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="k"))
    ax.text(xa + 0.12 * span * math.sin(-t), ya + 0.12 * span * math.cos(t), "N", ha="center", va="center", fontsize=7, fontweight="bold")
    wl = rep["abstraction_loss"]["wall_area_rel"]
    ax.text(0.5, -0.02, "Δ wall area: " + ", ".join(f"{k} {100 * wl[k]:+.0f}%" for k in "NESW" if k in wl), transform=ax.transAxes, ha="center", va="top", fontsize=6.5)


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 7.5})
    fig = plt.figure(figsize=(7.48, 3.2))
    for k, tag in enumerate(LAB):
        fn = os.path.join(OD, tag, tag + "_LCBF_IFC4_valid.ifc"); f = ifcopenshell.open(fn); rep = REP[tag]
        ax = fig.add_subplot(1, 3, k + 1); plan(ax, f, rep); fig.text(0.01 + k / 3, 0.95, ["(a) Xbim sample house (IFC4)", "(b) Revit 2021 office (IFC4)", "(c) Revit 2011 duplex (IFC2X3)"][k], fontsize=7.5, fontweight="bold")
    h = [Patch(color=c, label=f"{o}-facing wall/window") for o, c in OC.items()] + [Patch(color="#a6cee3", label="curtain wall"),
         Line2D([], [], ls="--", color="k", lw=0.8, label="thermal-model rectangle")]
    fig.legend(handles=h, loc="lower center", ncol=6, fontsize=6.3, frameon=False, handlelength=1.4, columnspacing=1.0, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.2, wspace=0.08)
    for ext in ("png", "pdf"): fig.savefig(os.path.join(FD, f"fig_ifc_architecture_v7.{ext}"), dpi=500)
    print("ok")
