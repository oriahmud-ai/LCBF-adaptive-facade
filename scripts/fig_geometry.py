import os as _os; LCBF_ROOT = _os.environ.get("LCBF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
"""Fig. 3D building representations + multi-zone plans for the three cases.
Harare: conceptual massing only (figured plan 12.6 x 8.3 m, wall plate 3.0 m; the seven-block decomposition
and roof geometry of Table S4 were not available here, so a single hipped volume is drawn and labelled CONCEPTUAL).
Regensburg / Xi'an: reconstructed geometry exactly as simulated (core-perimeter / quadrant zoning)."""
import sys, math, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
sys.path.insert(0, LCBF_ROOT + "/scripts")
from lcbf_mc import model as M
from pathlib import Path; OUT = Path(LCBF_ROOT + "/outputs")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
ZC = {"S": "#e8a33d", "E": "#5b8fd1", "N": "#7cb27a", "W": "#c46a8a", "C": "#bdbdbd",
      "Z1": "#e8a33d", "Z2": "#7cb27a", "Z3": "#5b8fd1", "Z4": "#c46a8a"}

def rot(p, ang):
    a = math.radians(-ang); c, s = math.cos(a), math.sin(a)
    return (p[0] * c - p[1] * s, p[0] * s + p[1] * c)

def box_faces(poly, z0, z1):
    f = [[(*q, z0) for q in poly], [(*q, z1) for q in poly]]
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        f.append([(*a, z0), (*b, z0), (*b, z1), (*a, z1)])
    return f

def draw_case(ax, b, title):
    zs = M.zones(b); H = b["storey_h"]; na = b["north_axis"]
    outline = [(0, 0), (b["L"], 0), (b["L"], b["W"]), (0, b["W"])]
    for z in zs:
        poly = [rot(p, na) for p in z["poly"]]
        ax.add_collection3d(Poly3DCollection(box_faces(poly, z["z0"], z["z1"]), facecolor=ZC[z["key"]],
                                             edgecolor="k", linewidths=0.15, alpha=0.18))
    # windows as ribbon strips on each exterior edge per floor (area = WWR x wall)
    for f in range(b["floors"]):
        for i in range(4):
            p1, p2 = outline[i], outline[(i + 1) % 4]
            lab, _ = M.facade_of_edge(p1, p2, 0)
            w = b["wwr"][lab]; hw = H * w / 0.9  # strip occupying 90% of length
            zc = f * H + 0.9; e = 0.9
            a = (p1[0] + (p2[0] - p1[0]) * (1 - e) / 2, p1[1] + (p2[1] - p1[1]) * (1 - e) / 2)
            c = (p1[0] + (p2[0] - p1[0]) * (1 + e) / 2, p1[1] + (p2[1] - p1[1]) * (1 + e) / 2)
            a, c = rot(a, na), rot(c, na)
            ax.add_collection3d(Poly3DCollection([[(*a, zc), (*c, zc), (*c, zc + hw), (*a, zc + hw)]],
                                                 facecolor="#3a6ea5", edgecolor="#1d3c5e", linewidths=0.3, alpha=0.85))
    ro = [rot(p, na) for p in outline]
    Ht = b["floors"] * H
    for i in range(4):
        a, c = ro[i], ro[(i + 1) % 4]
        for zz in (0, Ht): ax.plot([a[0], c[0]], [a[1], c[1]], [zz, zz], "k-", lw=0.8)
        ax.plot([a[0], a[0]], [a[1], a[1]], [0, Ht], "k-", lw=0.8)
    finish(ax, max(b["L"], b["W"]), b["floors"] * H, title)

def finish(ax, span, ht, title):
    r = span * 0.62
    ax.set_xlim(-r * 0.3, r * 1.5); ax.set_ylim(-r * 0.5, r * 1.3); ax.set_zlim(0, max(ht, span * 0.5))
    ax.set_box_aspect((1.8 * r, 1.8 * r, max(ht, span * 0.5)))
    ax.view_init(24, -58); ax.set_title(title, fontsize=8.5)
    ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)"); ax.set_zlabel("z (m)")
    ax.quiver(-r * 0.25, -r * 0.45, 0, 0, r * 0.3, 0, color="r", lw=1.2); ax.text(-r * 0.25, -r * 0.1, 0, "N", color="r", fontsize=8)

def draw_harare(ax):
    L, W, Hp = 12.6, 8.3, 3.0
    ax.add_collection3d(Poly3DCollection(box_faces([(0, 0), (L, 0), (L, W), (0, W)], 0, Hp), facecolor="#d9c3a3",
                                         edgecolor="k", linewidths=0.6, alpha=0.35))
    rh = 2.0; rid = [(W / 2, W / 2, Hp + rh), (L - W / 2, W / 2, Hp + rh)]   # assumed hip roof (illustrative only)
    ax.add_collection3d(Poly3DCollection([[(0, 0, Hp), (L, 0, Hp), rid[1], rid[0]], [(0, W, Hp), (L, W, Hp), rid[1], rid[0]],
                                          [(0, 0, Hp), (0, W, Hp), rid[0]], [(L, 0, Hp), (L, W, Hp), rid[1]]],
                                         facecolor="#9b6b4a", edgecolor="k", linewidths=0.5, alpha=0.6))
    # glazing: north (equator-facing, +y) WWR 20.3 %, east WWR 8.5 % (manuscript); position schematic
    for (x0, x1, y, wwr) in [(1.0, L - 1.0, W, 0.203)]:
        h = Hp * wwr * L / (x1 - x0)
        ax.add_collection3d(Poly3DCollection([[(x0, y, 0.9), (x1, y, 0.9), (x1, y, 0.9 + h), (x0, y, 0.9 + h)]], facecolor="#3a6ea5", alpha=0.85))
    h = Hp * 0.085 * W / (W - 2)
    ax.add_collection3d(Poly3DCollection([[(L, 1, 0.9), (L, W - 1, 0.9), (L, W - 1, 0.9 + h), (L, 1, 0.9 + h)]], facecolor="#3a6ea5", alpha=0.85))
    finish(ax, L, Hp + rh, "(a) Harare — CONCEPTUAL\n12.6 × 8.3 m, 1 storey")

if __name__ == "__main__":
    fig = plt.figure(figsize=(7.48, 3.4), dpi=300)
    b1, b2 = M.regensburg(), M.xian()
    ax = fig.add_subplot(131, projection="3d"); draw_harare(ax)
    ax = fig.add_subplot(132, projection="3d"); draw_case(ax, b1, "(b) Regensburg — RECONSTRUCTED\n27 × 14.7 m, 3 storeys, 15 zones")
    ax = fig.add_subplot(133, projection="3d"); draw_case(ax, b2, "(c) Xi'an — RECONSTRUCTED\n24 × 11.75 m, 6 storeys, 24 zones")
    fig.tight_layout(); fig.savefig(OUT / "figures/fig_3d_models.png"); fig.savefig(OUT / "figures/fig_3d_models.pdf")
    # zone plans
    fig, axs = plt.subplots(1, 2, figsize=(7.48, 2.6), dpi=300)
    for ax, b, t in [(axs[0], b1, "Regensburg: core + 4 perimeter zones (4.5 m) × 3 floors"),
                     (axs[1], b2, "Xi'an: 4 quadrant zones × 6 floors")]:
        for k, p in b["plan"].items():
            P = np.array(p + [p[0]]); ax.fill(P[:, 0], P[:, 1], color=ZC[k], alpha=0.5, ec="k", lw=0.6)
            c = np.mean(p, axis=0); a = M.poly_area(p)
            ax.text(c[0], c[1], f"{k}\n{a:.1f} m²", ha="center", va="center", fontsize=7)
        ax.set_aspect("equal"); ax.set_title(t, fontsize=8); ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
        s = M.summary(b); ax.set_title(t + f"\nmodelled floor area {s['floor_area']:.1f} m² (published {b['gfa_published']:.0f} m²)", fontsize=7.5)
    fig.tight_layout(); fig.savefig(OUT / "figures/fig_zone_plans.png"); fig.savefig(OUT / "figures/fig_zone_plans.pdf")
    print("ok")
