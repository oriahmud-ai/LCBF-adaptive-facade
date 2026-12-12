"""OpenSeesPy 3D analysis and figure of the louvre support frame on the longest façade of each building.
The frame (aluminium RHS posts continuous over the storeys at 1.5 m spacing, anchored at every slab, two RHS60x40x3
rails per storey) is built with the reliability-designed post section of structure.design and analysed in OpenSeesPy 3.8
under the ULS combination 1.35 G + 1.5 W (EN 1990). Utilisation per element: sigma_Ed / (f_o / gamma_M1) with
sigma_Ed = |N|/A + |M_y|/W_y + |M_z|/W_z (end with the larger value). Results: outputs/figures_v2/opensees3d_<case>.json"""
import warnings; warnings.filterwarnings("ignore")
import sys, os, json, math, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import openseespy.opensees as ops
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from lcbf_mc import model as M, structure as S, OUT
from case_setup import setup

FD = os.path.join(OUT, "figures_v3"); os.makedirs(FD, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.titlesize": 8})


def dims(name):
    h, b, t = [int(v) / 1000 for v in name[3:].split("x")]; return h, b, t


def frame(case):
    b, epw, cal = setup(case); H, n = b["storey_h"], b["floors"]
    d = S.design(case, H, n, "louvre"); sec = d["section"]; wk = S.WIND[case]["wk"]; qd = S.DEAD["louvre"]
    L = max(math.dist(p1, p2) for z in M.zones(b) if z["floor"] == 0 for p1, p2, lab, az in z["ext"] if M.wwr_of(b, M.as_drawn(b), lab) > 0) if case != "Regensburg" else b["L"]
    n_posts = int(math.ceil(L / S.SPACING)) + 1; rp = 2
    ops.wipe(); ops.model("basic", "-ndm", 3, "-ndf", 6)
    levels = [k * H / rp for k in range(n * rp + 1)]; nid = lambda i, k: 1 + i * 1000 + k; XYZ = {}
    for i in range(n_posts):
        for k, z in enumerate(levels):
            ops.node(nid(i, k), i * S.SPACING, 0.0, z); XYZ[nid(i, k)] = (i * S.SPACING, 0.0, z)
            if k % rp == 0: ops.fix(nid(i, k), 1, 1, 1 if k == 0 else 0, 0, 0, 1)
    ops.geomTransf("Linear", 1, 1.0, 0.0, 0.0); ops.geomTransf("Linear", 2, 0.0, 0.0, 1.0)
    E = {}; e = 1
    for i in range(n_posts):
        for k in range(len(levels) - 1):
            ops.element("elasticBeamColumn", e, nid(i, k), nid(i, k + 1), sec["A"], S.E_AL, S.G_AL, sec["J"], sec["Iz"], sec["Iy"], 1); E[e] = ("post", nid(i, k), nid(i, k + 1)); e += 1
    for k in range(1, len(levels)):
        for i in range(n_posts - 1):
            R_ = S.RAIL; ops.element("elasticBeamColumn", e, nid(i, k), nid(i + 1, k), R_["A"], S.E_AL, S.G_AL, R_["J"], R_["Iy"], R_["Iz"], 2); E[e] = ("rail", nid(i, k), nid(i + 1, k)); e += 1
    ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1); th_ = H / rp
    for i in range(n_posts):
        tw = S.SPACING if 0 < i < n_posts - 1 else S.SPACING / 2
        for k in range(len(levels)):
            th = th_ if 0 < k < len(levels) - 1 else th_ / 2; Fw = 1.5 * wk * tw * th; Fg = 1.35 * qd * tw * th
            ops.load(nid(i, k), 0.0, Fw, -Fg, Fg * 0.10, 0.0, 0.0)
    ops.system("BandGen"); ops.numberer("RCM"); ops.constraints("Plain"); ops.integrator("LoadControl", 1.0); ops.algorithm("Linear"); ops.analysis("Static"); ops.analyze(1)
    U = {t: np.array(ops.nodeDisp(t)[:3]) for t in XYZ}
    fd = S.F_O / S.GM1; hp, bp, tp = dims(sec["name"]); res = {}
    Wp_loc_y = sec["Iz"] / (bp / 2); Wp_loc_z = sec["W"]
    R_ = S.RAIL; Wr_y = R_["Iy"] / 0.03; Wr_z = R_["Iz"] / 0.02
    for el, (kind, a, c) in E.items():
        f = ops.eleResponse(el, "localForce"); util = 0.0   # local [N Vy Vz T My Mz] at i and j
        A, Wy, Wz = (sec["A"], Wp_loc_y, Wp_loc_z) if kind == "post" else (R_["A"], Wr_y, Wr_z)
        for o in (0, 6):
            s = abs(f[o + 0]) / A + abs(f[o + 4]) / Wy + abs(f[o + 5]) / Wz
            util = max(util, s / fd)
        res[el] = util
    ops.wipe()
    dmax = max(np.linalg.norm(u) for u in U.values()); crit = max(res, key=res.get)
    info = dict(case=case, section=sec["name"], beta=d["form"]["beta"], util_uls_design=d["checks"]["util_uls"], util_sls_design=d["checks"]["util_sls"],
                facade_length=L, n_posts=n_posts, storeys=n, nodes=len(XYZ), elements=len(E), wk=wk, max_util=res[crit], crit_element=E[crit][0],
                crit_xyz=list(np.mean([XYZ[E[crit][1]], XYZ[E[crit][2]]], axis=0)), max_disp_mm=dmax * 1000)
    return XYZ, U, E, res, info


def draw(ax, XYZ, U, E, res, info, scale, title, norm_u, norm_d):
    seg0 = [[XYZ[a], XYZ[c]] for _, a, c in E.values()]
    ax.add_collection3d(Line3DCollection(seg0, colors="0.75", linewidths=0.4, linestyles="--"))
    segd = [[np.array(XYZ[a]) + scale * U[a], np.array(XYZ[c]) + scale * U[c]] for _, a, c in E.values()]
    cu = [cm.plasma(norm_u(res[e])) for e in E]; lw = [1.6 if E[e][0] == "post" else 0.8 for e in E]
    ax.add_collection3d(Line3DCollection(segd, colors=cu, linewidths=lw))
    P = np.array([np.array(XYZ[t]) + scale * U[t] for t in XYZ]); dmag = np.array([np.linalg.norm(U[t]) * 1000 for t in XYZ])
    ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=dmag, cmap="viridis", norm=norm_d, s=4, depthshade=False)
    ce = max(res, key=res.get); cx = (np.array(XYZ[E[ce][1]]) + scale * U[E[ce][1]] + np.array(XYZ[E[ce][2]]) + scale * U[E[ce][2]]) / 2
    ax.scatter([cx[0]], [cx[1]], [cx[2]], marker="*", s=70, c="red", edgecolors="k", linewidths=0.4, zorder=10)
    # supports: slab anchors (restrained x, y; pinned in bending) and base (also restrained vertically)
    anc = [t for t in XYZ if (t % 1000 - 1) % 2 == 0]
    A_ = np.array([XYZ[t] for t in anc]); base = A_[:, 2] < 1e-9
    ax.scatter(A_[~base, 0], A_[~base, 1] - 0.08, A_[~base, 2], marker=">", s=9, c="k", depthshade=False)
    ax.scatter(A_[base, 0], A_[base, 1], A_[base, 2] - 0.12, marker="^", s=16, c="k", depthshade=False)
    # wind load arrows (ULS 1.5 w_k, acting in +y) on the nodes of the last post column and of the top rail
    xs_ = sorted({p[0] for p in XYZ.values()}); zl = sorted({p[2] for p in XYZ.values()})
    pts = [p for p in XYZ.values() if abs(p[0] - xs_[0]) < 1e-9] + [p for p in XYZ.values() if abs(p[2] - zl[-1]) < 1e-9 and p[0] > xs_[0]]
    P_ = np.array(pts)
    ax.quiver(P_[:, 0], P_[:, 1] - 0.7, P_[:, 2], np.zeros(len(P_)), np.full(len(P_), 0.6), np.zeros(len(P_)), color="tab:blue", linewidth=0.9, arrow_length_ratio=0.4)
    ax.text2D(0.02, 0.88, f"★ {E[ce][0]} x = {cx[0]:.1f} m, z = {np.mean([XYZ[E[ce][1]][2], XYZ[E[ce][2]][2]]):.1f} m\n   utilisation {res[ce]:.2f}",
              transform=ax.transAxes, fontsize=5.5, color="darkred")
    xs = [p[0] for p in XYZ.values()]; zs = [p[2] for p in XYZ.values()]
    ax.set_xlim(min(xs), max(xs)); ax.set_ylim(-0.8, 1.2); ax.set_yticks([0, 1]); ax.set_zlim(0, max(zs))
    ax.set_box_aspect((max(xs) - min(xs), 2.5, max(zs)), zoom=0.9); ax.view_init(elev=16, azim=-40)
    ax.set_xlabel("x along façade (m)", labelpad=-2); ax.set_ylabel("y (m)", labelpad=-6); ax.set_zlabel("z (m)", labelpad=-3)
    ax.tick_params(pad=-2, labelsize=5); ax.set_title(title, loc="left", fontsize=7)


if __name__ == "__main__":
    cases = ["Harare", "Regensburg", "Xian"]; out = {}; data = {}
    for c in cases:
        data[c] = frame(c); out[c] = data[c][4]; print(c, data[c][4])
    umax = max(max(d[3].values()) for d in data.values()); dmx = max(d[4]["max_disp_mm"] for d in data.values())
    norm_u = colors.Normalize(0, max(1.0, umax)); norm_d = colors.Normalize(0, dmx)
    fig = plt.figure(figsize=(7.2, 4.6))
    labels = {"Harare": "Harare dwelling", "Regensburg": "Regensburg office", "Xian": "Xi'an residential"}
    for k, c in enumerate(cases):
        XYZ, U, E, res, info = data[c]; ax = fig.add_subplot(1, 3, k + 1, projection="3d"); scale = round(0.8 / max(info["max_disp_mm"] / 1000, 1e-6), -1)
        draw(ax, XYZ, U, E, res, info, scale, f"({'abc'[k]}) {labels[c]}\n{info['section'].replace('x', '×')} posts @ 1.5 m, β = {info['beta']:.2f}\nw$_k$ = {info['wk']/1000:.2f} kPa; deformation ×{scale:.0f}\nmax |δ| = {info['max_disp_mm']:.1f} mm (ULS)", norm_u, norm_d)
    cax1 = fig.add_axes([0.12, 0.17, 0.3, 0.02]); cax2 = fig.add_axes([0.58, 0.17, 0.3, 0.02])
    fig.colorbar(cm.ScalarMappable(norm=norm_u, cmap="plasma"), cax=cax1, orientation="horizontal", label="ULS utilisation σ$_{Ed}$/(f$_o$/γ$_{M1}$)")
    fig.colorbar(cm.ScalarMappable(norm=norm_d, cmap="viridis"), cax=cax2, orientation="horizontal", label="nodal displacement |δ| (mm)")
    fig.text(0.5, 0.02, "ULS 1.35G + 1.5W (EN 1990); blue arrows: wind load (+y, shown on the first post and the top rail); grey dashed: undeformed\n▲ base anchor (u$_x$, u$_y$, u$_z$, θ$_z$ restrained)   ▶ slab anchor (u$_x$, u$_y$, θ$_z$ restrained)   ★ critical element   thick: posts; thin: RHS60×40×3 rails",
             ha="center", fontsize=6)
    fig.subplots_adjust(left=0.0, right=0.98, top=0.84, bottom=0.25, wspace=0.12)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FD, f"fig_opensees3d_v3.{ext}"), dpi=600)
    json.dump(out, open(os.path.join(FD, "opensees3d_results_v3.json"), "w"), indent=1, default=float)
