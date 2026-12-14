"""Added figures of the revised manuscript: Figs 21-23 (main text, Section 4.11) and Figs S12-S19 (supplement).
Drawn only from executed model outputs: results/g0_operational.json, results/g0_hourly_<case>.npz (g0_operational.py),
results/r7_radiance_daylight.json (archived explicit-state Radiance runs), results/r5_climate_mechanisms.json (daylight-linked
dimming runs) and the archived Monte Carlo samples (outputs/<case>/uncertainty_v3/mc_samples.npz). Schematic panels (Fig. S13)
are labelled as schematics and carry only the parameters used by the model. No value is interpolated or invented.
Each figure is written as PNG (600 dpi), PDF and SVG (editable vector)."""
from common import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.colors as mcolors, matplotlib.patches as mp
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from lcbf_mc.idf import EC, LOUVRE_SF, LOUVRE_VF
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.edgecolor": "#666666", "savefig.bbox": "tight",
                     "hatch.linewidth": 0.6})
CC = {"Harare": "#257de0", "Regensburg": "#f47230", "Xian": "#00b894"}
LAB = {"Harare": "Harare", "Regensburg": "Regensburg", "Xian": "Xi'an"}
DS = {"D0": "D0", "D0_ECL": "D0+ECL", "O1": "O1", "O2": "O2", "B1_best": "B1", "B4_a0": "B4 α=0", "B4_a0.05": "B4 α=5%"}
SEQ = mcolors.LinearSegmentedColormap.from_list("seq", ["#eef4fc", "#257de0", "#0b3a73"])
HOT = mcolors.LinearSegmentedColormap.from_list("hot", ["#0b3a73", "#7fb0ea", "#f2f2f2", "#f4a47a", "#a8360b"])
SUN = mcolors.LinearSegmentedColormap.from_list("sun", ["#fbfbfb", "#f6d77a", "#f47230", "#7a1f04"])
DIV = mcolors.LinearSegmentedColormap.from_list("div", ["#257de0", "#f2f2f2", "#f47230"])
EU = {"heat_el": ("Heating", "#c8452a"), "cool_el": ("Cooling", "#257de0"), "light_el": ("Lighting", "#e8b923"),
      "equip_el": ("Equipment", "#7f7f7f"), "base_el": ("Base load / DHW", "#c9c9c9")}
TINT = ["#dbe9fa", "#7fb0ea", "#1f5fae"]
G0 = json.load(open("results/g0_operational.json")); R7 = json.load(open("results/r7_radiance_daylight.json"))
R5 = json.load(open("results/r5_climate_mechanisms.json"))["own"]
os.makedirs("figures", exist_ok=True)
def save(fig, name):
    for ext in ("png", "pdf", "svg"): fig.savefig(f"figures/{name}.{ext}", dpi=600 if ext == "png" else None)
    plt.close(fig); print("saved", name)
MON = list("JFMAMJJASOND")

# ======================= Fig 21: annual façade operating states (stacked percentages) =======================
fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.3), sharex=True)
for ax, case in zip(axs, CASES):
    S = G0[case]["states"]; rows = []
    for k in DESIGNS:
        x = final_designs(case)[k]["x"]
        if not (x.get("ec") or x.get("louvre")): continue
        facs = [f for f in ("N", "E", "S", "W") if f in S[k] and S[k][f]["window_m2"] > 0.05] if k in ("D0_ECL", "O2") else []
        for f in facs: rows.append((f"{DS[k]} · {f}", np.array(S[k][f]["counts"])))
        rows.append((f"{DS[k]} · all", np.array(S[k]["_all"]["counts"])))
    y = np.arange(len(rows))[::-1]
    for yi, (lab, cnt) in zip(y, rows):
        sh = 100 * cnt / cnt.sum(); left = 0
        for s in range(6):
            if sh[s] <= 0: continue
            ax.barh(yi, sh[s], left=left, color=TINT[s % 3], edgecolor="white", linewidth=0.6, hatch="////" if s >= 3 else None, height=0.78)
            if sh[s] >= 9 and s < 3: ax.text(left + sh[s] / 2, yi, f"{sh[s]:.0f}", ha="center", va="center", fontsize=5.8, color="#191919" if s % 3 < 2 else "white")
            left += sh[s]
        if lab.endswith("all"): ax.axhline(yi - 0.5, color="#999999", lw=0.5)
        dep = 100 * cnt[3:].sum() / cnt.sum()
        if dep >= 0.5: ax.text(101, yi, f"{dep:.0f}", va="center", fontsize=5.5, color="#a8360b")
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=6.3); ax.set_xlim(0, 100); ax.grid(axis="y", visible=False)
    ax.set_title(LAB[case]); ax.set_xlabel("Share of occupied daylit hours (%)")
    ax.text(101, y[0] + 0.9, "louvre\n(%)", fontsize=5.3, color="#a8360b", va="bottom")
hs = [mp.Patch(facecolor=TINT[i], edgecolor="#999999", label=l) for i, l in enumerate(["Clear", "Intermediate", "Dark"])] + \
     [mp.Patch(facecolor="white", edgecolor="#555555", hatch="////", label="Louvres deployed")]
fig.legend(handles=hs, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(rect=(0, 0.04, 1, 1))
save(fig, "Fig21_facade_state_distribution")

# ======================= Fig 22: heating, cooling, lighting and total energy =======================
fig, axs = plt.subplots(4, 3, figsize=(7.4, 7.6), sharex="col")
for j, case in enumerate(CASES):
    E = G0[case]["energy"]; xs = np.arange(len(DESIGNS)); c = CC[case]
    for i, (key, ylab) in enumerate([("heat_th", "Heating demand\n(kWh/m²a)"), ("cool_th", "Cooling demand\n(kWh/m²a)")]):
        ax = axs[i, j]; v = np.array([E[k][key] for k in DESIGNS])
        ax.bar(xs, v, color=c, alpha=0.85, width=0.7); ax.axhline(v[0], color="#444444", lw=0.6, ls="--")
        for xi, vi in zip(xs, v):
            d = 100 * (vi - v[0]) / v[0] if v[0] > 1e-6 else np.nan
            if xi > 0 and np.isfinite(d): ax.text(xi, vi, f"{d:+.0f}%", ha="center", va="bottom", fontsize=5.2)
        if j == 0: ax.set_ylabel(ylab)
    ax = axs[2, j]; v = np.array([E[k]["light_el"] for k in DESIGNS])
    ax.bar(xs, v, color=EU["light_el"][1], width=0.7, label="Scheduled (model basis)")
    dm = [(n, R5[case][f"{k}_dimming"]["lighting_kwh_m2_dimmed"]) for n, k in enumerate(DESIGNS) if f"{k}_dimming" in R5[case]]
    ax.scatter([n for n, _ in dm], [w for _, w in dm], marker="D", s=16, color="#191919", zorder=3, label="Daylight-linked dimming (sensitivity run)")
    if j == 0: ax.set_ylabel("Lighting electricity\n(kWh/m²a)")
    ax = axs[3, j]; bottom = np.zeros(len(DESIGNS))
    for key, (lab, col) in EU.items():
        v = np.array([E[k][key] for k in DESIGNS])
        if v.max() <= 1e-9: continue
        ax.bar(xs, v, bottom=bottom, color=col, width=0.7, edgecolor="white", linewidth=0.5, label=lab); bottom += v
    pv = np.array([E[k]["pv"] for k in DESIGNS])
    ax.bar(xs, -pv, color="#00b894", width=0.7, edgecolor="white", linewidth=0.5, label="PV generation (negative)")
    ax.scatter(xs, bottom - pv, marker="o", s=14, facecolor="white", edgecolor="#191919", zorder=3, label="Net (EUI − PV)")
    ax.axhline(0, color="#444444", lw=0.6)
    if j == 0: ax.set_ylabel("Electricity by end use\n(kWh/m²a)")
    ax.set_xticks(xs); ax.set_xticklabels([DS[k] for k in DESIGNS], rotation=90)
    axs[0, j].set_title(LAB[case])
for ax in axs.flat: ax.grid(axis="x", visible=False)
h1, l1 = axs[2, 0].get_legend_handles_labels(); h2, l2 = axs[3, 2].get_legend_handles_labels()
for n_, ax in enumerate(axs.flat): ax.text(-0.02, 1.02, f"({'abcdefghijkl'[n_]})", transform=ax.transAxes, fontsize=7, fontweight="bold", ha="right")
fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.045), fontsize=6.5)
fig.tight_layout(rect=(0, 0.035, 1, 1))
save(fig, "Fig22_energy_end_use")

# ======================= Fig 23: UDI, sDA and glare distributions =======================
RD = ["D0", "D0_ECL", "O1", "O2", "B4_a0", "B4_a0.05"]
fig = plt.figure(figsize=(7.4, 5.4)); gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1], hspace=0.55, wspace=0.3)
for j, case in enumerate(CASES):
    ax = fig.add_subplot(gs[0, j]); r = R7[case.lower()]; xs = np.arange(len(RD))
    fs = np.array([r[k]["UDI_fell_short"] for k in RD]); u = np.array([r[k]["UDI"] for k in RD]); ex = np.array([r[k]["UDI_exceeded"] for k in RD])
    ax.bar(xs, 100 * fs, color="#9e9e9e", width=0.72, edgecolor="white", label="UDI fell short (<100 lx)")
    ax.bar(xs, 100 * u, bottom=100 * fs, color=CC[case], alpha=0.85, width=0.72, edgecolor="white", label="UDI useful (100–2,000 lx)")
    ax.bar(xs, 100 * ex, bottom=100 * (fs + u), color="#f6d77a", width=0.72, edgecolor="white", hatch="....", label="UDI exceeded (>2,000 lx)")
    ax.plot(xs, [100 * r[k]["sDA"] for k in RD], "D-", color="#191919", ms=3.5, lw=0.8, label="sDA$_{300/50\\%}$")
    ax.plot(xs, [100 * r[k]["fglare"] for k in RD], "v:", color="#a8360b", ms=4, lw=0.8, label="Glare hours, DGPs > 0.40")
    ax.set_ylim(0, 104); ax.set_xticks(xs); ax.set_xticklabels([DS[k] for k in RD], rotation=90); ax.grid(axis="x", visible=False)
    ax.set_title(f"({'abc'[j]}) {LAB[case]}, Radiance", fontsize=8); ax.set_ylabel("Share (%)" if j == 0 else "")
    if j == 0: fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=6.3)
    ax = fig.add_subplot(gs[1, j]); z = np.load(f"results/g0_hourly_{case}.npz")

    data = []; labs = []
    for k in ("D0", "D0_ECL", "O2"):
        e = z[f"{k}__E"]; m = np.isfinite(e) & (e > 0) & (z[f"{k}__occh"] > 0)   # occupied hours with daylight
        data.append(np.log10(np.clip(e[m], 1, None))); labs.append(DS[k])
    vp = ax.violinplot(data, showmedians=True, showextrema=False, widths=0.8)
    for b_ in vp["bodies"]: b_.set_facecolor(CC[case]); b_.set_alpha(0.55); b_.set_edgecolor("#444444"); b_.set_linewidth(0.4)
    vp["cmedians"].set_color("#191919")
    for yv in (2, np.log10(2000)): ax.axhline(yv, color="#666666", lw=0.6, ls="--")
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(labs); ax.set_yticks([0, 1, 2, 3, 4]); ax.set_yticklabels(["1", "10", "100", "1,000", "10,000"])
    ax.set_ylabel("Hourly work-plane illuminance (lx)" if j == 0 else ""); ax.grid(axis="x", visible=False)
    ax.set_ylim(-0.1, 4.6); ax.set_title(f"({'def'[j]}) {LAB[case]}, hourly split-flux", fontsize=8)
save(fig, "Fig23_daylight_distributions")

# ======================= Fig S12: 3D building models, thermal zones, windows, sensor grids =======================
ZC = ["#cfe0f6", "#fde0cf", "#cdeee5", "#efe3c2", "#e3d7ef"]
fig = plt.figure(figsize=(7.6, 3.4))
for n, case in enumerate(CASES):
    g = G0[case]["geometry"]; d = g["designs"]["O2"]; H = g["H"]; ax = fig.add_subplot(1, 3, n + 1, projection="3d")
    keys = list(g["plan"])
    for f in range(g["floors"]):
        for ki, (k, p) in enumerate(g["plan"].items()):
            z0 = f * H; P = np.array(p)
            rf = any(f"F{f+1}_{k}" == q for q in g["radiance_zones"])
            ax.add_collection3d(Poly3DCollection([[(x, y, z0) for x, y in P]], facecolor=ZC[ki % len(ZC)], edgecolor="#555555", linewidth=0.5 if rf else 0.25, alpha=0.75 if rf else 0.25))
            if rf: ax.text(P[:, 0].mean(), P[:, 1].mean(), z0 + 0.15, k, fontsize=6, ha="center", color="#191919", zorder=10)
            for i in range(len(P)):
                a, b_ = P[i], P[(i + 1) % len(P)]
                ax.add_collection3d(Poly3DCollection([[(a[0], a[1], z0), (b_[0], b_[1], z0), (b_[0], b_[1], z0 + H), (a[0], a[1], z0 + H)]],
                                                     facecolor=ZC[ki % len(ZC)], edgecolor="#b0b0b0", linewidth=0.2, alpha=0.10))
    top = g["floors"] * H; Lx = max(max(q[0] for q in p) for p in g["plan"].values()); Ly = max(max(q[1] for q in p) for p in g["plan"].values())
    ax.add_collection3d(Poly3DCollection([[(0, 0, top), (Lx, 0, top), (Lx, Ly, top), (0, Ly, top)]], facecolor="#eeeeee", edgecolor="#9a9a9a", linewidth=0.3, alpha=0.25))
    # roof PV field (area share of the usable roof), drawn on the equator-facing half
    fpv = d["roof_pv_frac"]
    if fpv > 0:
        eqN = case == "Harare"; w = Lx * fpv ** 0.5; h = Ly * fpv ** 0.5; x0 = (Lx - w) / 2; y0 = Ly - h if eqN else 0
        ax.add_collection3d(Poly3DCollection([[(x0, y0, top + 0.05), (x0 + w, y0, top + 0.05), (x0 + w, y0 + h, top + 0.05), (x0, y0 + h, top + 0.05)]],
                                             facecolor="#1d3557", edgecolor="white", linewidth=0.3, alpha=0.9))
    for wd in d["windows"]:
        cx, cy, cz = wd["c"]; nx, ny = wd["n"]; ux, uy = -ny, nx; z0 = wd["z0"]; hw, hh = wd["w"] / 2, wd["h"] / 2
        q = [(cx - ux * hw, cy - uy * hw, z0 + cz - hh), (cx + ux * hw, cy + uy * hw, z0 + cz - hh), (cx + ux * hw, cy + uy * hw, z0 + cz + hh), (cx - ux * hw, cy - uy * hw, z0 + cz + hh)]
        ax.add_collection3d(Poly3DCollection([q], facecolor="#5aa0e6" if d["x"].get("ec") else "#a9cdf2", edgecolor="#1f5fae", linewidth=0.25, alpha=0.85))
    for zn, gr in d["grids"].items():
        P = np.array(gr["pts"]); ax.scatter(P[:, 0], P[:, 1], np.full(len(P), gr["z0"] + 0.8), s=0.6, c="#a8360b", depthshade=False)
        ex = gr["eye"]; ax.scatter([ex[0]], [ex[1]], [gr["z0"] + ex[2]], s=10, marker="^", c="#191919", depthshade=False)
    ax.set_box_aspect((Lx, Ly, max(top, 0.35 * Lx))); ax.set_xlim(0, Lx); ax.set_ylim(0, Ly); ax.set_zlim(0, max(top, 0.35 * Lx))
    ax.view_init(28, -58); ax.set_axis_off()
    st = "storey" if g["floors"] == 1 else "storeys"
    ax.set_title(f"({'abc'[n]}) {LAB[case]}\n{Lx:.1f} × {Ly:.1f} m, {g['floors']} {st} × {H:.2f} m\n{len(keys)} zones per storey; grids on storey {int(g['radiance_zones'][0][1])}", fontsize=7, y=0.98)
    ax.text2D(0.02, 0.06, f"plan north axis {g['north_axis']:.0f}°", transform=ax.transAxes, fontsize=6)
hs = [mp.Patch(facecolor="#5aa0e6", edgecolor="#1f5fae", label="EC glazing (O2)"), mp.Patch(facecolor="#1d3557", label="Roof PV (O2)"),
      plt.Line2D([], [], ls="", marker="o", ms=2, color="#a8360b", label="Radiance work-plane grid (0.8 m, 0.6 m pitch)"),
      plt.Line2D([], [], ls="", marker="^", ms=4, color="#191919", label="Vertical eye sensor (1.2 m)"),
      mp.Patch(facecolor=ZC[0], edgecolor="#9a9a9a", label="Thermal zones (5R1C nodes)")]
fig.legend(handles=hs, loc="lower center", ncol=3, frameon=False, fontsize=6.2, bbox_to_anchor=(0.5, 0.0))
fig.subplots_adjust(left=0, right=1, top=0.92, bottom=0.12, wspace=0.0)
save(fig, "FigS12_building_models_zones_sensors")

# ======================= Fig S13: technical cross-sections (schematic, model parameters) =======================
fig, axs = plt.subplots(1, 3, figsize=(7.4, 3.0), gridspec_kw=dict(width_ratios=[1.1, 1, 1.15]))
for ax in axs: ax.axis("off")
ax = axs[0]; ax.set_title("(a) Electrochromic glazing unit", fontsize=8)
for i, (lab, col) in enumerate(zip(["Clear", "Intermediate", "Dark"], TINT)):
    x0 = i * 1.5
    ax.add_patch(mp.Rectangle((x0, 0), 0.12, 3, facecolor="#cfe6f7", edgecolor="#444444", lw=0.5))
    ax.add_patch(mp.Rectangle((x0 + 0.12, 0), 0.05, 3, facecolor=col, edgecolor="#444444", lw=0.4))
    ax.add_patch(mp.Rectangle((x0 + 0.62, 0), 0.12, 3, facecolor="#cfe6f7", edgecolor="#444444", lw=0.5))
    ax.text(x0 + 0.40, 1.5, "cavity", ha="center", va="center", fontsize=5, color="#666666", rotation=90)
    ax.text(x0 + 0.37, 3.2, lab, ha="center", fontsize=6.5)
    ax.text(x0 + 0.37, -0.25, f"τ$_v$ {EC['vt'][i]:.2f}\ng {EC['shgc'][i]:.2f}", ha="center", va="top", fontsize=6)
ax.annotate("", xy=(-0.05, 2.3), xytext=(-0.6, 2.8), arrowprops=dict(arrowstyle="->", color="#f47230", lw=1))
ax.text(-0.75, 3.0, "outside", fontsize=6)
ax.text(1.85, -1.25, "Tint chosen hourly per façade from G$_f$ vs G$_1$, G$_2$\nand a DGPs ≤ 0.40 override when occupied", ha="center", va="top", fontsize=5.6)
ax.set_xlim(-0.8, 3.9); ax.set_ylim(-2.1, 3.6)
ax = axs[1]; ax.set_title("(b) External louvres and hood", fontsize=8)
ax.add_patch(mp.Rectangle((0, 0), 0.3, 3, facecolor="#d9d9d9", edgecolor="#444444", lw=0.5))
ax.add_patch(mp.Rectangle((0, 0.9), 0.3, 1.6, facecolor="#cfe6f7", edgecolor="#444444", lw=0.5))
ax.add_patch(mp.Rectangle((-1.0, 2.55), 1.0, 0.08, facecolor="#7f7f7f", edgecolor="#444444", lw=0.4))
ax.text(-0.5, 2.75, "hood, depth 0–1.2 m", ha="center", fontsize=5.6)
for j in range(12):
    zc = 0.95 + j * 0.13; ax.plot([-0.25, -0.15], [zc + 0.04, zc - 0.04], color="#444444", lw=1.0)
ax.text(-0.35, 1.6, "slats 80 mm,\n45°, pitch\n70 mm", ha="right", va="center", fontsize=5.6)
ax.text(0.45, 1.75, f"deployed:\nsolar gain × {LOUVRE_SF:.2f}\ndaylight × {LOUVRE_VF:.2f}", fontsize=5.8, va="center")
ax.text(0.45, 0.25, "deployed when G$_f$ > G$_2$\nor DGPs > 0.40 (occupied)", fontsize=5.6)
ax.text(-1.1, -0.35, "outside", fontsize=6); ax.text(0.45, -0.35, "inside", fontsize=6)
ax.set_xlim(-1.6, 2.1); ax.set_ylim(-2.1, 3.6)
ax = axs[2]; ax.set_title("(c) Roof PV and façade BIPV", fontsize=8)
import math as _m
t = 20.0; L = 1.3
for i in range(3):
    x0 = i * 1.05; ax.plot([x0, x0 + L * _m.cos(_m.radians(t))], [2.0, 2.0 + L * _m.sin(_m.radians(t))], color="#1d3557", lw=3, solid_capstyle="butt")
ax.plot([-0.2, 3.5], [2.0, 2.0], color="#444444", lw=1)
ax.text(1.6, 3.05, "roof: tilt 20° (Xi'an 17°), GCR 0.7 (Xi'an 0.8)", ha="center", fontsize=5.6)
ax.add_patch(mp.Rectangle((3.25, -1.2), 0.25, 3.2, facecolor="#d9d9d9", edgecolor="#444444", lw=0.5))
ax.add_patch(mp.Rectangle((3.5, -1.2), 0.12, 1.8, facecolor="#1d3557", edgecolor="#444444", lw=0.4))
ax.text(3.1, -0.3, "BIPV on the opaque\nequator-facing wall,\n0.15 kWp/m²", ha="right", va="center", fontsize=5.6)
ax.text(1.6, 1.2, "modules 0.21 kWp/m², PVWatts,\n−0.4 %/K, 0.7 %/a degradation,\nhourly netting with demand", ha="center", va="center", fontsize=5.6)
ax.set_xlim(-0.3, 3.9); ax.set_ylim(-2.1, 3.6)
fig.text(0.5, 0.0, "Schematics, not to scale. All values are model inputs (lcbf_mc.idf, lcbf_mc.lca, lcbf_mc.radiance); G$_1$ and G$_2$ are design variables.", ha="center", fontsize=6)
save(fig, "FigS13_facade_cross_sections")

# ======================= Fig S14: occupancy, lighting and equipment schedules =======================
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.4), sharey=True)
SC = {"occupancy": "#191919", "lighting": "#e8b923", "equipment": "#7f7f7f"}
for ax, case in zip(axs, CASES):
    s = G0[case]["sched"]; h = np.arange(25)
    for n, col in SC.items():
        for dt, ls in (("weekday", "-"), ("weekend", "--")):
            v = np.r_[s[n][dt], s[n][dt][-1]]
            ax.step(h, v, where="post", color=col, ls=ls, lw=1.1, label=f"{n.capitalize()}, {dt}")
    ax.set_xlim(0, 24); ax.set_xticks([0, 6, 12, 18, 24]); ax.set_xlabel("Hour of day"); ax.set_title(LAB[case])
    ax.text(0.02, 0.97, f"lighting {s['densities']['lights_w_m2']:.1f} W/m²\nequipment {s['densities']['equip_w_m2']:.1f} W/m²", transform=ax.transAxes, fontsize=5.8, va="top")
axs[0].set_ylabel("Fraction of design value (–)")
h_, l_ = axs[0].get_legend_handles_labels(); fig.legend(h_, l_, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.17), fontsize=6.3)
save(fig, "FigS14_operational_schedules")

# ======================= Fig S15: monthly climate heatmaps =======================
fig, axs = plt.subplots(2, 3, figsize=(7.4, 4.8), gridspec_kw=dict(height_ratios=[1.5, 1], wspace=0.42))
allT = np.array([G0[c]["climate"]["T_hourly_by_month_hour"] for c in CASES]); vmin, vmax = np.floor(allT.min()), np.ceil(allT.max())
allP = np.array([[G0[c]["climate"]["POA_kwh_m2"][f] for f in ("N", "E", "S", "W")] for c in CASES]); pmax = allP.max()
for j, case in enumerate(CASES):
    C = G0[case]["climate"]; T = np.array(C["T_hourly_by_month_hour"]).T
    ax = axs[0, j]; im = ax.imshow(T, origin="lower", aspect="auto", cmap=HOT, vmin=vmin, vmax=vmax, extent=(0.5, 12.5, -0.5, 23.5))
    ax.set_xticks(range(1, 13)); ax.set_xticklabels(MON); ax.set_yticks([0, 6, 12, 18, 23]); ax.grid(False)
    ax.set_title(f"{LAB[case]}\n{np.mean(C['T_mean']):.1f} °C; GHI {sum(C['GHI_kwh_m2']):,.0f} kWh/m²a" + (" *" if case == "Xian" else ""), fontsize=7.5)
    if j == 0: ax.set_ylabel("Hour of day")
    ax = axs[1, j]; Pm = np.array([C["POA_kwh_m2"][f] for f in ("N", "E", "S", "W")])
    im2 = ax.imshow(Pm, aspect="auto", cmap=SUN, vmin=0, vmax=pmax)
    az = C["facade_azimuth"]; ax.set_yticks(range(4)); ax.set_yticklabels([f"{f} {az[f]}°\n{Pm[a].sum():,.0f}" for a, f in enumerate(("N", "E", "S", "W"))], fontsize=6)
    ax.set_xticks(range(12)); ax.set_xticklabels(MON); ax.grid(False)
cb = fig.colorbar(im, ax=axs[0, :], shrink=0.9, pad=0.015); cb.set_label("Mean dry-bulb\ntemperature (°C)")
cb2 = fig.colorbar(im2, ax=axs[1, :], shrink=0.9, pad=0.015); cb2.set_label("Vertical façade\nirradiation (kWh/m²·month)")
fig.text(0.01, -0.03, "Row labels in the lower panels: façade, true azimuth and annual irradiation (kWh/m²a). * Xi'an façade irradiation computed from the file as supplied; hours that fail the QCRad DNI limits are shown in Fig. S20.", fontsize=6)
save(fig, "FigS15_monthly_climate_heatmaps")

# ======================= Figs S16-S18: 8,760-hour heatmaps =======================
for n, case in enumerate(CASES):
    z = np.load(f"results/g0_hourly_{case}.npz"); fac = str(z["fac"])
    panels = [("D0__G", f"(a) Irradiance on {fac} façade (W/m²)", SUN, None, None),
              ("D0_ECL__tint", f"(b) EC state, {fac} façade, D0+ECL", mcolors.ListedColormap(TINT), -0.5, 2.5),
              ("D0_ECL__louv", f"(c) Louvre state, {fac} façade, D0+ECL", mcolors.ListedColormap(["#f2f2f2", "#f47230"]), -0.5, 1.5),
              ("D0__Top", "(d) Free-running operative temperature, D0 (°C)", HOT, None, None),
              ("dTop", "(e) Operative temperature, D0+ECL − D0 (K)", DIV, None, None),
              ("D0_ECL__E", "(f) Work-plane illuminance, D0+ECL (lx, log)", SEQ, None, None)]
    fig, axs = plt.subplots(3, 2, figsize=(7.4, 6.4), sharex=True, sharey=True)
    for ax, (k, title, cmap, lo, hi) in zip(axs.flat, panels):
        if k == "dTop": v = z["D0_ECL__Top"] - z["D0__Top"]; m = np.nanpercentile(np.abs(v), 99.5); lo, hi = -m, m   # colour scale clipped at the 99.5th percentile
        elif k == "D0__Top": v = z[k]; lo, hi = np.nanpercentile(v, 0.5), np.nanpercentile(v, 99.5)
        elif k == "D0__G": v = z[k]; lo, hi = 0, min(np.nanmax(v), 1100.0)   # Xi'an: faulty DNI hours exceed this (Fig. S20)
        elif k.endswith("__E"): v = np.log10(np.clip(z[k], 1, None)); v = np.where(z[k] > 0, v, np.nan); lo, hi = 0, 4
        else: v = z[k].astype(float)
        if lo is None: lo, hi = np.nanmin(v), np.nanmax(v)
        im = ax.imshow(v.reshape(365, 24).T, origin="lower", aspect="auto", cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest", extent=(0.5, 365.5, -0.5, 23.5))
        ax.set_title(title, fontsize=7.5); ax.grid(False); ax.set_yticks([0, 6, 12, 18, 23])
        cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.05, extend="both" if "Top" in k else ("max" if (k == "D0__G" and np.nanmax(v) > 1100) else "neither"))
        if "tint" in k: cb.set_ticks([0, 1, 2]); cb.set_ticklabels(["clear", "int.", "dark"])
        if "louv" in k: cb.set_ticks([0, 1]); cb.set_ticklabels(["retracted", "deployed"])
        if k.endswith("__E"): cb.set_ticks([0, 1, 2, 3, 4]); cb.set_ticklabels(["1", "10", "100", "1k", "10k"])
    for ax in axs[-1]: ax.set_xlabel("Day of year")
    for ax in axs[:, 0]: ax.set_ylabel("Hour")
    fig.suptitle(f"{LAB[case]}: design-year weather, 5R1C model, hourly values (temperature scales clipped at the 0.5th/99.5th percentiles; irradiance at 1,100 W/m²)", fontsize=8.5)
    fig.tight_layout()
    save(fig, f"FigS{16 + n}_annual_heatmaps_{case}")

# ======================= Fig S19: joint energy-comfort-carbon uncertainty (Monte Carlo samples) =======================
fig, axs = plt.subplots(2, 3, figsize=(7.4, 4.8))
for j, case in enumerate(CASES):
    d = np.load(f"{OUT}/{case.lower()}/uncertainty_v3/mc_samples.npz", allow_pickle=True)
    for i, k in enumerate(("D0_ECL", "B1_best")):
        ax = axs[i, j]
        dB6 = d[f"{k}__B6"] - d["D0__B6"]; dW = d[f"{k}__WLC"] - d["D0__WLC"]
        ieq = (d[f"{k}__UDI"] >= 0.50) & (d[f"{k}__fglare"] <= np.maximum(0.05, d["D0__fglare"])) & (d[f"{k}__overheat_h"] <= d["D0__overheat_h"] + 1e-9)
        ax.scatter(dB6[ieq], dW[ieq], s=1.2, c=CC[case], alpha=0.5, rasterized=True, label="daylight, glare and overheating events met")
        ax.scatter(dB6[~ieq], dW[~ieq], s=1.2, c="#6b6b6b", alpha=0.35, rasterized=True, label="at least one indoor-environment event not met (drawn on top)")
        ax.axhline(0, color="#444444", lw=0.6); ax.axvline(0, color="#444444", lw=0.6)
        q = [((dB6 < 0) & (dW < 0)).mean(), ((dB6 >= 0) & (dW < 0)).mean(), ((dB6 < 0) & (dW >= 0)).mean(), ((dB6 >= 0) & (dW >= 0)).mean()]
        ax.text(0.02, 0.03, f"{100 * q[0]:.1f}%", transform=ax.transAxes, fontsize=6); ax.text(0.98, 0.03, f"{100 * q[1]:.1f}%", transform=ax.transAxes, fontsize=6, ha="right")
        ax.text(0.02, 0.97, f"{100 * q[2]:.1f}%", transform=ax.transAxes, fontsize=6, va="top"); ax.text(0.98, 0.97, f"{100 * q[3]:.1f}%", transform=ax.transAxes, fontsize=6, ha="right", va="top")
        allj = (dB6 < 0) & (dW < 0) & ieq
        ax.set_title(f"{LAB[case]}, {DS[k]}: all five events {100 * allj.mean():.1f}%\nindoor-environment events met {100 * ieq.mean():.1f}%", fontsize=7)
        ax.set_xlabel("ΔB6 vs D0 (kg CO$_2$e/m²)" if i == 1 else ""); ax.set_ylabel("ΔWLC vs D0 (kg CO$_2$e/m²)" if j == 0 else "")
        ax.ticklabel_format(style="plain")
h_, l_ = axs[0, 0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=2, frameon=False, markerscale=6, bbox_to_anchor=(0.5, -0.03), fontsize=6.5)
fig.tight_layout(rect=(0, 0.04, 1, 1))
save(fig, "FigS19_joint_uncertainty_scatter")

# ======================= Fig S20: Xi'an design-year DNI quality control and corrected-file sensitivity =======================
R8 = json.load(open("results/r8_xian_dni_qc.json")); qc = R8["qc"]
b_, _, _ = CS.setup("Xian"); cl_ = fast.Climate(b_, CS.EPW["Xian"]); cl2_ = fast.Climate(b_, qc["corrected_file"])
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.6))
ax = axs[0]; d_ = cl_.zen < 90; zz = np.linspace(0, 89.9, 300)
S0 = np.median(cl_.dni_extra)
pz = d_ & (cl_.dni > 0); ax.scatter(cl_.zen[pz], cl_.dni[pz], s=1, c="#9e9e9e", rasterized=True, label="file, hours with DNI > 0")
er = d_ & (cl_.dni > 0.95 * cl_.dni_extra * np.clip(np.cos(np.radians(cl_.zen)), 0, None) ** 0.2 + 15)
ax.scatter(cl_.zen[er], cl_.dni[er], s=2, c="#a8360b", rasterized=True, label=f"fails climatological limit ({er.sum()} h)")
ax.plot(zz, 0.95 * S0 * np.cos(np.radians(zz)) ** 0.2 + 15, color="#191919", lw=0.8, label="climatological limit, QCRad (D3 = 0.95)")
ax.axhline(S0, color="#191919", ls="--", lw=0.8, label="physically possible limit")
ax.set_yscale("log"); ax.set_xlabel("Solar zenith angle (°)"); ax.set_ylabel("DNI (W/m²)"); ax.legend(fontsize=5.3, loc="lower left", frameon=False)
ax.set_title("(a) Xi'an CSWD: DNI check", fontsize=8)
ax = axs[1]; fh = np.array(qc["failed_by_hour"]); ax.bar(range(24), fh, color="#a8360b"); ax.set_xlabel("Hour of day (local standard time, start of hour)"); ax.set_ylabel("Failed hours")
ax.set_title("(b) Failed hours by hour of day", fontsize=8); ax.set_xlim(-0.5, 23.5); ax.grid(axis="x", visible=False)
ax = axs[2]; F = qc["facade_irradiation"]; labs = {"0": "N", "90": "E", "180": "S", "270": "W"}; xs = np.arange(4)
o = [F[k]["original"] for k in labs]; c_ = [F[k]["corrected"] for k in labs]
ax.bar(xs - 0.18, o, 0.36, color="#9e9e9e", label="file as supplied"); ax.bar(xs + 0.18, c_, 0.36, color="#00b894", label="DNI-corrected (sensitivity)")
ax.set_xticks(xs); ax.set_xticklabels(labs.values()); ax.set_ylabel("Annual façade irradiation (kWh/m²a)"); ax.legend(fontsize=6, frameon=False)
ax.set_title("(c) Effect on façade irradiation", fontsize=8); ax.grid(axis="x", visible=False)
fig.tight_layout()
save(fig, "FigS20_xian_dni_quality_control")
