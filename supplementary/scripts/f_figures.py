"""Figures 13-20 and S9-S11 of the revised manuscript, drawn only from the result files of R1-R6 (results/*.json, *.npz)
and the archived repository outputs. Each figure is written as PNG (600 dpi), PDF and SVG (editable vector)."""
from common import *
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.colors as mcolors
from mpl_toolkits.mplot3d import Axes3D  # noqa
import pandas as pd
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.edgecolor": "#666666", "savefig.bbox": "tight"})
CC = {"Harare": "#257de0", "Regensburg": "#f47230", "Xian": "#00b894"}
LAB = {"Harare": "Harare", "Regensburg": "Regensburg", "Xian": "Xi'an"}
DL = {"D0": "D0 as built", "D0_ECL": "D0 + EC + louvres", "O1": "O1", "O2": "O2 (EC + louvres)", "B1_best": "B1 best", "B4_a0": "B4 (α = 0)", "B4_a0.05": "B4 (α = 5%)"}
DIV = mcolors.LinearSegmentedColormap.from_list("div", ["#f47230", "#f2f2f2", "#257de0"])
SEQ = mcolors.LinearSegmentedColormap.from_list("seq", ["#eef4fc", "#257de0", "#0b3a73"])
R1 = json.load(open("results/r1_breakeven.json")); R2 = json.load(open("results/r2_interactions.json")); R3 = json.load(open("results/r3_comfort_constrained.json"))
R4 = json.load(open("results/r4_joint_probability.json")); R5 = json.load(open("results/r5_climate_mechanisms.json")); R5H = json.load(open("results/r5_climate_mechanisms_hist.json"))
def save(fig, name):
    for ext in ("png", "pdf", "svg"): fig.savefig(f"figures/{name}.{ext}", dpi=600 if ext == "png" else None)
    plt.close(fig); print("saved", name)

# ---------- Fig 13: interaction matrices
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9))
for ax, case in zip(axs, CASES):
    r = R2[case]; R = np.array(r["spearman"], float); labs = [l for _, l in r["indicators"]]
    short = ["Heat", "Cool", "EUI", "PV", "Emb.", "B6", "WLC", "UDI", "Glare", "Overh.", "L1"]
    im = ax.imshow(np.ma.masked_invalid(R), cmap=DIV, vmin=-1, vmax=1)
    ax.set_xticks(range(len(short))); ax.set_xticklabels(short, rotation=90); ax.set_yticks(range(len(short))); ax.set_yticklabels(short if case == "Harare" else [])
    ax.grid(False); ax.set_title(LAB[case])
    for i in range(len(short)):
        for j in range(len(short)):
            if i < j and np.isfinite(R[i, j]) and abs(R[i, j]) >= 0.5: ax.text(j, i, f"{R[i, j]:.1f}".replace("0.", "."), ha="center", va="center", fontsize=5, color="#191919")
cb = fig.colorbar(im, ax=axs, shrink=0.8, pad=0.02); cb.set_label("Oriented Spearman ρ\n(+ complementary, − competing)")
save(fig, "Fig13_interaction_matrices")

# ---------- Fig 14: Sobol total and interaction indices
inds = [("heat_kwh_m2", "Heating load"), ("cool_kwh_m2", "Cooling load"), ("eui_kwh_m2", "EUI"), ("EMB", "Embodied"), ("B6", "B6"), ("WLC", "WLC"), ("UDI", "UDI"), ("fglare", "Glare"), ("overheat_h", "Overheating"), ("L1", "Actuator L1")]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[11, 9, 13]))
for ax, case in zip(axs, CASES):
    s = R2[case]["sobol"]; names = R2[case]["names"]
    M_ = np.array([[s[k]["ST"][n] if k in s else np.nan for n in names] for k, _ in inds]); I_ = np.array([[s[k]["ST"][n] - s[k]["S1"][n] if k in s else np.nan for n in names] for k, _ in inds])
    im = ax.imshow(np.clip(M_, 0, 1), cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(M_.shape[0]):
        for j in range(M_.shape[1]):
            if I_[i, j] >= 0.10: ax.text(j, i, "•", ha="center", va="center", color="#f47230", fontsize=9)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90); ax.set_yticks(range(len(inds))); ax.set_yticklabels([l for _, l in inds] if case == "Harare" else [])
    ax.grid(False); ax.set_title(LAB[case])
cb = fig.colorbar(im, ax=axs, shrink=0.8, pad=0.02); cb.set_label("Total Sobol index S$_T$")
fig.text(0.01, -0.13, "• interaction share S$_T$ − S$_1$ ≥ 0.10. Indices from gradient-boosted surrogates of the 1,200 physics designs (5-fold CV R² 0.82–0.999).", fontsize=6.5)
save(fig, "Fig14_sobol_interactions")

# ---------- Fig 15: 3D Pareto surfaces EUI-WLC-UDI
fig = plt.figure(figsize=(7.4, 2.9))
for k, case in enumerate(CASES):
    ax = fig.add_subplot(1, 3, k + 1, projection="3d"); p = R3[case]["pareto4"]
    F = np.array(p["feasible_points"]); P = np.array(p["points"])
    ax.scatter(F[:, 0], F[:, 1], F[:, 2], s=2, c="#bdbdbd", alpha=0.5, depthshade=False, label="feasible designs")
    sc = ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=6, c=P[:, 3], cmap=SEQ, depthshade=False, label="non-dominated (4 objectives)")
    ax.set_xlabel("EUI (kWh/m²a)", labelpad=-2); ax.set_ylabel("WLC (kg/m²)", labelpad=-1); ax.set_zlabel("UDI (–)", labelpad=0); ax.zaxis.set_rotate_label(False)
    ax.tick_params(pad=-2, labelsize=6); ax.set_title(LAB[case]); ax.view_init(22, -55)
    cb = fig.colorbar(sc, ax=ax, shrink=0.5, pad=0.16, orientation="horizontal", location="bottom"); cb.set_label("H$_{oh}$ (h)", fontsize=6); cb.ax.tick_params(labelsize=5)
fig.text(0.5, 0.005, "WLC in kg CO$_2$e/m² (60 a). Coloured: non-dominated designs (four objectives) by overheating hours H$_{oh}$; grey: other feasible designs", ha="center", fontsize=6)
fig.subplots_adjust(left=0.02, right=0.97, wspace=0.28, bottom=0.12)
save(fig, "Fig15_pareto3d_energy_comfort_carbon")

# ---------- Fig 16: 3D comfort-constrained carbon surface + 2D price curves
d_all = {}
fig = plt.figure(figsize=(7.2, 3.0))
ax3 = fig.add_subplot(1, 2, 1, projection="3d")
case = "Regensburg"
d = pd.concat([pd.read_csv(f"{OUT}/{case.lower()}/optimisation_v3/dataset_1200.csv"), pd.read_csv(f"{OUT}/{case.lower()}/optimisation_v3/dataset_boundary.csv")], ignore_index=True)
r0 = final_designs(case)["D0"]["r"]; base = (d.fglare <= max(0.05, r0["fglare"])) & (d.overheat_h <= r0["overheat_h"]) & (d.LCC <= 1.3 * r0["LCC"]); w0 = d.loc[base, "WLC"].min()
U = np.round(np.arange(0.70, 0.851, 0.01), 3); Hf = np.round(np.arange(0.40, 1.001, 0.05), 3); Z = np.full((len(Hf), len(U)), np.nan)
for i, h in enumerate(Hf):
    for j, u in enumerate(U):
        m = base & (d.UDI >= u) & (d.overheat_h <= h * r0["overheat_h"])
        if m.any(): Z[i, j] = 100 * (d.loc[m, "WLC"].min() / w0 - 1)
UU, HH = np.meshgrid(U, Hf)
ax3.plot_surface(UU, HH, np.ma.masked_invalid(Z), cmap=SEQ, edgecolor="#666666", linewidth=0.2, alpha=0.9)
ax3.set_xlabel("min UDI", labelpad=-2); ax3.set_ylabel("H$_{oh}$ / H$_{oh,0}$", labelpad=-2); ax3.set_zlabel("ΔWLC$_{min}$ (%)", labelpad=-3); ax3.tick_params(pad=-2, labelsize=6)
ax3.set_title("(a) Regensburg: min. WLC increase\nunder joint UDI and overheating limits", fontsize=7.5); ax3.view_init(25, -130)
ax = fig.add_subplot(1, 2, 2)
for case in CASES:
    sw = R3[case]["sweeps"]["overheat_frac_of_D0"]; b0 = R3[case]["base"]["WLC"]
    xs = [float(k) for k, v in sw.items() if v]; ys = [100 * (v["WLC"] / b0 - 1) for k, v in sw.items() if v]
    ax.plot(xs, ys, "-o", color=CC[case], ms=3, lw=1.5, label=LAB[case])
    ax.annotate(LAB[case], (xs[-1], ys[-1]), xytext=(3, 0), textcoords="offset points", fontsize=6.5, color="#191919")
ax.invert_xaxis(); ax.set_xlabel("Overheating limit H$_{oh}$ / H$_{oh,0}$ (stricter →)"); ax.set_ylabel("Increase of minimum WLC (%)")
ax.set_title("(b) Price of thermal comfort\n(1,500 full-physics designs per building)", fontsize=7.5); ax.legend(frameon=False)
save(fig, "Fig16_comfort_constrained_carbon")

# ---------- Fig 17: 3D break-even response surface and decision map
fig = plt.figure(figsize=(7.2, 3.0))
ax3 = fig.add_subplot(1, 2, 1, projection="3d")
N = R1["_normalised_glazing"]; cemb = np.mean([N[c]["emb_per_m2_glazing_60a"] for c in CASES])
ef0 = np.linspace(0.05, 0.9, 35); dl = np.linspace(0, 1, 35); E0, D_ = np.meshgrid(ef0, dl)
y = 2027 + np.arange(60); w = np.clip((y - 2027) / (2050 - 2027), 0, 1); sumf = (1 - np.outer(D_.ravel(), w)).sum(1).reshape(D_.shape)
Emin = cemb / (E0 * sumf)
ax3.plot_surface(E0, D_, np.clip(Emin, 0, 300), cmap=SEQ, edgecolor="none", alpha=0.95)
ax3.set_xlabel("EF$_0$ (kg CO₂e/kWh)", labelpad=-2); ax3.set_ylabel("Decarbonisation by 2050 (–)", labelpad=-2); ax3.set_zlabel("E$_{min}$ (kWh/m²$_{gl}$a)", labelpad=-3)
ax3.tick_params(pad=-2, labelsize=6); ax3.set_zlim(0, 300); ax3.view_init(25, 45)
ax3.set_title(f"(a) Break-even saving, EC + louvre package\n({cemb:.0f} kg CO₂e per m² glazing over 60 a)", fontsize=7.5)
ax = fig.add_subplot(1, 2, 2)
for dd, ls in ((0.0, "-"), (0.6, "--"), (0.95, ":")):
    s = (1 - dd * w).sum(); ax.plot(ef0, cemb / (ef0 * s), ls, color="#666666", lw=1, label=f"break-even, δ = {dd:g}")
for case in CASES:
    W = R1[case]["designs"]; A = N[case]["floor_area"]; Ag = N[case]["glazing_area"]
    for k, mk in (("D0_ECL", "o"),):
        sv = W[k]["mean_annual_saving_kWh_m2"] * A / Ag
        ax.scatter(N[case]["ef0"], sv, marker=mk, s=22, color=CC[case], edgecolor="white", linewidth=0.6, zorder=3)
ax.set_yscale("symlog", linthresh=10); ax.set_xlabel("Grid emission factor EF$_0$ (kg CO₂e/kWh)"); ax.set_ylabel("Net electricity saving (kWh per m² glazing per year)")
from matplotlib.lines import Line2D
h = [Line2D([], [], color="#666666", ls=ls, label=l) for ls, l in (("-", "static grid"), ("--", "δ = 0.6 by 2050"), (":", "δ = 0.95 by 2050"))]
h += [Line2D([], [], marker="o", color="w", markerfacecolor=CC[c], ms=5, label=LAB[c]) for c in CASES]
ax.legend(handles=h, frameon=False, fontsize=6, ncol=1, loc="upper left", bbox_to_anchor=(1.0, 1.0)); ax.set_ylim(-30, 1000)
for case in CASES:
    sv = R1[case]["designs"]["D0_ECL"]["mean_annual_saving_kWh_m2"] * N[case]["floor_area"] / N[case]["glazing_area"]
    ax.annotate(f"{sv:+.1f}", (N[case]["ef0"], sv), xytext=(5, -2), textcoords="offset points", fontsize=6)
ax.set_title("(b) D0 + EC + louvres: measured against the break-even lines", fontsize=7.5)
save(fig, "Fig17_breakeven_surface")

# ---------- Fig 18: carbon payback curves
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=False)
for ax, case in zip(axs, CASES):
    for k, col in (("D0_ECL", "#ec4647"), ("O2", "#6a4ce2"), ("B1_best", "#257de0")):
        for s, ls in (("static", "-"), ("moderate", "--"), ("deep", ":")):
            c = np.array(R1[case]["designs"][k][s]["curve"]); ax.plot(np.arange(1, 61), c, ls, color=col, lw=1.2, label=f"{DL[k]}, {s}" if case == "Harare" else None)
    ax.axhline(0, color="#191919", lw=0.6); ax.set_title(LAB[case]); ax.set_xlabel("Year of operation")
axs[0].set_ylabel("Cumulative ΔC$_{WLC}$ vs D0 (kg CO₂e/m²)")
fig.legend(loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.2), fontsize=6)
save(fig, "Fig18_carbon_payback_curves")

# ---------- Fig 19: nine building-climate combinations (design-year weather) + Fig S11 (historical years)
def swap_fig(R, name, wlab):
    """All nine cells use the uncorrected 5R1C chain (the EnergyPlus-trained GP correction has no weather input and is outside
    its training domain in every swapped cell, see r5 gp_domain); GP-corrected own-climate values are given in brackets."""
    P = [("D0", "eui_kwh_m2", "abs", "(a) D0: delivered EUI (kWh/m²a)"),
         ("D0", "UDI", "abs", "(b) D0: UDI (–)"),
         ("D0", "overheat_h", "abs", "(c) D0: occupied h > adaptive limit"),
         ("D0_ECL", "eui_kwh_m2", "dif", "(d) EC + louvres: ΔEUI (kWh/m²a)"),
         ("D0_ECL", "UDI", "dif", "(e) EC + louvres: ΔUDI (–)"),
         ("D0_ECL", "overheat_h", "dif", "(f) EC + louvres: Δ overheating h"),
         ("B1_best", "pv_kwh_m2", "abs", "(g) B1 best: PV generation (kWh/m²a)"),
         ("D0_ECL", "WLC", "pct", "(h) EC + louvres: ΔWLC vs D0 (%)"),
         ("B1_best", "WLC", "pct", "(i) B1 best: ΔWLC vs D0 (%)")]
    fig, axs = plt.subplots(3, 3, figsize=(7.2, 7.0)); axs = axs.ravel()
    for n, (ax, (k, q, mode, tt)) in enumerate(zip(axs, P)):
        S = lambda g, wc, kk: R["swap"][f"{g}|{wc}"][kk]["nogp"]
        if mode == "abs":
            Z = np.array([[S(g, wc, k)[q] for wc in CASES] for g in CASES]); im = ax.imshow(Z, cmap=SEQ); fmt = "{:.2f}" if q == "UDI" else "{:.0f}"
        else:
            if mode == "dif": Z = np.array([[S(g, wc, k)[q] - S(g, wc, "D0")[q] for wc in CASES] for g in CASES]); fmt = "{:+.3f}" if q == "UDI" else "{:+.0f}" if q == "overheat_h" else "{:+.1f}"
            else: Z = np.array([[100 * (S(g, wc, k)[q] / S(g, wc, "D0")[q] - 1) for wc in CASES] for g in CASES]); fmt = "{:+.1f}"
            sgn = -1 if q == "UDI" else 1          # orange = worse, blue = better
            v = np.abs(Z).max() or 1; im = ax.imshow(sgn * Z, cmap=DIV.reversed(), vmin=-v, vmax=v)
        lo, hi = im.get_clim()
        for i in range(3):
            for j in range(3):
                dark = mode == "abs" and (Z[i, j] - lo) / max(hi - lo, 1e-9) > 0.6
                t = fmt.format(Z[i, j])
                if mode == "pct" and i == j:
                    gp = 100 * (R["swap"][f"{CASES[i]}|{CASES[j]}"][k]["WLC"] / R["swap"][f"{CASES[i]}|{CASES[j]}"]["D0"]["WLC"] - 1); t += f"\n({gp:+.1f})"
                ax.text(j, i, t, ha="center", va="center", fontsize=6.5, color="white" if dark else "#191919", fontweight="bold" if i == j else "normal")
        ax.set_xticks(range(3)); ax.set_xticklabels([LAB[c] for c in CASES] if n >= 6 else [], fontsize=6.5); ax.set_yticks(range(3))
        ax.set_yticklabels([LAB[c] for c in CASES] if n % 3 == 0 else [], fontsize=6.5)
        ax.grid(False); ax.set_title(tt, fontsize=7)
        if n >= 6: ax.set_xlabel(f"Weather ({wlab})", fontsize=6.5)
        if n % 3 == 0: ax.set_ylabel("Building", fontsize=7)
    cl = R["climate"]; txt = "   ".join(f"{LAB[c]}: HDD18 {cl[c]['HDD18']:.0f}, CDD18 {cl[c]['CDD18']:.0f}, GHI {cl[c]['GHI_kWh_m2']:.0f} kWh/m²a" for c in CASES)
    fig.text(0.5, 0.015, "Reduced-order (5R1C) chain in all cells; bold diagonal = own climate, bracketed = GP-corrected own-climate value.\n"
             "Diverging cells: blue = improvement, orange = deterioration.  " + txt, fontsize=5.8, ha="center")
    fig.subplots_adjust(hspace=0.3, wspace=0.12, bottom=0.1)
    save(fig, name)
swap_fig(R5, "Fig19_climate_swap_map", "design year: TMYx / CSWD")
swap_fig(R5H, "FigS11_climate_swap_historical", "historical year")

# ---------- Fig 20 (S9): annual occupied operative temperature heatmaps
fig, axs = plt.subplots(3, 2, figsize=(7.2, 6.2), sharex=True, gridspec_kw=dict(hspace=0.5))
for i, case in enumerate(CASES):
    z = np.load(f"results/r5_temperature_{case}.npz")
    for j, k in enumerate(("D0", "B1_best")):
        t = z[f"{k}__top"].astype(float); occ = z[f"{k}__occ"].astype(bool); lim = z[f"{k}__lim"].astype(float)
        T = np.where(occ, t, np.nan).reshape(365, 24).T
        im = axs[i, j].imshow(T, aspect="auto", cmap="RdYlBu_r", vmin=10, vmax=36, origin="lower")
        ex = ((t > lim) & occ).reshape(365, 24).T
        axs[i, j].contour(ex.astype(float), levels=[0.5], colors="#191919", linewidths=0.3)
        axs[i, j].set_title(f"{LAB[case]}, {DL[k]}\n{int(((t > lim) & occ).sum())} occupied h above adaptive limit", fontsize=7); axs[i, j].grid(False)
        axs[i, j].set_yticks([0, 6, 12, 18, 23])
    axs[i, 0].set_ylabel("Hour")
axs[2, 0].set_xlabel("Day of year"); axs[2, 1].set_xlabel("Day of year")
cb = fig.colorbar(im, ax=axs, shrink=0.6, pad=0.02); cb.set_label("Free-running operative temperature, perimeter zones (°C)")
save(fig, "FigS9_operative_temperature_heatmaps")

# ---------- Fig 21: joint probabilities
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
ev = [("E", "ΔE < 0"), ("C", "ΔWLC < 0"), ("D", "UDI ≥ 0.5"), ("G", "glare"), ("O", "overheating")]
for ax, case in zip(axs, CASES):
    ks = [k for k in ("D0_ECL", "O1", "O2", "B1_best", "B4_a0.05") if k in R4[case]]
    x = np.arange(len(ks)); wdt = 0.12
    cols = ["#257de0", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
    for q, ((e, l), col) in enumerate(zip(ev, cols)):
        ax.bar(x + (q - 3) * wdt, [R4[case][k]["marginals"][e] for k in ks], wdt, color=col, label=l if case == "Harare" else None)
    ax.bar(x + 2 * wdt + 0.04, [R4[case][k]["P_joint"] for k in ks], wdt * 1.4, color="#191919", label="P$_{joint}$" if case == "Harare" else None)
    ax.scatter(x + 2 * wdt + 0.04, [R4[case][k]["product_of_marginals"] for k in ks], marker="_", s=60, color="#ec4647", zorder=4, label="product of marginals" if case == "Harare" else None)
    ax.set_xticks(x); ax.set_xticklabels([{"D0_ECL": "D0+ECL", "O1": "O1", "O2": "O2", "B1_best": "B1", "B4_a0.05": "B4"}[k] for k in ks], fontsize=7); ax.set_title(LAB[case]); ax.set_ylim(0, 1.05)
axs[0].set_ylabel("Probability (10,000 joint samples)")
fig.legend(loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.12), fontsize=6.5)
save(fig, "Fig20_joint_probability")

# ---------- Fig S10: baseline vs optimised comparison (archived typical-year records)
ind = [("heat_kwh_m2", "Heating load"), ("cool_kwh_m2", "Cooling load"), ("eui_kwh_m2", "Delivered EUI"), ("pv_kwh_m2", "PV generation"), ("UDI", "UDI"), ("fglare", "Glare share"), ("overheat_h", "Overheating h"), ("EMB", "Embodied"), ("B6", "Operational B6"), ("WLC_whole", "WLC (whole bldg)")]
fig, axs = plt.subplots(3, 1, figsize=(7.2, 6.0), sharex=True)
for ax, case in zip(axs, CASES):
    fd = final_designs(case); ks = ["D0", "D0_ECL", "O1", "O2", "B1_best"]; cols = ["#666666", "#ec4647", "#00b894", "#6a4ce2", "#257de0"]
    for q, (k, col) in enumerate(zip(ks, cols)):
        r = dict(fd[k]["r"]); r["EMB"] = r["upfront"] + r["B4"] + r["C"]; r0 = dict(fd["D0"]["r"]); r0["EMB"] = 0
        vals = []
        for key, _ in ind:
            den = max(abs(fd[kk]["r"].get(key, 0) if key != "EMB" else fd[kk]["r"]["upfront"] + fd[kk]["r"]["B4"] + fd[kk]["r"]["C"]) for kk in ks)
            vals.append(r[key] / den if den > 0 else 0)
        ax.bar(np.arange(len(ind)) + (q - 2) * 0.16, vals, 0.15, color=col, label=DL[k])
    ax.set_title(LAB[case], fontsize=8); ax.set_ylabel("Normalised to max of\nthe five designs")
axs[0].legend(ncol=5, frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, 1.35))
axs[2].set_xticks(np.arange(len(ind))); axs[2].set_xticklabels([l for _, l in ind], rotation=30, ha="right")
save(fig, "FigS10_baseline_vs_optimised")
