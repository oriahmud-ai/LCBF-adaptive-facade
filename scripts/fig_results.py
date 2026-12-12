import os as _os; LCBF_ROOT = _os.environ.get("LCBF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
"""Pareto fronts, benchmark/tolerance, reliability, sensitivity and cross-case figures (Regensburg + Xi'an from this study;
Harare values are the published ones and are only shown in the consolidated table)."""
import json, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = LCBF_ROOT + "/outputs"; F = f"{O}/figures"; plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5})
CASES = [("Regensburg", "regensburg", "#2e6da4"), ("Xi'an", "xian", "#c0392b")]
J = lambda c, p: json.load(open(f"{O}/{c}/{p}"))
def save(fig, n): fig.tight_layout(rect=[0, 0.04, 1, 1]); fig.savefig(f"{F}/{n}.png", dpi=300); fig.savefig(f"{F}/{n}.pdf"); plt.close(fig)

# 1 Pareto fronts (physics-re-simulated front, WLC vs LCC, colour = UDI)
fig, axs = plt.subplots(1, 2, figsize=(7.48, 3.0))
for ax, (lab, c, col) in zip(axs, CASES):
    m = J(c, "optimisation/moo_results.json"); fr = pd.DataFrame(m["O1"]["front"])
    sc = ax.scatter(fr.WLC, fr.LCC, c=fr.UDI, s=10, cmap="viridis", edgecolor=np.where(fr.feasible, "none", "r"))
    for k, mk in (("D0", "s"), ("O1", "*"), ("O2", "D")):
        r = m[k]["r"]; ax.scatter(r["WLC"], r["LCC"], marker=mk, s=60 if k == "O1" else 35, facecolor="none" if k != "O1" else "k", edgecolor="k", zorder=5)
        ax.annotate(k, (r["WLC"], r["LCC"]), xytext=(4, 4), textcoords="offset points", fontsize=7)
    ax.set_xlabel("whole-life carbon (kg CO₂e/m², 60 a)"); ax.set_ylabel("life-cycle cost (per m², NPV)")
    ax.set_title(f"{lab}: {m['O1']['n_front']} designs, {m['O1']['n_feasible']} feasible after re-simulation", fontsize=7.5)
    plt.colorbar(sc, ax=ax, label="UDI (-)")
fig.text(0.5, 0.005, "Four-objective front (WLC, LCC, UDI, overheating) re-simulated with full physics; red outline = infeasible after re-simulation. "
         "D0 as built; O1 TOPSIS selection; O2 TOPSIS selection from the separate front with EC glazing and louvres required.", ha="center", fontsize=5.8, wrap=True)
fig.subplots_adjust(bottom=0.2)
save(fig, "fig_pareto_fronts")

# 2 algorithm benchmark B1 and tolerance study B4ec
fig, axs = plt.subplots(2, 2, figsize=(7.48, 4.8))
for j, (lab, c, col) in enumerate(CASES):
    b1 = J(c, "optimisation/b1_results.json"); algs = list(b1["runs"])
    cm = J(c, "optimisation/b1_constraint_margins.json")
    nf = {a: sum(1 for r in cm["runs"] if r["alg"] == a and max(r["g_glare"], r["g_overheat"], r["g_LCC"]) <= 0) for a in algs}
    ax = axs[0, j]; ax.boxplot([[q["WLC"] for q in b1["runs"][a]] for a in algs], tick_labels=[f"{a}\n{nf[a]}/10" for a in algs], widths=0.5)
    ax.set_ylabel("physics WLC (kg CO₂e/m²)"); ax.set_title(f"{lab}: B1 best design, 10 seeds × 10⁴ evals\nKruskal–Wallis p = {b1['kruskal_p']:.2g}; feasible after re-simulation below names", fontsize=6.8)
    b4 = J(c, "optimisation/b4_results_ec.json"); al = np.array([float(a) for a in b4["alphas"]]) * 100
    ax = axs[1, j]
    for o, ls in (("physics", "-"), ("surrogate", "--")):
        dL = [np.mean([(r[o][str(a)]["L1"] / r[o]["0"]["L1"] - 1) * 100 for r in b4["runs"] if str(a) in r[o]]) for a in b4["alphas"]]
        dW = [np.mean([(r[o][str(a)]["WLC"] / r[o]["0"]["WLC"] - 1) * 100 for r in b4["runs"] if str(a) in r[o]]) for a in b4["alphas"]]
        ax.plot(al, dL, ls, marker="o", ms=3, color=col, label=f"ΔL1 ({o}-order selection)")
        ax.plot(al, dW, ls, marker="s", ms=3, color="grey", label=f"ΔWLC ({o}-order selection)")
    ax.axhline(0, color="k", lw=0.4); ax.set_xlabel("tolerance α (%)"); ax.set_ylabel("change vs α = 0 (%)")
    ax.set_title(f"{lab}: B4, EC glazing and louvres required (Eq. 14), mean of 10 seeds", fontsize=6.8); ax.legend(fontsize=5.5, frameon=False)
save(fig, "fig_benchmark_tolerance")

# 3 reliability sweep
fig, axs = plt.subplots(1, 2, figsize=(7.48, 2.8))
for ax, (lab, c, col) in zip(axs, CASES):
    p = f"{O}/{c}/post/reliability_sweep.csv"
    if not os.path.exists(p): continue
    d = pd.read_csv(p)
    for mu, ls in ((0.9, ":"), (1.0, "-"), (1.1, "--")):
        s = d[d.mu_theta == mu]
        ax.plot(s.V_w, s.beta_pf, ls, color="grey", label=f"partial-factor section, μθ={mu}")
        ax.plot(s.V_w, s.beta_rel, ls, color=col, marker="o", ms=3, label=f"reliability-designed, μθ={mu}")
    ax.axhline(3.8, color="k", lw=0.6); ax.text(0.40, 3.72, "β_t = 3.8 (EN 1990 RC2)", fontsize=6, ha="right", va="top")
    ax.set_xlabel("wind-load coefficient of variation V_w"); ax.set_ylabel("reliability index β"); ax.set_title(f"{lab} façade post", fontsize=7.5)
axs[0].legend(fontsize=5.2, frameon=False, ncol=1, loc="lower left")
save(fig, "fig_reliability")

# 4 sensitivity
fig, axs = plt.subplots(1, 2, figsize=(7.48, 2.8))
for ax, (lab, c, col) in zip(axs, CASES):
    p = f"{O}/{c}/post/sensitivity.json"
    if not os.path.exists(p): continue
    s = json.load(open(p)); n = s["sobol"]["names"]; y = np.arange(len(n))
    o = np.argsort(s["sobol"]["ST"])
    ax.barh(y - 0.2, np.array(s["sobol"]["ST"])[o], 0.4, xerr=np.array(s["sobol"]["ST_conf"])[o], color=col, label="Sobol S_T (surrogate)")
    mu = np.array(s["morris"]["mu_star"]); ax.barh(y + 0.2, (mu / mu.max() * max(s["sobol"]["ST"]))[o], 0.4, color="grey", label="Morris μ* (physics, scaled)")
    ax.set_yticks(y); ax.set_yticklabels(np.array(n)[o]); ax.set_xlabel("index (WLC)"); ax.set_title(lab, fontsize=7.5)
axs[0].legend(fontsize=6, frameon=False, loc="lower right")
save(fig, "fig_sensitivity")

# 5 cross-case energy and carbon (D0 vs O1), Harare from published Table 11 where available is added in the table only
rows = []
for lab, c, col in CASES:
    m = J(c, "optimisation/moo_results.json")
    for k in ("D0", "O1"):
        r = m[k]["r"]; rows.append(dict(case=lab, design=k, heat=r["heat_kwh_m2"], cool=r["cool_kwh_m2"], pv=r["pv_kwh_m2"], eui=r["eui_kwh_m2"],
                                         upfront=r["upfront"], B4=r["B4"], B6=r["B6"], C=r["C"], WLC=r["WLC"]))
d = pd.DataFrame(rows)
fig, axs = plt.subplots(1, 2, figsize=(7.48, 2.9))
x = np.arange(len(d)); lbl = [f"{a}\n{b}" for a, b in zip(d.case, d.design)]
ax = axs[0]; ax.bar(x - 0.27, d.heat, 0.27, label="heating demand", color="#c0392b"); ax.bar(x, d.cool, 0.27, label="cooling demand", color="#2e6da4")
ax.bar(x + 0.27, d.pv, 0.27, label="PV generation", color="#f1c40f"); ax.set_xticks(x); ax.set_xticklabels(lbl); ax.set_ylabel("kWh/m²·a"); ax.legend(fontsize=6, frameon=False)
ax.set_ylim(0, max(d.heat.max(), d.pv.max()) * 1.45); ax.legend(fontsize=6, frameon=False, loc="upper left", ncol=3)
for i, e in enumerate(d.eui): ax.text(i, max(d.heat.max(), d.pv.max()) * 1.12, f"site elec.\nEUI {e:.0f}", ha="center", fontsize=5.8)
ax.set_title("Thermal demand (zone loads) and PV generation", fontsize=7)
ax = axs[1]; bot = np.zeros(len(d))
for k, colr, nm in (("upfront", "#7f8c8d", "A1–A5 upfront (interventions)"), ("B4", "#95a5a6", "B4 replacement"), ("B6", "#e67e22", "B6 operational (net)"), ("C", "#bdc3c7", "C end of life")):
    ax.bar(x, d[k], bottom=bot, color=colr, label=nm); bot += d[k].values
ax.scatter(x, d.WLC, marker="_", s=200, color="k", label="WLC", zorder=5)
ax.set_xticks(x); ax.set_xticklabels(lbl); ax.set_ylabel("kg CO₂e/m² (60 a)"); ax.legend(fontsize=6, frameon=False, loc="upper left")
ax.set_ylim(0, d.WLC.max() * 1.35); ax.set_title("Whole-life carbon, moderate grid scenario (retrofit scope)", fontsize=7)
for i, w in enumerate(d.WLC): ax.text(i, w * 1.02, f"{w:.0f}", ha="center", fontsize=6)
save(fig, "fig_cross_case_energy_carbon"); d.to_csv(f"{O}/figures/cross_case_energy_carbon.csv", index=False)
print("figures done")
