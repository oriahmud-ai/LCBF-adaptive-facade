import os as _os; LCBF_ROOT = _os.environ.get("LCBF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
"""Fig. 3 (v3): measured versus simulated monthly energy.
(a) Regensburg 2018 validation: measured heating/cooling and predictions of S0, S5, S6 (calibrated on 2017 only), with
    the 95 % prediction interval of the Bayesian calibration under S5
(b) Regensburg measured monthly heating vs HDD15 and cooling vs CDH18 (2017, 2018), degree-day fit, flagged months |z|>2
(c) Xi'an 2022 measured electricity and leave-one-month-out predictions (original and bias-corrected weather) with 95 % PI
Output: outputs/figures_v3/fig_validation_v3.{png,pdf}"""
import os, json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = LCBF_ROOT + "/outputs"; FD = os.path.join(OUT, "figures_v3"); os.makedirs(FD, exist_ok=True)
plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
R = json.load(open(os.path.join(OUT, "regensburg", "recal_v3", "recal_results.json")))
D = json.load(open(os.path.join(OUT, "regensburg", "recal_v3", "diagnostics.json")))
Xf = os.path.join(OUT, "xian", "recal_v3", "recal_results.json"); X = json.load(open(Xf)) if os.path.exists(Xf) else None
mo = np.arange(1, 13); ML = list("JFMAMJJASOND")
fig = plt.figure(figsize=(7.48, 2.45)); gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.35], wspace=0.42)
cols = {"S0_H2_allyear": ("#8c8c8c", "S0"), "S5_changeover_partcool_cop": ("#1f77b4", "S5 (2017 fit)"), "S6_H1_changeover_partcool": ("#d62728", "S6 thermal")}
for j, q in enumerate(("heat", "cool")):
    ax = fig.add_subplot(gs[0, j]); m = np.array(R["measured"]["2018"][q]) / 1000
    b = R.get("bayes", {}).get("S5_changeover_partcool_cop")
    if b:
        sl = slice(0, 12) if q == "heat" else slice(12, 24); lo = np.array(b["pred"]["2018"]["lo"][sl]) / 1000; hi = np.array(b["pred"]["2018"]["hi"][sl]) / 1000
        ax.fill_between(mo, np.clip(lo, 0, None), hi, color="#1f77b4", alpha=0.15, lw=0, label="S5 95% PI")
    for k, (c, lab) in cols.items(): ax.plot(mo, np.array(R["structures"][k]["pred_2018"][q]) / 1000, color=c, lw=1.2, marker=".", ms=3, label=lab)
    ax.plot(mo, m, "k", lw=0, marker="o", ms=4, mfc="white", label="measured 2018")
    ax.set_xticks(mo); ax.set_xticklabels(ML, fontsize=6); ax.set_ylabel(f"{'Heating' if q == 'heat' else 'Cooling'} (MWh/mo)")
    ax.set_title(f"({'a' if q == 'heat' else 'b'}) Regensburg {'heating' if q == 'heat' else 'cooling'}", loc="left", fontsize=7.5)
    if j == 0: hA, lA = ax.get_legend_handles_labels()
ax = fig.add_subplot(gs[0, 2]); T = D["monthly_table"]
for y, mk in ((2017, "o"), (2018, "s")):
    t = [r for r in T if r["year"] == y]; ax.scatter([r["HDD15"] for r in t], [r["heat"] / 1000 for r in t], marker=mk, s=10, facecolor="white", edgecolor="#1f77b4", label=str(y))
hx = np.linspace(0, max(r["HDD15"] for r in T), 50); hr = D["heat_regression"]; ax.plot(hx, (hr["intercept"] + hr["slope"] * hx) / 1000, color="#1f77b4", lw=0.8)
for f in hr["flagged"]:
    r = [r for r in T if r["year"] == f["year"] and r["month"] == f["month"]][0]
    ax.annotate(f"{ML[f['month'] - 1]} {str(f['year'])[2:]}", (r["HDD15"], r["heat"] / 1000), fontsize=5.5, color="#d62728", xytext=(2, 2), textcoords="offset points")
ax.set_xlabel("HDD, base 15 °C (K·d)"); ax.set_xlim(right=ax.get_xlim()[1] * 1.12); ax.set_ylabel("Measured heating (MWh/mo)")
ax.set_title(f"(c) HDD fit, R² = {hr['R2']:.2f}", loc="left", fontsize=7.5); ax.legend(fontsize=6, frameon=False, handletextpad=0.2, loc="upper left")
ax = fig.add_subplot(gs[0, 3])
if X:
    meas = np.array(X["measured"]) / 1000; ax.plot(mo, meas, "ko", mfc="white", ms=4, lw=0, label="measured")
    sty = {"W0_C0": ("#8c8c8c", "orig. weather, fixed COP"), "W1_C0": ("#2ca02c", "corr. weather, fixed COP"), "W1_C1": ("#9467bd", "corr. weather, T-dep. COP"), "W0_C1": ("#ff7f0e", "orig. weather, T-dep. COP")}
    for k, v in X["variants"].items():
        c, lab = sty.get(k, ("k", k)); g = v["lomo"]
        ax.plot(mo, np.array(v["lomo_pred"]) / 1000, color=c, marker=".", lw=1.1, label=f"{lab}, CV {g['CVRMSE']:.1f}%", ms=3)
    ax.set_xticks(mo); ax.set_xticklabels(ML, fontsize=6); ax.set_ylabel("Electricity (MWh/mo)"); ax.set_ylim(top=ax.get_ylim()[1] * 1.45); ax.legend(fontsize=5.4, frameon=False, ncol=1, loc="upper center", handlelength=1.2, labelspacing=0.2)
ax.set_title("(d) Xi'an 2022, leave-one-month-out", loc="left", fontsize=7.5)
fig.legend(hA, lA, loc="lower center", ncol=5, frameon=False, fontsize=6.5, bbox_to_anchor=(0.36, -0.13))
for e in ("png", "pdf"): fig.savefig(os.path.join(FD, f"fig_validation_v3.{e}"), dpi=600 if e == "png" else None, bbox_inches="tight")
print("ok")
