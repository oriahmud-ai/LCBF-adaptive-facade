import os as _os; LCBF_ROOT = _os.environ.get("LCBF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
"""Measured vs simulated monthly energy: Regensburg (2017 calibration, 2018 unseen year) and Xi'an (2022 utility data).
Measured values are plotted as published; Regensburg measured electricity is converted to delivered heat/cold with the
published COPs (2.8/3.6) under hypothesis H2 - this conversion is labelled 'measured-equivalent'."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = LCBF_ROOT + "/outputs"; plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5})
r = json.load(open(f"{O}/regensburg/calibration/calibration_results.json")); R = r["summary"][r["selected_hypothesis"]]["results"]
x = json.load(open(f"{O}/xian/calibration/calibration_results.json"))
m = np.arange(1, 13); mn = list("JFMAMJJASOND")
fig, axs = plt.subplots(2, 3, figsize=(7.48, 4.4), dpi=300)
for j, yr in enumerate(("2017", "2018")):
    for i, (q, lab) in enumerate((("heat", "heating"), ("cool", "cooling"))):
        ax = axs[i, j]; c = R[f"cal_{yr}"]; bl = R[f"blind_{yr}"]
        ax.bar(m, np.array(c[f"meas_{q}_equiv"]) / 1000, color="#cfcfcf", label="measured-equivalent")
        ax.plot(m, np.array(bl[q]) / 1000, "s--", ms=3, color="#999", lw=0.8, label="blind")
        ax.plot(m, np.array(c[q]) / 1000, "o-", ms=3, color="#c0392b" if q == "heat" else "#2e6da4", label="calibrated")
        g = c[f"gof_{q}"]
        ax.set_title(f"Regensburg {lab} {yr}{' (unseen)' if yr=='2018' else ' (fitted)'}", fontsize=7.5)
        ax.text(0.02, 0.97, f"NMBE {g['NMBE']:+.1f}%\nCV(RMSE) {g['CVRMSE']:.1f}%\nR² {g['R2']:.2f}", transform=ax.transAxes, va="top", fontsize=6.5)
        ax.set_xticks(m); ax.set_xticklabels(mn); ax.set_ylabel("MWh/month")
ax = axs[0, 2]; K = 1/1000; ax.bar(m, np.array(x["measured"])*K, color="#cfcfcf", label="measured 2022")
ax.plot(m, np.array(x["blind"]["sim"])*K, "s--", ms=3, color="#999", lw=0.8, label="blind")
ax.plot(m, np.array(x["calibrated_all_months"]["sim"])*K, "o-", ms=3, color="#7d3c98", label="calibrated")
ax.plot(m, np.array(x["loo_cv"]["sim"])*K, "^:", ms=3, color="#27ae60", label="leave-one-month-out")
ax.plot(m, np.array(x["trnsys_published"]["sim"])*K, "x", ms=4, color="k", label="TRNSYS (published)")
g = x["calibrated_all_months"]["gof"]; gl = x["loo_cv"]["gof"]
ax.text(0.02, 0.97, f"calibrated: NMBE {g['NMBE']:+.1f}%, CV {g['CVRMSE']:.1f}%\nLOO: NMBE {gl['NMBE']:+.1f}%, CV {gl['CVRMSE']:.1f}%", transform=ax.transAxes, va="top", fontsize=6)
ax.set_title("Xi'an electricity (CSWD typical year)", fontsize=7.5); ax.set_xticks(m); ax.set_xticklabels(mn); ax.set_ylabel("MWh/month")
# scatter (all cases, calibrated, normalised)
ax = axs[1, 2]
for yr, mk in (("2017", "o"), ("2018", "^")):
    c = R[f"cal_{yr}"]
    for q, col in (("heat", "#c0392b"), ("cool", "#2e6da4")):
        ax.scatter(np.array(c[f"meas_{q}_equiv"]) / 1000, np.array(c[q]) / 1000, s=8, marker=mk, color=col, alpha=0.8, label=f"Rgb {q} {yr}")
ax.scatter(np.array(x["measured"]) / 1000, np.array(x["calibrated_all_months"]["sim"]) / 1000, s=8, marker="s", color="#7d3c98", label="Xi'an elec.")
lim = ax.get_xlim()[1]; ax.plot([0, lim], [0, lim], "k-", lw=0.5); ax.plot([0, lim], [0, 1.15 * lim], "k:", lw=0.5); ax.plot([0, lim], [0, 0.85 * lim], "k:", lw=0.5)
ax.set_xlabel("measured (MWh/month)"); ax.set_ylabel("simulated (MWh/month)"); ax.set_title("All cases, calibrated (±15 %)", fontsize=7.5); ax.legend(fontsize=5, frameon=False, loc="upper left")
for a in list(axs[:, :2].ravel()) + [axs[0, 2]]: a.set_ylim(0, a.get_ylim()[1] * 1.4)
h1, l1 = axs[0, 0].get_legend_handles_labels(); h2, l2 = axs[0, 2].get_legend_handles_labels()
fig.legend(h1 + h2[1:], l1 + l2[1:], loc="lower center", ncol=6, fontsize=6.5, frameon=False)
fig.tight_layout(rect=[0, 0.05, 1, 1]); fig.savefig(f"{O}/figures/fig_measured_vs_simulated.png"); fig.savefig(f"{O}/figures/fig_measured_vs_simulated.pdf"); print("ok")
