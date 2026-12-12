import os as _os; LCBF_ROOT = _os.environ.get("LCBF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
"""Fig: empirical tests added in v4. (a) Regensburg split-sample in both directions, all structures (monthly CV(RMSE));
(b) Regensburg reading-date diagnostic; (c) PV full chain vs measured, NREL x-Si 6 (2012); (d) vertical facade array (2021-24)."""
import json, os, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = LCBF_ROOT + "/outputs"; F = os.path.join(O, "figures_v3")
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.5})
SIM, MEAS, HEAT, COOL = "#2a6fdb", "#3d3d3d", "#c8553d", "#2a6fdb"
R4 = json.load(open(os.path.join(O, "regensburg", "recal_v3", "recal_v4.json"))); PV = json.load(open(os.path.join(O, "pv_validation_v4", "pv_validation.json")))
fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.6))
a = ax[0, 0]; L = R4["loyo"]; ks = list(L); x = np.arange(len(ks)); w = 0.2
for j, (cal, val, q, c, h) in enumerate((("2017", "2018", "heat", HEAT, ""), ("2017", "2018", "cool", COOL, ""), ("2018", "2017", "heat", HEAT, "////"), ("2018", "2017", "cool", COOL, "////"))):
    v = [min(L[k][cal][val][q]["CVRMSE"], 200) for k in ks]
    a.bar(x + (j - 1.5) * w, v, w * 0.9, color=c if not h else "white", edgecolor=c, hatch=h, lw=0.8, label=f"{q}, cal. {cal} → val. {val}")
a.axhline(15, color="k", lw=0.8, ls="--"); a.text(6.6, 17, "ASHRAE G14 limit", ha="right", fontsize=6, va="bottom")
a.set_xticks(x); a.set_xticklabels([k.split("_")[0] for k in ks]); a.set_ylabel("Out-of-sample CV(RMSE) (%)"); a.set_ylim(0, 290); a.text(1, 205, "clipped at 200", ha="center", fontsize=6)
a.set_title("(a) Regensburg: split-sample in both directions", loc="left", fontsize=8); a.legend(fontsize=6, frameon=False, loc="upper left", ncol=2)
a = ax[0, 1]; S = R4["shift"]; K = [int(k) for k in S["2018"]]
for y, mk in (("2017", "o"), ("2018", "s")):
    a.plot(K, [S[y][str(k)]["heat"]["CVRMSE"] for k in K], color=HEAT, marker=mk, ms=4, lw=1.2, label=f"heating {y}")
    a.plot(K, [S[y][str(k)]["cool"]["CVRMSE"] for k in K], color=COOL, marker=mk, ms=4, lw=1.2, ls=":", label=f"cooling {y}")
a.axhline(15, color="k", lw=0.8, ls="--"); a.set_xlabel("Max. shift of each reading (days)"); a.set_ylabel("CV(RMSE), best reading dates (%)")
a.set_title("(b) Regensburg: meter reading-date test", loc="left", fontsize=8); a.legend(fontsize=6, frameon=False)
a = ax[1, 0]; m = pd.read_csv(os.path.join(O, "pv_validation_v4", "system50_monthly.csv"), index_col=0); x = m.index.values
a.bar(x - 0.2, m.meas, 0.38, color=MEAS, label="measured AC"); a.bar(x + 0.2, m.sim, 0.38, color=SIM, label="LCBF chain (POWER weather)")
g = PV["system50"]["A4_ac_monthly_common_hours"]; a.set_xticks(x); a.set_xlabel("Month (2012)"); a.set_ylabel("AC energy (kWh)")
a.set_title(f"(c) Tilted PV, Golden: NMBE {g['NMBE']:.1f}%, CV {g['CVRMSE']:.1f}%".replace("-", "−"), loc="left", fontsize=8); a.legend(fontsize=6, frameon=False)
a = ax[1, 1]; m = pd.read_csv(os.path.join(O, "pv_validation_v4", "system11227_monthly_extended.csv"), index_col=0, parse_dates=True).asfreq("MS")
a.plot(m.index, m.meas, color=MEAS, marker="o", ms=3, lw=1.2, label="measured AC"); a.plot(m.index, m.sim, color=SIM, marker="s", ms=3, lw=1.2, label="LCBF chain")
g = json.load(open(os.path.join(O, "pv_validation_v4", "pv_uncertainty_v5.json")))["monthly"]; a.set_ylabel("AC energy (kWh/month)")
a.set_title(f"(d) Vertical façade PV, Palmer: NMBE {g['NMBE']:.1f}%, CV {g['CVRMSE']:.1f}%".replace("-", "−"), loc="left", fontsize=8); a.legend(fontsize=6, frameon=False)
import matplotlib.dates as mdates; a.xaxis.set_major_formatter(mdates.DateFormatter("%Y")); a.xaxis.set_major_locator(mdates.YearLocator()); fig.tight_layout()
for e in ("png", "pdf"): fig.savefig(os.path.join(F, f"fig_validation_empirical_v4.{e}"), dpi=600 if e == "png" else None)
