import os as _os; LCBF_ROOT = _os.environ.get("LCBF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
"""Fig: measured vs modelled daily vertical irradiation on four façade planes (Burgos 2014-2017).
Top row: daily scatter, transposition driven by measured horizontal G and D (Hay-Davies). Bottom: monthly totals,
measured vs the design chain (NASA POWER + Hay-Davies). Data: outputs/facade_irradiance_v7/facade_irradiance_daily_v7.csv"""
import os, json, numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OD = LCBF_ROOT + "/outputs/facade_irradiance_v7"; FD = LCBF_ROOT + "/outputs/figures_v3"
d = pd.read_csv(os.path.join(OD, "facade_irradiance_daily_v7.csv"), index_col=0, parse_dates=True); R = json.load(open(os.path.join(OD, "facade_irradiance_v7.json")))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(2, 4, figsize=(7.2, 3.6))
for k, (pl, nm) in enumerate((("SOUTH", "South"), ("EAST", "East"), ("WEST", "West"), ("NORTH", "North"))):
    m = d[f"{pl}_meas"] / 1000; s = d[f"{pl}_B_haydavies"] / 1000; a = ax[0, k]
    a.scatter(m, s, s=2, lw=0, alpha=0.35, color="#2a6f97"); lim = max(m.max(), s.max()) * 1.05; a.plot([0, lim], [0, lim], color="#555", lw=0.6)
    a.set_xlim(0, lim); a.set_ylim(0, lim); a.set_aspect("equal"); a.set_title(nm, fontsize=7, loc="left", fontweight="bold")
    g = R["B_measuredGD_transposition"][pl]["haydavies"]["daily"]; a.text(0.04, 0.96, f"NMBE {g['NMBE']:+.1f}%\nCV(RMSE) {g['CVRMSE']:.0f}%", transform=a.transAxes, va="top", fontsize=6)
    a.set_xlabel("measured (kWh/m² day)", fontsize=6)
    if k == 0: a.set_ylabel("model, measured G and D\n(kWh/m² day)", fontsize=6)
    x_, y_ = d[f"{pl}_A_power_haydavies"], d[f"{pl}_meas"]; ok = x_.notna() & y_.notna(); n = y_[ok].resample("MS").count(); keep = n[n >= 1].index
    mm = y_[ok].resample("MS").sum().loc[keep] / 1000; ma = x_[ok].resample("MS").sum().loc[keep] / 1000; b = ax[1, k]
    b.plot(mm.index, mm.values, "o-", ms=1.8, color="#222", lw=0.8, label="measured"); b.plot(ma.index, ma.values, "o-", ms=1.8, color="#d95f02", lw=0.8, label="design chain (POWER)")
    g = R["A_power_haydavies"][pl]["monthly"]; b.text(0.04, 0.96, f"NMBE {g['NMBE']:+.1f}%, CV {g['CVRMSE']:.0f}%", transform=b.transAxes, va="top", fontsize=6)
    b.tick_params(axis="x", labelsize=5, rotation=45); b.set_ylim(bottom=0)
    if k == 0: b.set_ylabel("monthly (kWh/m²)", fontsize=6)
ax[1, 0].legend(fontsize=5.5, frameon=False, loc="lower left")
fig.tight_layout()
for e in ("png", "pdf"): fig.savefig(os.path.join(FD, f"fig_facade_irradiance_v7.{e}"), dpi=400)
