"""Recompute goodness-of-fit in stored calibration results with the Eq. (16) R² (no re-simulation; stored series reused)."""
import json, os, numpy as np, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lcbf_mc import stats, OUT
fn = os.path.join(OUT, "regensburg", "calibration", "calibration_results.json"); r = json.load(open(fn))
for h, sm in r["summary"].items():
    for k, v in sm["results"].items():
        v["gof_heat"] = stats.gof(v["heat"], v["meas_heat_equiv"]); v["gof_cool"] = stats.gof(v["cool"], v["meas_cool_equiv"])
        v["gof_total"] = stats.gof(np.r_[v["heat"], v["cool"]], np.r_[v["meas_heat_equiv"], v["meas_cool_equiv"]])
json.dump(r, open(fn, "w"), indent=1, default=float)
fn = os.path.join(OUT, "xian", "calibration", "calibration_results.json"); x = json.load(open(fn)); m = x["measured"]
for k, p in (("blind", 0), ("calibrated_all_months", 3), ("loo_cv", 0), ("trnsys_published", 0)):
    x[k]["gof"] = stats.gof(x[k]["sim"], m, p=p)
json.dump(x, open(fn, "w"), indent=1, default=float)
sel = r["summary"][r["selected_hypothesis"]]["results"]
for k in ("cal_2017", "cal_2018", "blind_2018"):
    print(k, {q: {s: round(sel[k][f"gof_{q}"][s], 3) for s in ("NMBE", "CVRMSE", "R2", "r2_corr")} for q in ("heat", "cool")})
for k in ("blind", "calibrated_all_months", "loo_cv", "trnsys_published"): print(k, {s: round(x[k]["gof"][s], 3) for s in ("NMBE", "CVRMSE", "R2", "r2_corr", "MAE", "RMSE")})
