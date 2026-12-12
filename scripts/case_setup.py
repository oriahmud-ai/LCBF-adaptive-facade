"""Case definitions with the calibrated parameters frozen from the (Bayesian) calibration step.
Design-stage evaluations use typical-year weather (TMYx / CSWD); historical years are used for calibration,
validation and the weather-variability analysis.
VERSION 2 (gap-resolution round): posterior medians of calib_bayes.py; Harare added (no measured data -> no calibration)."""
import os, json, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from lcbf_mc import model as M, OUT, DATA

EPW = {
    "Regensburg": os.path.join(DATA, "raw/regensburg/tmyx/DEU_BY_Regensburg-Oberhub.107760_TMYx.2011-2025.epw"),
    "Xian": os.path.join(DATA, "raw/xian/CHN_SN_Xian.570360_CSWD.epw"),
    "Harare": os.path.join(DATA, "raw/harare/ZWE_HA_Harare.Intl.AP.677750_TMYx.2011-2025.epw"),
}

REG_STRUCT = "S5_changeover_partcool_cop"   # v3: best 2017 structure of the split-sample recalibration (recal_regensburg_v3.py)


def posterior(case):
    if case == "Regensburg":   # v3: posterior medians of the five physical parameters under structure S5
        fn = os.path.join(OUT, "regensburg", "recal_v3", "recal_results.json")
        if os.path.exists(fn):
            pm = json.load(open(fn)).get("bayes", {}).get(REG_STRUCT, {}).get("posterior_median")
            if pm: return {k: {"q50": v} for k, v in pm.items()}
    fn = os.path.join(OUT, case.lower(), "calibration", "bayes_results.json")
    return json.load(open(fn))["posterior"] if os.path.exists(fn) else None

def xian_nonhvac(b, epw, base_w_m2, dhw_l_m2d):
    from lcbf_mc.weather import read_epw
    _, w, _ = read_epw(epw)
    A = b["gfa_published"]
    tmon = w.groupby(w.month).tdb.mean().values; tm = tmon.mean(); t_cold = tm + 0.5 * (np.roll(tmon, 1) - tm)
    dT = 45.0 - t_cold
    mon = w.month.values[:8760]
    dhw_day = dhw_l_m2d * A * 4.186 * dT / 3600.0 / 0.9          # kWh per day by month
    return base_w_m2 * A / 1000.0 + dhw_day[mon - 1] / 24.0          # kWh per hour

def setup(case, theta=None):
    """theta: optional dict of calibration parameters (posterior draw) overriding the posterior median."""
    epw = EPW[case]
    if case == "Regensburg":
        b = M.regensburg(); post = posterior(case)
        cal = {k: post[k]["q50"] for k in ("gain_mult", "vent_ach", "hr_eff", "setback", "dT_cool")} if post else {}
        if theta: cal.update({k: theta[k] for k in cal if k in theta})
    elif case == "Xian":
        b = M.xian(); post = posterior(case)
        th = {k: post[k]["q50"] for k in ("equip_w_m2", "inf_ach", "cop_heat", "cop_cool", "base_w_m2", "dhw_l_per_m2_day")} if post else None
        if theta and th: th.update({k: theta[k] for k in th if k in theta})
        if th:
            cal = dict(equip_mult=th["equip_w_m2"] / b["equip_w_m2"], inf_mult=th["inf_ach"] / b["infiltration_ach"],
                       cop_heat=th["cop_heat"], cop_cool=th["cop_cool"])
            b["nonhvac_kwh_h"] = xian_nonhvac(b, epw, th["base_w_m2"], th["dhw_l_per_m2_day"])
            b["calib_theta"] = th
        else:
            cal = {}
    else:
        b = M.harare(); cal = {}
        b["scope"] = "whole"
    b["calib"] = cal
    gk = os.path.join(OUT, case.lower(), "radiance", "glare_calibration.json")
    if os.path.exists(gk):   # glare term of the controller recalibrated to annual Radiance eye illuminance (calib_glare.py)
        b["glare_k"] = json.load(open(gk))["k_match"]
    return b, epw, cal
