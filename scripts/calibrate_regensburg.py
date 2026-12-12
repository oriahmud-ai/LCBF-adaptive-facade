"""Regensburg: blind prediction with published inputs, split-sample calibration (2017) and validation (2018)
against the measured monthly heating/cooling energy (Singh 2020, 10.17632/x6xwvb2r9r.1)."""
import sys, os, json, numpy as np, pandas as pd, multiprocessing as mp
sys.path.insert(0, os.path.dirname(__file__))
from lcbf_mc import model, idf, eplus, stats, OUT, DATA
from scipy.stats import qmc

OD = os.path.join(OUT, "regensburg", "calibration"); os.makedirs(OD, exist_ok=True)
MEAS = pd.DataFrame({
    "heat_2017": [5423,5728,4453,2751,1142,0,0,0,1623,4226,6361,4722],
    "cool_2017": [0,0,0,0,0,2441,800,2405,0,0,0,0],
    "heat_2018": [6167,6519,3963,228,0,0,0,0,0,5793,4283,9222],
    "cool_2018": [0,0,0,0,358.9925501,4629.641197,1577.197671,2731.113898,390.8951377,0,0,0]}, index=range(1,13))
PAR = [("gain_mult", 0.3, 1.2), ("vent_ach", 0.0, 3.0), ("hr_eff", 0.0, 0.8), ("setback", 12.0, 20.0), ("dT_cool", 0.0, 3.0)]
# Two hypotheses for the metered quantity (gap register: not verified): H1 thermal energy; H2 heat-pump/chiller electricity (COP 2.8 / 3.6, published model inputs)
HYP = {"H1_thermal": (1.0, 1.0), "H2_electric": (2.8, 3.6)}

def sim(args):
    tag, calib, year = args
    b = model.regensburg(); x = model.as_drawn(b)
    epw = os.path.join(DATA, "derived", "weather", f"DEU_Regensburg_DWD_{year}.epw")
    d = os.path.join("/tmp/cal", f"{tag}_{year}")
    p, _ = idf.write_idf(b, x, epw, d, calib=calib, extra_outputs=False)
    eplus.run(p, epw, d)
    h = eplus.hourly(d, "Zone Ideal Loads Supply Air Total Heating Energy").sum(axis=1).groupby(level=0).sum() / 3.6e6
    c = eplus.hourly(d, "Zone Ideal Loads Supply Air Total Cooling Energy").sum(axis=1).groupby(level=0).sum() / 3.6e6
    return tag, year, calib, h.values.tolist(), c.values.tolist()

def score(h, c, year, hyp="H1_thermal"):
    kh, kc = HYP[hyp]
    gh = stats.gof(np.asarray(h), MEAS[f"heat_{year}"].values * kh)["CVRMSE"]
    gc = stats.gof(np.asarray(c), MEAS[f"cool_{year}"].values * kc)["CVRMSE"]
    return 0.5 * (gh + gc)

if __name__ == "__main__":
    from scipy.optimize import minimize
    names = [p[0] for p in PAR]; lo = np.array([p[1] for p in PAR]); hi = np.array([p[2] for p in PAR])
    X = qmc.LatinHypercube(d=len(PAR), seed=1).random(100)
    jobs = [("blind", dict(), y) for y in (2017, 2018)] + [(f"lhs{i:03d}", dict(zip(names, lo + u * (hi - lo))), 2017) for i, u in enumerate(X)]
    with mp.Pool(4) as pool:
        res = pool.map(sim, jobs)
    runs = [dict(tag=t, year=y, params=c, heat=h, cool=cc) for t, y, c, h, cc in res]
    summary = {}
    for hyp in HYP:
        lhs = [r for r in runs if r["tag"].startswith("lhs")]
        best = min(lhs, key=lambda r: score(r["heat"], r["cool"], 2017, hyp))
        cache = {}
        def f(u):
            u = np.clip(u, 0, 1); key = tuple(np.round(u, 4))
            if key in cache: return cache[key]
            c = dict(zip(names, lo + u * (hi - lo)))
            t, y, c, h, cc = sim((f"nm_{hyp}_{len(cache):03d}", c, 2017))
            runs.append(dict(tag=t, year=y, params=c, heat=h, cool=cc))
            v = score(h, cc, 2017, hyp); cache[key] = v; return v
        u0 = (np.array([best["params"][n] for n in names]) - lo) / (hi - lo)
        r = minimize(f, u0, method="Nelder-Mead", options=dict(maxfev=35, xatol=0.02, fatol=0.5))
        cal = dict(zip(names, lo + np.clip(r.x, 0, 1) * (hi - lo)))
        val = [sim((f"cal_{hyp}", cal, y)) for y in (2017, 2018)]
        out = {}
        blind = [(r_["tag"], r_["year"], r_["params"], r_["heat"], r_["cool"]) for r_ in runs if r_["tag"] == "blind"]
        kh, kc = HYP[hyp]
        for t, y, c, h, cc in val + blind:
            m_h, m_c = MEAS[f"heat_{y}"].values * kh, MEAS[f"cool_{y}"].values * kc
            out[f"{t.split('_')[0]}_{y}"] = dict(params=c, heat=h, cool=cc, meas_heat_equiv=m_h.tolist(), meas_cool_equiv=m_c.tolist(),
                gof_heat=stats.gof(h, m_h), gof_cool=stats.gof(cc, m_c), gof_total=stats.gof(np.r_[h, cc], np.r_[m_h, m_c]))
            runs.append(dict(tag=t, year=y, params=c, heat=h, cool=cc))
        summary[hyp] = dict(calibrated=cal, objective_2017=float(r.fun), results=out)
        for k, v in out.items():
            print(hyp, k, "heat", {a: round(b_, 1) for a, b_ in v["gof_heat"].items() if a in ("NMBE", "CVRMSE", "R2")},
                  "cool", {a: round(b_, 1) for a, b_ in v["gof_cool"].items() if a in ("NMBE", "CVRMSE", "R2")}, round(sum(v["heat"])), round(sum(v["meas_heat_equiv"])), round(sum(v["cool"])), round(sum(v["meas_cool_equiv"])))
        print(hyp, "calibrated", {k: round(v, 3) for k, v in cal.items()})
    json.dump(dict(parameters=PAR, hypotheses=HYP, n_eplus_runs=len(runs), summary=summary), open(os.path.join(OD, "calibration_results.json"), "w"), indent=1, default=float)
    json.dump(runs, open(os.path.join(OD, "calibration_runs.json"), "w"), default=float)
