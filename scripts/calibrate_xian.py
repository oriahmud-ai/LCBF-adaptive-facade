"""Xi'an: blind prediction with workbook base inputs and leave-one-month-out calibration against the 2022
monthly utility electricity reported by Cao, Chen & Yang (2026). Weather: CSWD typical year (not 2022)."""
import sys, os, json, itertools, numpy as np, pandas as pd, multiprocessing as mp
sys.path.insert(0, os.path.dirname(__file__))
from lcbf_mc import model, idf, eplus, stats, OUT, DATA
OD = os.path.join(OUT, "xian", "calibration"); os.makedirs(OD, exist_ok=True)
EPW = os.path.join(DATA, "raw", "xian", "CHN_SN_Xian.570360_CSWD.epw")
MEAS = np.array([26255,21605,15493,11592,10721,17223,26793,26389,17106,11106,14942,19275], float)
TRNSYS = np.array([25244,20926,15208,11784,10845,16647,25495,25374,16705,11346,14742,18592], float)
EQ = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]; INF = [0.6, 0.8, 1.0, 1.2, 1.6]

def sim(args):
    em, im = args
    b = model.xian(); x = model.as_drawn(b); sc = model.xian_schedules(idf.epw_start_day(EPW))
    d = f"/tmp/calx/e{em}_i{im}"
    p, _ = idf.write_idf(b, x, EPW, d, sched=sc, calib=dict(gain_mult=1.0, equip_mult=em, inf_mult=im), extra_outputs=False)
    # equipment multiplier applied through the gains (lights unchanged)
    if not os.path.exists(os.path.join(d, "eplusout.sql")) or "Completed Successfully" not in open(os.path.join(d, "eplusout.err")).read():
        eplus.run(p, EPW, d)
    h = eplus.hourly(d, "Zone Ideal Loads Supply Air Total Heating Energy").sum(axis=1).groupby(level=0).sum().values / 3.6e6
    c = eplus.hourly(d, "Zone Ideal Loads Supply Air Total Cooling Energy").sum(axis=1).groupby(level=0).sum().values / 3.6e6
    return em, im, h.tolist(), c.tolist()

_SC = None
def monthly_elec(h, c, em, cop):
    global _SC
    b = model.xian()
    if _SC is None: _SC = model.xian_schedules(idf.epw_start_day(EPW))
    sc = _SC
    m = pd.date_range("2001-01-01", periods=8760, freq="h").month
    A = 1692.0
    le = pd.Series((b["lights_w_m2"] * sc["lights"] + b["equip_w_m2"] * em * sc["equip"]) * A / 1000.0).groupby(m).sum().values
    return np.asarray(h) / cop + np.asarray(c) / cop + le

if __name__ == "__main__":
    with mp.Pool(3) as pool:
        res = pool.map(sim, list(itertools.product(EQ, INF)))
    grid = {(em, im): (np.array(h), np.array(c)) for em, im, h, c in res}
    cops = np.round(np.arange(2.0, 4.01, 0.1), 2)
    def fit(months):
        best = None
        for (em, im), (h, c) in grid.items():
            for cop in cops:
                s = monthly_elec(h, c, em, cop)
                e = np.sum((s[months] - MEAS[months]) ** 2)
                if best is None or e < best[0]: best = (e, em, im, cop)
        return best[1:]
    blind = monthly_elec(*grid[(1.0, 1.0)], 1.0, 3.0)
    allm = np.arange(12); cal = fit(allm)
    calsim = monthly_elec(*grid[(cal[0], cal[1])], cal[0], cal[2])
    loo = np.zeros(12); fold = []
    for k in range(12):
        tr = np.array([i for i in range(12) if i != k]); em, im, cop = fit(tr)
        loo[k] = monthly_elec(*grid[(em, im)], em, cop)[k]; fold.append(dict(month=k+1, equip_mult=em, inf_mult=im, cop=cop))
    out = dict(blind=dict(sim=blind.tolist(), gof=stats.gof(blind, MEAS)),
               calibrated_all_months=dict(params=dict(equip_mult=cal[0], inf_mult=cal[1], cop=cal[2]), sim=calsim.tolist(), gof=stats.gof(calsim, MEAS, p=3)),
               loo_cv=dict(sim=loo.tolist(), gof=stats.gof(loo, MEAS), folds=fold),
               trnsys_published=dict(sim=TRNSYS.tolist(), gof=stats.gof(TRNSYS, MEAS)),
               measured=MEAS.tolist(), grid=[dict(equip_mult=em, inf_mult=im, heat=h, cool=c) for em, im, h, c in res],
               note="Weather = CSWD typical year, not 2022; statistics describe agreement with monthly utility data, not calibration to Guideline 14 under actual weather.")
    json.dump(out, open(os.path.join(OD, "calibration_results.json"), "w"), indent=1, default=float)
    for k in ("blind", "calibrated_all_months", "loo_cv", "trnsys_published"):
        g = out[k]["gof"]; print(k, {a: round(v, 2) for a, v in g.items()}, out[k].get("params", ""))
