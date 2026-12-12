"""Regensburg v3: investigation of the poor heating (CV(RMSE) 59.8 %) and cooling (107.5 %) validation.

Step 'runs'  : the 100 LHS EnergyPlus runs of the calibration design (calibrate_regensburg.py, same seed) for 2017 and
               2018, with HOURLY zone heating/cooling demand stored (outputs/regensburg/recal_v3/runs/*.npz).
Step 'struct': alternative, physically motivated representations of the HVAC system and of the metered quantity,
               each calibrated on 2017 only and validated on 2018 (split-sample; no 2018 information used):
   S0  H2 electricity (COP 2.8/3.6), ideal loads all year                       (v2 baseline)
   S1  H1 thermal energy, ideal loads all year
   S2  H2 + fixed plant seasons read from the 2017 meter (months with zero 2017 consumption: plant off)
   S3  H2 + weather-driven changeover: heating available when the 7-day running-mean outdoor temperature < T_hl,
       cooling when > T_cl (T_hl 10-18 C, T_cl 12-22 C; DIN/VDI practice of a heating-limit temperature)
   S4  S3 + partially cooled floor area f_c (0.1-1.0): only a fraction of the zones has active cooling
   S5  S4 + heating-system efficiency / COP free (heating COP 1.0-4.0, i.e. thermal-to-metered factor), cooling COP 2-5
 Calibration in each structure: the 100 LHS physical parameter sets x a grid of the structural parameters, objective =
 mean of heating and cooling CV(RMSE) on 2017 (as v2). Post-processing masks are an approximation (zone temperature
 coupling ignored when a plant is off): the selected structure is re-simulated exactly in EnergyPlus (step 'exact').
Step 'bayes' : Bayesian calibration (GP emulator + emcee, as calib_bayes.py) of the physical parameters under the selected
               structure; 2018 posterior predictive (NMBE, CV(RMSE), RMSE, MAE, R2, PI coverage).
Every configuration, successful or not, is written to recal_results.json.
"""
import warnings; warnings.filterwarnings("ignore")
import sys, os, json, time, itertools, numpy as np, pandas as pd, multiprocessing as mp
sys.path.insert(0, os.path.dirname(__file__))
from scipy.stats import qmc
from lcbf_mc import model, idf, eplus, stats, OUT, DATA
import calibrate_regensburg as cr

OD = os.path.join(OUT, "regensburg", "recal_v3"); RD = os.path.join(OD, "runs"); os.makedirs(RD, exist_ok=True)
NAMES = [p[0] for p in cr.PAR]; LO = np.array([p[1] for p in cr.PAR]); HI = np.array([p[2] for p in cr.PAR])
U = qmc.LatinHypercube(d=len(cr.PAR), seed=1).random(100)      # identical to calibrate_regensburg.py
MON = {y: pd.date_range(f"{y}-01-01", periods=8760, freq="h").month.values for y in (2017, 2018)}
M = {y: (cr.MEAS[f"heat_{y}"].values.astype(float), cr.MEAS[f"cool_{y}"].values.astype(float)) for y in (2017, 2018)}


def epw(y): return os.path.join(DATA, "derived", "weather", f"DEU_Regensburg_DWD_{y}.epw")


def sim_hourly(args):
    tag, calib, year, avail = args
    fn = os.path.join(RD, f"{tag}_{year}.npz")
    if os.path.exists(fn): return fn
    b = model.regensburg(); x = model.as_drawn(b); d = f"/tmp/rcl3/{tag}_{year}"
    p, _ = idf.write_idf(b, x, epw(year), d, calib=calib, extra_outputs=False)
    if avail is not None: apply_avail(p, d, avail)
    eplus.run(p, epw(year), d)
    h = eplus.hourly(d, "Zone Ideal Loads Supply Air Total Heating Energy"); c = eplus.hourly(d, "Zone Ideal Loads Supply Air Total Cooling Energy")
    np.savez_compressed(fn, heat=h.values / 3.6e6, cool=c.values / 3.6e6, zones=np.array(list(h.columns)), params=np.array([calib.get(n, np.nan) for n in NAMES]))
    import shutil; shutil.rmtree(d, ignore_errors=True)
    return fn


def apply_avail(p, d, av):
    """Exact plant availability in EnergyPlus: hourly heating/cooling availability schedules on every ideal-loads system;
    cooling availability is zero in the zones that are not cooled."""
    csv = os.path.join(d, "avail.csv"); np.savetxt(csv, np.c_[av["heat"], av["cool"], np.zeros(8760)], delimiter=",", fmt="%d")
    txt = open(p).read().splitlines(); out = []
    for ln in txt:
        if ln.startswith("ZoneHVAC:IdealLoadsAirSystem,"):
            f = ln.rstrip(";").split(","); zn = f[1][:-3]
            while len(f) < 18: f.append("")
            f[16] = "HAVAIL"; f[17] = "CAVAIL" if zn in av["cooled_zones"] else "CNONE"
            ln = ",".join(f) + ";"
        out.append(ln)
    out += [f"Schedule:File,HAVAIL,Any,{os.path.abspath(csv)},1,0,8760,Comma,No,60;", f"Schedule:File,CAVAIL,Any,{os.path.abspath(csv)},2,0,8760,Comma,No,60;",
            f"Schedule:File,CNONE,Any,{os.path.abspath(csv)},3,0,8760,Comma,No,60;"]
    open(p, "w").write("\n".join(out) + "\n")


def stage_runs():
    jobs = [(f"lhs{i:03d}", dict(zip(NAMES, LO + u * (HI - LO))), y, None) for i, u in enumerate(U) for y in (2017, 2018)]
    t0 = time.time()
    with mp.Pool(3) as pool:
        pool.map(sim_hourly, jobs, chunksize=1)
    print("runs", len(jobs), round(time.time() - t0), "s")


def trm(y):
    from lcbf_mc.weather import read_epw
    _, w, _ = read_epw(epw(y)); t = w.tdb.values[:8760].astype(float)
    dm = pd.Series(t).groupby(np.arange(8760) // 24).mean()
    return np.repeat(dm.rolling(7, min_periods=1).mean().values, 24)[:8760]


def load_runs():
    R = {}
    for i in range(100):
        for y in (2017, 2018):
            z = np.load(os.path.join(RD, f"lhs{i:03d}_{y}.npz")); R[(i, y)] = (z["heat"], z["cool"], list(z["zones"]))
    return R


def monthly(h, c, y, s, T, zones):
    """Monthly metered-equivalent consumption under structure s (dict of structural parameters)."""
    hm = np.ones(8760, bool); cm = np.ones(8760, bool)
    if s.get("season17") is not None:
        hm = np.isin(MON[y], s["season17"][0]); cm = np.isin(MON[y], s["season17"][1])
    if s.get("T_hl") is not None:
        hm = T[y] < s["T_hl"]; cm = T[y] > s["T_cl"]
    cz = np.ones(h.shape[1])
    if s.get("f_c") is not None:   # zones cooled: perimeter zones first by descending cooling (largest loads are the cooled rooms) -> area fraction
        k = max(1, int(round(s["f_c"] * h.shape[1]))); order = np.argsort(-c.sum(0)); cz = np.zeros(h.shape[1]); cz[order[:k]] = 1.0
    H = (h.sum(1) * hm); C = ((c * cz).sum(1) * cm)
    ch, cc = s.get("cop_h", 2.8), s.get("cop_c", 3.6)
    return np.bincount(MON[y] - 1, H, 12) / ch, np.bincount(MON[y] - 1, C, 12) / cc


def obj(mh, mc, y):
    return 0.5 * (stats.gof(mh, M[y][0])["CVRMSE"] + stats.gof(mc, M[y][1])["CVRMSE"])


def structures():
    on17_h = [m + 1 for m in range(12) if M[2017][0][m] > 0]; on17_c = [m + 1 for m in range(12) if M[2017][1][m] > 0]
    S = {"S0_H2_allyear": [dict()], "S1_H1_thermal": [dict(cop_h=1.0, cop_c=1.0)],
         "S2_H2_season2017": [dict(season17=(on17_h, on17_c))],
         "S3_H2_changeover": [dict(T_hl=a, T_cl=c) for a in np.arange(10, 18.1, 1) for c in np.arange(12, 22.1, 1)],
         "S4_changeover_partcool": [dict(T_hl=a, T_cl=c, f_c=f) for a in np.arange(10, 18.1, 2) for c in np.arange(12, 22.1, 2) for f in (0.1, 0.2, 0.33, 0.5, 0.67, 1.0)],
         "S5_changeover_partcool_cop": [dict(T_hl=a, T_cl=c, f_c=f, cop_h=ch, cop_c=cc) for a in (12, 14, 16) for c in (14, 16, 18, 20) for f in (0.2, 0.33, 0.5, 1.0)
                                        for ch in (1.0, 1.5, 2.0, 2.8, 4.0) for cc in (2.0, 3.6, 5.0)],
         # H1 is the reading supported by the dataset record itself: the author compares the EnergyPlus "energy requirement"
         # (44.3 MWh/a) directly with the "actual average energy consumption" (43.97 MWh/a) (Mendeley record metadata)
         "S6_H1_changeover_partcool": [dict(T_hl=a, T_cl=c, f_c=f, cop_h=1.0, cop_c=1.0) for a in np.arange(10, 18.1, 2) for c in np.arange(12, 22.1, 2) for f in (0.1, 0.2, 0.33, 0.5, 0.67, 1.0)]}
    return S


def full_gof(mh, mc, y):
    return dict(heat=stats.gof(mh, M[y][0]), cool=stats.gof(mc, M[y][1]), total=stats.gof(np.r_[mh, mc], np.r_[M[y][0], M[y][1]]))


def stage_struct():
    R = load_runs(); T = {y: trm(y) for y in (2017, 2018)}; out = {}
    for nm, grid in structures().items():
        t0 = time.time(); best = None
        for s in grid:
            for i in range(100):
                h, c, zones = R[(i, 2017)]; mh, mc = monthly(h, c, 2017, s, T, zones); v = obj(mh, mc, 2017)
                if best is None or v < best[0]: best = (v, i, s)
        v, i, s = best
        g17 = full_gof(*monthly(*R[(i, 2017)][:2], 2017, s, T, None), 2017); g18 = full_gof(*monthly(*R[(i, 2018)][:2], 2018, s, T, None), 2018)
        mh18, mc18 = monthly(*R[(i, 2018)][:2], 2018, s, T, None)
        out[nm] = dict(n_configs=len(grid) * 100, objective_2017=v, lhs_index=i, physical=dict(zip(NAMES, (LO + U[i] * (HI - LO)).tolist())), structural=s,
                       gof_2017=g17, gof_2018=g18, pred_2018=dict(heat=mh18.tolist(), cool=mc18.tolist()),
                       ashrae14_2018=dict(heat=abs(g18["heat"]["NMBE"]) <= 5 and g18["heat"]["CVRMSE"] <= 15, cool=abs(g18["cool"]["NMBE"]) <= 5 and g18["cool"]["CVRMSE"] <= 15),
                       t_s=time.time() - t0)
        print(nm, "obj17 %.1f | 2018 heat NMBE %.1f CV %.1f R2 %.2f | cool NMBE %.1f CV %.1f R2 %.2f" % (v, g18["heat"]["NMBE"], g18["heat"]["CVRMSE"], g18["heat"]["R2"],
              g18["cool"]["NMBE"], g18["cool"]["CVRMSE"], g18["cool"]["R2"]), s, flush=True)
    json.dump(dict(measured={str(y): dict(heat=M[y][0].tolist(), cool=M[y][1].tolist()) for y in M}, structures=out,
                   note="split-sample: structural and physical parameters selected on 2017 only; 2018 untouched"),
              open(os.path.join(OD, "recal_results.json"), "w"), indent=1, default=float)


def stage_exact():
    """Exact EnergyPlus re-simulation of the best changeover/part-cooling structure (S4 or S5, whichever is better on 2017)."""
    res = json.load(open(os.path.join(OD, "recal_results.json"))); S = res["structures"]
    T = {y: trm(y) for y in (2017, 2018)}; ex = {}
    for nm in ("S3_H2_changeover", "S4_changeover_partcool", "S5_changeover_partcool_cop", "S6_H1_changeover_partcool"):
        s = S[nm]["structural"]; i = S[nm]["lhs_index"]; calib = S[nm]["physical"]
        z = np.load(os.path.join(RD, f"lhs{i:03d}_2017.npz")); zones = list(z["zones"]); c = z["cool"]
        k = max(1, int(round(s.get("f_c", 1.0) * len(zones)))); cooled = [zones[j].split(" ")[0].replace("_IL", "").upper() for j in np.argsort(-c.sum(0))[:k]]
        ex[nm] = {}
        for y in (2017, 2018):
            av = dict(heat=(T[y] < s["T_hl"]).astype(int), cool=(T[y] > s["T_cl"]).astype(int), cooled_zones=set(cooled))
            fn = sim_hourly((f"exact_{nm}", calib, y, av)); zz = np.load(fn)
            mh = np.bincount(MON[y] - 1, zz["heat"].sum(1), 12) / s.get("cop_h", 2.8); mc = np.bincount(MON[y] - 1, zz["cool"].sum(1), 12) / s.get("cop_c", 3.6)
            ex[nm][str(y)] = dict(gof=full_gof(mh, mc, y), heat=mh.tolist(), cool=mc.tolist(), approx_heat=S[nm]["pred_2018"]["heat"] if y == 2018 else None)
            print(nm, y, "exact heat CV %.1f NMBE %.1f cool CV %.1f NMBE %.1f" % (ex[nm][str(y)]["gof"]["heat"]["CVRMSE"], ex[nm][str(y)]["gof"]["heat"]["NMBE"],
                  ex[nm][str(y)]["gof"]["cool"]["CVRMSE"], ex[nm][str(y)]["gof"]["cool"]["NMBE"]), "cooled zones", cooled, flush=True)
    res["exact"] = ex; json.dump(res, open(os.path.join(OD, "recal_results.json"), "w"), indent=1, default=float)


def stage_bayes():
    """Bayesian calibration (GP emulators of the 24 monthly outputs per year, emcee) of the five physical parameters
    under (a) the structure with the best 2017 objective and (b) S6, the thermal-meter reading supported by the dataset
    record. Likelihood on 2017 only, with separate discrepancy SDs for heating and cooling; 2018 posterior predictive."""
    import calib_bayes as cb, emcee
    res = json.load(open(os.path.join(OD, "recal_results.json"))); S = res["structures"]; R = load_runs(); T = {y: trm(y) for y in (2017, 2018)}
    best = min(S, key=lambda k: S[k]["objective_2017"]); out = {}; rng = np.random.default_rng(11)
    for nm in dict.fromkeys([best, "S6_H1_changeover_partcool"]):
        print('bayes structure', nm, flush=True)
        s = S[nm]["structural"]
        if isinstance(s.get("season17"), list): s["season17"] = tuple(s["season17"])
        Y = {y: np.array([np.r_[monthly(*R[(i, y)][:2], y, s, T, None)] for i in range(100)]) for y in (2017, 2018)}
        G = {y: cb.fit_gp(U, Y[y]) for y in (2017, 2018)}; chk = {str(y): cb.emulator_check(U, Y[y], 20) for y in (2017, 2018)}
        meas17 = np.r_[M[2017][0], M[2017][1]]; meas18 = np.r_[M[2018][0], M[2018][1]]
        def logp(TH):
            o = np.full(len(TH), -np.inf); ok = np.all((TH[:, :5] >= 0) & (TH[:, :5] <= 1), 1) & np.all((TH[:, 5:] > np.log(20)) & (TH[:, 5:] < np.log(2e4)), 1)
            if ok.any():
                m, sd = cb.gp_pred(G[2017], TH[ok, :5], True); sig = np.c_[np.repeat(np.exp(TH[ok][:, [5]]), 12, 1), np.repeat(np.exp(TH[ok][:, [6]]), 12, 1)]
                var = sig ** 2 + sd ** 2; o[ok] = -0.5 * np.sum((meas17 - m) ** 2 / var + np.log(var), 1)
            return o
        nw = 32; p0 = np.c_[rng.uniform(0.05, 0.95, (nw, 5)), np.log(rng.uniform(200, 2000, (nw, 2)))]
        np.random.seed(11); sm = emcee.EnsembleSampler(nw, 7, logp, vectorize=True); sm.run_mcmc(p0, 6000, progress=False)
        ch = sm.get_chain(discard=2000, thin=10, flat=True); sel = ch[rng.choice(len(ch), 1500, replace=False)]
        phys = np.c_[np.array([LO[j] + ch[:, j] * (HI[j] - LO[j]) for j in range(5)]).T, np.exp(ch[:, 5:])]
        np.save(os.path.join(OD, f"bayes_chain_{nm}.npy"), phys)   # physical units + discrepancy SDs, used by case_setup and mc_v3
        r = {}
        for y, meas in ((2017, meas17), (2018, meas18)):
            m, sd = cb.gp_pred(G[y], sel[:, :5], True); sig = np.c_[np.repeat(np.exp(sel[:, [5]]), 12, 1), np.repeat(np.exp(sel[:, [6]]), 12, 1)]
            D = m + rng.normal(size=m.shape) * np.sqrt(sig ** 2 + sd ** 2); pm = m.mean(0); lo, hi = np.quantile(D, 0.025, 0), np.quantile(D, 0.975, 0)
            g = full_gof(pm[:12], pm[12:], y)
            for k, sl in (("heat", slice(0, 12)), ("cool", slice(12, 24))): g[k]["coverage95"] = float(np.mean((meas[sl] >= lo[sl]) & (meas[sl] <= hi[sl])))
            r[str(y)] = dict(gof=g, mean=pm.tolist(), lo=lo.tolist(), hi=hi.tolist())
        post = {n: float(LO[j] + np.median(ch[:, j]) * (HI[j] - LO[j])) for j, n in enumerate(NAMES)}
        out[nm] = dict(structural=s, emulator_check=chk, acceptance=float(np.mean(sm.acceptance_fraction)), posterior_median=post,
                       sigma_median=dict(heat=float(np.exp(np.median(ch[:, 5]))), cool=float(np.exp(np.median(ch[:, 6])))),
                       at_bound={n: bool(np.median(ch[:, j]) < 0.05 or np.median(ch[:, j]) > 0.95) for j, n in enumerate(NAMES)}, pred=r)
        g = r["2018"]["gof"]
        print("bayes", nm, "2018 heat NMBE %.1f CV %.1f cov %.2f | cool NMBE %.1f CV %.1f cov %.2f" % (g["heat"]["NMBE"], g["heat"]["CVRMSE"], g["heat"]["coverage95"],
              g["cool"]["NMBE"], g["cool"]["CVRMSE"], g["cool"]["coverage95"]), post, flush=True)
    res = json.load(open(os.path.join(OD, "recal_results.json"))); res["bayes"] = out
    json.dump(res, open(os.path.join(OD, "recal_results.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    for st in sys.argv[1:]: globals()[f"stage_{st}"]()
