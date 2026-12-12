"""EnergyPlus-trained correction of the reduced-order model (Eq. 4 analogue, single site):
60 LHS designs for training, 30 strictly unseen designs for the hold-out test (never simulated before the GP was frozen).
EC/louvre states computed by the controller are replayed in EnergyPlus through EMS actuators."""
import sys, os, json, pickle, time, numpy as np, multiprocessing as mp
sys.path.insert(0, os.path.dirname(__file__))
from scipy.stats import qmc
from lcbf_mc import model as M, fast, idf, eplus, stats, evaluate as EV, OUT, DATA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as Ck
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_predict, KFold

CASE = sys.argv[1]; NTR = int(sys.argv[2]) if len(sys.argv) > 2 else 60; NTE = int(sys.argv[3]) if len(sys.argv) > 3 else 30
from case_setup import setup
b, epw, calib = setup(CASE)
OD = os.path.join(OUT, CASE.lower(), "correction"); os.makedirs(OD, exist_ok=True)

def run_one(args):
    tag, v = args
    ctx_b = setup(CASE)[0]; ctx_b["calib"] = calib
    cl = fast.Climate(ctx_b, epw); x = M.vec_to_x(ctx_b, v)
    sc = M.xian_schedules(cl.start_day) if CASE == "Xian" else M.office_schedules(ctx_b, cl.start_day)
    t0 = time.perf_counter(); r = fast.simulate(ctx_b, x, cl, calib=calib, sched=sc); t_fast = time.perf_counter() - t0
    d = f"/tmp/corr_{CASE}/{tag}"
    p, _ = idf.write_idf(ctx_b, x, epw, d, states=r["st"], sched=sc if CASE == "Xian" else None, calib=calib, extra_outputs=False)
    t0 = time.perf_counter(); err = eplus.run(p, epw, d); t_ep = time.perf_counter() - t0
    A = r["P"]["Af"].sum()
    h = eplus.hourly(d, "Zone Ideal Loads Supply Air Total Heating Energy").sum(axis=1).values / 3.6e6
    c = eplus.hourly(d, "Zone Ideal Loads Supply Air Total Cooling Energy").sum(axis=1).values / 3.6e6
    f = EV.features(ctx_b, x, r)
    return dict(tag=tag, v=list(v), x=x, feat=f.tolist(), ep_heat=h.sum() / A, ep_cool=c.sum() / A,
                rc_heat=r["Qh"].sum() / 1000 / A, rc_cool=r["Qc"].sum() / 1000 / A, t_fast=t_fast, t_eplus=t_ep,
                warnings=eplus.warnings(err), ep_heat_h=h.tolist(), ep_cool_h=c.tolist())

if __name__ == "__main__":
    lo, hi = M.bounds(b); d = len(lo)
    tr = lo + qmc.LatinHypercube(d=d, seed=11).random(NTR) * (hi - lo)
    te = lo + qmc.LatinHypercube(d=d, seed=97).random(NTE) * (hi - lo)
    with mp.Pool(4) as pool:
        R = pool.map(run_one, [(f"tr{i:03d}", v) for i, v in enumerate(tr)])
    X = np.array([r["feat"] for r in R]); sx = StandardScaler().fit(X)
    models = {}; cv = {}
    for k in ("heat", "cool"):
        y = np.array([r[f"ep_{k}"] - r[f"rc_{k}"] for r in R])
        cands = {
            "GP_Matern52_ARD": GaussianProcessRegressor(Ck(1.0) * Matern(length_scale=np.ones(X.shape[1]), nu=2.5) + WhiteKernel(1e-2), normalize_y=True, n_restarts_optimizer=3, random_state=0),
            "Ridge": Ridge(alpha=1.0), "GBT": GradientBoostingRegressor(random_state=0)}
        sc = {}
        for n, m in cands.items():
            pr = cross_val_predict(m, sx.transform(X), y, cv=KFold(5, shuffle=True, random_state=0))
            ytrue = np.array([r[f"ep_{k}"] for r in R]); yhat = np.array([r[f"rc_{k}"] for r in R]) + pr
            sc[n] = stats.gof(yhat, ytrue)["CVRMSE"]
        best = min(sc, key=sc.get); cv[k] = sc
        models[k] = cands["GP_Matern52_ARD"].fit(sx.transform(X), y)  # GP retained as in the original framework
        cv[k]["selected"] = "GP_Matern52_ARD"
    gp = dict(sx=sx, heat=models["heat"], cool=models["cool"], cv=cv)
    pickle.dump(gp, open(os.path.join(OD, "gp_correction.pkl"), "wb"))
    # strictly unseen hold-out (simulated only after the GP was frozen)
    with mp.Pool(4) as pool:
        T = pool.map(run_one, [(f"te{i:03d}", v) for i, v in enumerate(te)])
    Xt = sx.transform(np.array([r["feat"] for r in T]))
    res = {}
    for k in ("heat", "cool"):
        ep = np.array([r[f"ep_{k}"] for r in T]); rc = np.array([r[f"rc_{k}"] for r in T])
        corr = rc + gp[k].predict(Xt)
        res[k] = dict(rc=stats.gof(rc, ep), corrected=stats.gof(corr, ep), kendall_rc=stats.kendall(rc, ep), kendall_corr=stats.kendall(corr, ep))
    tot_ep = np.array([r["ep_heat"] + r["ep_cool"] for r in T]); tot_rc = np.array([r["rc_heat"] + r["rc_cool"] for r in T])
    tot_c = tot_rc + gp["heat"].predict(Xt) + gp["cool"].predict(Xt)
    res["total"] = dict(rc=stats.gof(tot_rc, tot_ep), corrected=stats.gof(tot_c, tot_ep), kendall_rc=stats.kendall(tot_rc, tot_ep), kendall_corr=stats.kendall(tot_c, tot_ep))
    timing = dict(t_fast_mean=float(np.mean([r["t_fast"] for r in R + T])), t_eplus_mean=float(np.mean([r["t_eplus"] for r in R + T])))
    json.dump(dict(cv=cv, holdout=res, timing=timing, n_train=NTR, n_test=NTE,
                   warnings=[r["warnings"] for r in R + T]), open(os.path.join(OD, "correction_results.json"), "w"), indent=1, default=float)
    json.dump(dict(train=R, test=T), open(os.path.join(OD, "correction_runs.json"), "w"), default=float)
    print(json.dumps(dict(cv=cv, holdout={k: {kk: (round(vv["CVRMSE"], 2), round(vv["NMBE"], 2)) if isinstance(vv, dict) else round(vv, 3) for kk, vv in v.items()} for k, v in res.items()}, timing=timing), indent=1, default=float))
