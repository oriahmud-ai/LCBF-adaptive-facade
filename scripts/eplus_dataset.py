"""Task 4: expanded EnergyPlus training data with adaptive sampling, learner comparison on identical partitions,
uncertainty-aware correction, learning curves and the cooling-bias diagnosis.

Stages
  pool   : 1,500-design LHS pool evaluated with the fast model (constraint margins for boundary targeting)
  init   : 160 space-filling designs (maximin subset of the pool) simulated in EnergyPlus
  adapt  : batches of 40 until 400 training designs; score = normalised GP predictive SD of the heating and cooling
           corrections + boundary weight exp(-|g_j|/s_j) of the fast-model constraint margins (overheating, glare,
           cost); greedy maximin within the batch
  test   : 120 independent LHS designs (seed 4242), simulated only after all models are frozen
  learn  : GP (Matern 5/2 ARD), GBT, RF, Ridge, MLP on identical partitions; learning curves 100/200/300/400;
           90 % prediction-interval coverage (GP: +-1.645 sd; GBT: quantile 5/95; RF: tree quantiles)
Usage: python3 eplus_dataset.py CASE [stage ...]
"""
import warnings; warnings.filterwarnings("ignore")
import sys, os, json, pickle, time, numpy as np, multiprocessing as mp
sys.path.insert(0, os.path.dirname(__file__))
from scipy.stats import qmc
from lcbf_mc import model as M, fast, idf, eplus, stats, evaluate as EV, OUT
from case_setup import setup
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as Ck
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor

CASE = sys.argv[1]; STAGES = sys.argv[2:] or ["pool", "init", "adapt", "test", "learn"]
OD = os.path.join(OUT, CASE.lower(), "correction_v2"); os.makedirs(OD, exist_ok=True)
N0, NB, NTR, NTE = 160, 40, 400, 120
_B = None

def B():
    global _B
    if _B is None:
        b, epw, cal = setup(CASE); ctx = EV.Context(b, epw, cal); _B = (b, epw, cal, ctx)
    return _B

def fast_eval(v):
    b, epw, cal, ctx = B(); x = M.vec_to_x(b, v)
    r = EV.evaluate(ctx, x, use_gp=False)
    return dict(WLC=float(r["WLC"]), LCC=float(r["LCC"]), overheat_h=float(r["overheat_h"]), fglare=float(r["fglare"]))

def run_one(args):
    tag, v = args
    b, epw, cal, ctx = B(); x = M.vec_to_x(b, v)
    t0 = time.perf_counter(); r = fast.simulate(b, x, ctx.cl, calib=cal, sched=ctx.sched); t_fast = time.perf_counter() - t0
    d = f"/tmp/epd_{CASE}/{tag}"
    p, _ = idf.write_idf(b, x, epw, d, states=r["st"], sched=ctx.sched if b["use"] == "residential" else None, calib=cal, extra_outputs=False)
    t0 = time.perf_counter(); err = eplus.run(p, epw, d); t_ep = time.perf_counter() - t0
    A = r["P"]["Af"].sum()
    h = eplus.hourly(d, "Zone Ideal Loads Supply Air Total Heating Energy").sum(axis=1).values / 3.6e6
    c = eplus.hourly(d, "Zone Ideal Loads Supply Air Total Cooling Energy").sum(axis=1).values / 3.6e6
    f = EV.features(b, x, r)
    sol = float(sum(w[3] for w in r["P"]["win"]) / A)
    mon = np.repeat(np.arange(12), [744, 672, 744, 720, 744, 720, 744, 744, 720, 744, 720, 744])
    out = dict(tag=tag, v=list(map(float, v)), feat=f.tolist() + [sol], ep_heat=h.sum() / A, ep_cool=c.sum() / A,
               rc_heat=r["Qh"].sum() / 1000 / A, rc_cool=r["Qc"].sum() / 1000 / A, t_fast=t_fast, t_eplus=t_ep,
               warnings=eplus.warnings(err),
               ep_cool_m=np.bincount(mon, c, 12).tolist(), rc_cool_m=np.bincount(mon, r["Qc"].sum(1)[:8760] / 1000, 12).tolist(),
               ep_heat_m=np.bincount(mon, h, 12).tolist(), rc_heat_m=np.bincount(mon, r["Qh"].sum(1)[:8760] / 1000, 12).tolist())
    import shutil; shutil.rmtree(d, ignore_errors=True)
    return out

def pmap(fn, items, procs=4):
    with mp.Pool(procs) as pool:
        return pool.map(fn, items, chunksize=1)

def unit(V):
    b = B()[0]; lo, hi = M.bounds(b); return (np.asarray(V) - lo) / (hi - lo)

def maximin(cands_u, chosen_u, k, score=None):
    sel = []; C = list(chosen_u)
    for _ in range(k):
        dmin = np.min(np.linalg.norm(cands_u[:, None, :] - np.array(C)[None, :, :], axis=2), axis=1) if C else np.ones(len(cands_u))
        s = dmin if score is None else dmin * score
        s[sel] = -1
        i = int(np.argmax(s)); sel.append(i); C.append(cands_u[i])
    return sel

def fit_gp(X, y):
    k = Ck(1.0) * Matern(length_scale=np.ones(X.shape[1]), nu=2.5, length_scale_bounds=(1e-2, 1e3)) + WhiteKernel(1e-2, (1e-6, 1e1))
    return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=0).fit(X, y)

def load(name):
    fn = os.path.join(OD, name); return json.load(open(fn)) if os.path.exists(fn) else None

def save(name, obj):
    json.dump(obj, open(os.path.join(OD, name), "w"), default=float)

if __name__ == "__main__":
    b = B()[0]; lo, hi = M.bounds(b); d = len(lo)
    T0 = time.time()
    if "pool" in STAGES:
        Vp = lo + qmc.LatinHypercube(d=d, seed=777).random(1500) * (hi - lo)
        R = pmap(fast_eval, list(Vp))
        x0 = M.as_drawn(b); r0 = EV.evaluate(B()[3], x0, use_gp=False)
        save("pool.json", dict(V=Vp.tolist(), R=R, ref=dict(overheat_h=float(r0["overheat_h"]), fglare=float(r0["fglare"]), LCC=float(r0["LCC"]))))
        print("pool", round(time.time() - T0), "s")
    pool = load("pool.json"); Vp = np.array(pool["V"]); ref = pool["ref"]
    G = np.array([[r["overheat_h"] - ref["overheat_h"], r["fglare"] - max(0.05, ref["fglare"]), r["LCC"] - 1.3 * ref["LCC"]] for r in pool["R"]])
    scale = np.maximum(np.std(G, 0), 1e-9) * 0.25
    bw = np.exp(-np.abs(G) / scale).max(1)  # boundary weight
    Up = unit(Vp)
    if "init" in STAGES:
        sel = maximin(Up, [], N0)
        t0 = time.time(); R = pmap(run_one, [(f"tr{i:03d}", Vp[j]) for i, j in enumerate(sel)])
        save("train.json", dict(runs=R, pool_idx=sel, batches=[dict(n=len(R), kind="maximin", seconds=time.time() - t0)]))
        print("init", len(R), round(time.time() - t0), "s")
    if "adapt" in STAGES:
        tr = load("train.json")
        while len(tr["runs"]) < NTR:
            X = np.array([r["feat"] for r in tr["runs"]]); sx = StandardScaler().fit(X)
            # GP on correction residuals; prediction on the pool requires fast features -> use x-only GP for acquisition
            Ux = unit(np.array([r["v"] for r in tr["runs"]]))
            sd = np.zeros(len(Up))
            for k in ("heat", "cool"):
                y = np.array([r[f"ep_{k}"] - r[f"rc_{k}"] for r in tr["runs"]])
                g = fit_gp(Ux, y); _, s = g.predict(Up, return_std=True); sd += s / (np.std(y) + 1e-9)
            used = set(tr["pool_idx"])
            score = (sd / sd.max()) * (0.5 + 0.5 * bw)
            score[list(used)] = 0
            cand = np.argsort(-score)[:400]
            sub = maximin(Up[cand], list(Ux), NB, score=score[cand] / score[cand].max())
            sel = [int(cand[i]) for i in sub]
            t0 = time.time(); n = len(tr["runs"])
            R = pmap(run_one, [(f"tr{n + i:03d}", Vp[j]) for i, j in enumerate(sel)])
            tr["runs"] += R; tr["pool_idx"] += sel
            tr["batches"].append(dict(n=len(R), kind="adaptive (GP SD x boundary weight, maximin)", seconds=time.time() - t0,
                                      mean_boundary_weight=float(bw[sel].mean()), mean_sd_score=float((sd / sd.max())[sel].mean())))
            save("train.json", tr); print("adapt", len(tr["runs"]), round(time.time() - t0), "s")
    if "test" in STAGES:
        Vt = lo + qmc.LatinHypercube(d=d, seed=4242).random(NTE) * (hi - lo)
        t0 = time.time(); R = pmap(run_one, [(f"te{i:03d}", v) for i, v in enumerate(Vt)])
        save("test.json", dict(runs=R, seconds=time.time() - t0)); print("test", round(time.time() - t0), "s")
    if "learn" in STAGES:
        tr = load("train.json")["runs"]; te = load("test.json")["runs"]
        res = dict(n_train=len(tr), n_test=len(te), learners={}, curves={}, coverage={}, bias={})
        Xtr = np.array([r["feat"] for r in tr]); Xte = np.array([r["feat"] for r in te])
        sx = StandardScaler().fit(Xtr)
        def mk(kind, q=None):
            if kind == "GP": return None
            if kind == "GBT": return GradientBoostingRegressor(n_estimators=500, max_depth=3, learning_rate=0.03, subsample=0.8, random_state=0, **({"loss": "quantile", "alpha": q} if q else {}))
            if kind == "RF": return RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=0, n_jobs=1)
            if kind == "Ridge": return Ridge(alpha=1.0)
            if kind == "MLP": return MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-3, max_iter=4000, random_state=0)
        models = {}
        for k in ("heat", "cool"):
            ytr = np.array([r[f"ep_{k}"] - r[f"rc_{k}"] for r in tr]); ep = np.array([r[f"ep_{k}"] for r in te]); rc = np.array([r[f"rc_{k}"] for r in te])
            res["learners"][k] = {"uncorrected": stats.gof(rc, ep)}
            for kind in ("GP", "GBT", "RF", "Ridge", "MLP"):
                t0 = time.time()
                m = fit_gp(sx.transform(Xtr), ytr) if kind == "GP" else mk(kind).fit(sx.transform(Xtr), ytr)
                p = rc + m.predict(sx.transform(Xte))
                g = stats.gof(p, ep); g["fit_s"] = time.time() - t0; g["kendall"] = stats.kendall(p, ep)
                res["learners"][k][kind] = g; models[(k, kind)] = m
            # learning curve (GP and GBT) on nested subsets in sampling order
            res["curves"][k] = {}
            for kind in ("GP", "GBT"):
                pts = []
                for n in (100, 160, 200, 300, 400):
                    if n > len(tr): continue
                    sxn = StandardScaler().fit(Xtr[:n])
                    m = fit_gp(sxn.transform(Xtr[:n]), ytr[:n]) if kind == "GP" else mk(kind).fit(sxn.transform(Xtr[:n]), ytr[:n])
                    p = rc + m.predict(sxn.transform(Xte)); g = stats.gof(p, ep)
                    pts.append(dict(n=n, CVRMSE=g["CVRMSE"], NMBE=g["NMBE"], R2=g["R2"]))
                res["curves"][k][kind] = pts
            # 90 % prediction intervals
            gp = models[(k, "GP")]; mu, sd = gp.predict(sx.transform(Xte), return_std=True)
            cov_gp = float(np.mean(np.abs(rc + mu - ep) <= 1.645 * sd))
            ql = mk("GBT", 0.05).fit(sx.transform(Xtr), ytr).predict(sx.transform(Xte)); qh = mk("GBT", 0.95).fit(sx.transform(Xtr), ytr).predict(sx.transform(Xte))
            cov_q = float(np.mean((ep >= rc + ql) & (ep <= rc + qh)))
            rf = models[(k, "RF")]; allt = np.array([t.predict(sx.transform(Xte)) for t in rf.estimators_])
            cov_rf = float(np.mean((ep >= rc + np.quantile(allt, 0.05, 0)) & (ep <= rc + np.quantile(allt, 0.95, 0))))
            res["coverage"][k] = dict(GP=cov_gp, GBT_quantile=cov_q, RF_trees=cov_rf, GP_mean_halfwidth=float(1.645 * sd.mean()),
                                      GBTq_mean_halfwidth=float(((qh - ql) / 2).mean()))
        # cooling-bias diagnosis: old (60-run) correction vs new, by month and by design class
        try:
            old = pickle.load(open(os.path.join(OUT, CASE.lower(), "correction", "gp_correction.pkl"), "rb"))
            fo = np.array([r["feat"][:-1] for r in te])
            pc_old = np.array([r["rc_cool"] for r in te]) + old["cool"].predict(old["sx"].transform(fo))
            ep = np.array([r["ep_cool"] for r in te])
            res["bias"]["cool_old_60run"] = stats.gof(pc_old, ep)
        except Exception as e:
            res["bias"]["cool_old_60run"] = f"not comparable: {e}"
        ep = np.array([r["ep_cool"] for r in te]); pc = np.array([r["rc_cool"] for r in te]) + models[("cool", "GP")].predict(sx.transform(Xte))
        ec = np.array([M.vec_to_x(b, r["v"]).get("ec", 0) for r in te]); lv = np.array([M.vec_to_x(b, r["v"]).get("louvre", 0) for r in te])
        res["bias"]["cool_new_by_ec"] = {str(v): stats.gof(pc[ec == v], ep[ec == v])["NMBE"] for v in (0, 1) if (ec == v).sum() > 3}
        res["bias"]["cool_new_by_louvre"] = {str(v): stats.gof(pc[lv == v], ep[lv == v])["NMBE"] for v in (0, 1) if (lv == v).sum() > 3}
        epm = np.array([r["ep_cool_m"] for r in te]).sum(0); rcm = np.array([r["rc_cool_m"] for r in te]).sum(0)
        res["bias"]["monthly_uncorrected_ratio_rc_over_ep"] = (rcm / np.maximum(epm, 1e-9)).tolist()
        res["timing"] = dict(t_fast_mean=float(np.mean([r["t_fast"] for r in tr + te])), t_eplus_mean=float(np.mean([r["t_eplus"] for r in tr + te])),
                             n_warn_runs=int(sum(1 for r in tr + te if r["warnings"])))
        # freeze the selected correction (GP retained if within 10 % CV(RMSE) of the best, else best)
        sel = {}
        for k in ("heat", "cool"):
            cvs = {kind: res["learners"][k][kind]["CVRMSE"] for kind in ("GP", "GBT", "RF", "Ridge", "MLP")}
            best = min(cvs, key=cvs.get); sel[k] = "GP" if cvs["GP"] <= 1.1 * cvs[best] else best
        res["selected"] = sel
        sxa = StandardScaler().fit(np.r_[Xtr, Xte])
        Xa = sxa.transform(np.r_[Xtr, Xte]); fin = {}
        for k in ("heat", "cool"):
            ya = np.r_[[r[f"ep_{k}"] - r[f"rc_{k}"] for r in tr], [r[f"ep_{k}"] - r[f"rc_{k}"] for r in te]]
            fin[k] = fit_gp(Xa, ya) if sel[k] == "GP" else mk(sel[k]).fit(Xa, ya)
        pickle.dump(dict(sx=sxa, heat=fin["heat"], cool=fin["cool"], selected=sel, n=len(Xa), extra_feature="glazing area per floor area"),
                    open(os.path.join(OD, "correction_v2.pkl"), "wb"))
        save("learn_results.json", res)
        for k in ("heat", "cool"):
            print(k, {kk: (round(v["CVRMSE"], 2), round(v["NMBE"], 2), round(v["R2"], 3)) for kk, v in res["learners"][k].items()}, res["coverage"][k])
        print(res["bias"], res["selected"])
