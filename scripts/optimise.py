"""LCBF-MC closed loop for one case: dataset -> surrogates -> NSGA-II (4 objectives, TOPSIS) -> B1 algorithm benchmark ->
import warnings; warnings.filterwarnings("ignore")
B4 control-smoothness tolerance study -> physics re-simulation of every reported design.
Usage: python optimise.py <Regensburg|Xian> [stage ...]"""
import sys, os, json, time, pickle, math, numpy as np, pandas as pd, multiprocessing as mp
sys.path.insert(0, os.path.dirname(__file__))
from scipy.stats import qmc, kruskal, mannwhitneyu, wilcoxon
from statsmodels.stats.multitest import multipletests
from lcbf_mc import model as M, evaluate as EV, stats, OUT
from case_setup import setup

CASE = sys.argv[1]; STAGES = sys.argv[2:] or ["data", "surr", "moo", "b1", "b4"]
OD = os.path.join(OUT, CASE.lower(), "optimisation"); os.makedirs(OD, exist_ok=True)
OUTS = ["WLC", "LCC", "UDI", "overheat_h", "fglare", "upfront", "L1"]
_CTX = None

def ctx():
    global _CTX
    if _CTX is None:
        b, epw, cal = setup(CASE); _CTX = EV.Context(b, epw, cal)
        _CTX.load_gp(os.path.join(OUT, CASE.lower(), "correction", "gp_correction.pkl"))
    return _CTX

def phys(v):
    c = ctx(); x = M.vec_to_x(c.b, v); r = EV.evaluate(c, x); r.pop("items", None)
    p = EV.prior(c, x); r["prior_WLC"] = p["WLC"]; r["prior_LCC"] = p["LCC"]
    return r

def phys_many(V, procs=4):
    with mp.Pool(procs) as pool:
        return pool.map(phys, [np.asarray(v) for v in V])

def ref():
    c = ctx(); x0 = M.as_drawn(c.b); r0 = EV.evaluate(c, x0); r0.pop("items", None)
    return x0, r0

def constraints(r, r0, lcc_limit=None):
    lim = 1.3 * r0["LCC"] if lcc_limit is None else lcc_limit
    return np.array([r["fglare"] - max(0.05, r0["fglare"]), r["overheat_h"] - r0["overheat_h"] * 1.0 - 1e-9, r["LCC"] - lim])

# ------------------------------------------------------------------ data
def stage_data():
    b = ctx().b; lo, hi = M.bounds(b)
    V = lo + qmc.LatinHypercube(d=len(lo), seed=5).random(600) * (hi - lo)
    t0 = time.time(); R = phys_many(V); t = time.time() - t0
    df = pd.DataFrame(R); df[[n for n, *_ in M.var_spec(b)]] = V
    df.to_csv(os.path.join(OD, "dataset_600.csv"), index=False)
    x0, r0 = ref()
    json.dump(dict(t_dataset_s=t, n=600, ref=r0, x0=x0), open(os.path.join(OD, "dataset_meta.json"), "w"), indent=1, default=float)
    print("dataset", t, "s")

# ------------------------------------------------------------------ surrogates
def load_data():
    b = ctx().b; df = pd.read_csv(os.path.join(OD, "dataset_600.csv")); names = [n for n, *_ in M.var_spec(b)]
    return df, names

def stage_surr():
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as Ck
    from sklearn.preprocessing import StandardScaler
    df, names = load_data(); X = df[names].values; rng = np.random.default_rng(0); idx = rng.permutation(len(df)); tr, te = idx[:450], idx[450:]
    sx = StandardScaler().fit(X[tr]); res = {}; models = {}
    def mk(kind):
        if kind == "GBT": return GradientBoostingRegressor(n_estimators=400, max_depth=3, learning_rate=0.05, random_state=0)
        if kind == "RF": return RandomForestRegressor(n_estimators=300, random_state=0, n_jobs=4)
        return GaussianProcessRegressor(Ck(1.0) * Matern(length_scale=np.ones(X.shape[1]), nu=2.5) + WhiteKernel(1e-3), normalize_y=True, random_state=0)
    for o in OUTS:
        y = df[o].values; pri = df.get(f"prior_{o}")
        res[o] = {}
        for kind in ("GBT", "RF", "GP"):
            for use_prior in ([True, False] if pri is not None else [False]):
                yt = y - pri.values if use_prior else y
                t0 = time.time(); m = mk(kind).fit(sx.transform(X[tr]), yt[tr]); tfit = time.time() - t0
                t0 = time.time(); p = m.predict(sx.transform(X[te])); tpred = (time.time() - t0) / len(te)
                if use_prior: p = p + pri.values[te]
                g = stats.gof(p, y[te]); res[o][f"{kind}{'+prior' if use_prior else ''}"] = dict(R2=1 - np.sum((p - y[te])**2) / np.sum((y[te] - y[te].mean())**2), CVRMSE=g["CVRMSE"], RMSE=g["RMSE"], MAE=g["MAE"], t_fit=tfit, t_pred=tpred)
        # optimiser surrogate: GBT (+prior when available), refit on all 600
        up = False  # optimiser surrogates are fitted directly (the prior costs ~50 ms per call); prior benefit reported in the learning curve
        yt = y
        models[o] = dict(model=mk("GBT").fit(sx.transform(X), yt), prior=up)
    # learning curve with/without prior for WLC (100 training designs)
    lc = {}
    for ntr in (50, 100, 200, 450):
        for use_prior in (True, False):
            sub = tr[:ntr]; y = df["WLC"].values; pri = df["prior_WLC"].values
            yt = y - pri if use_prior else y
            m = mk("GBT").fit(sx.transform(X[sub]), yt[sub]); p = m.predict(sx.transform(X[te])) + (pri[te] if use_prior else 0)
            lc[f"{ntr}_{'prior' if use_prior else 'noprior'}"] = stats.gof(p, y[te])["CVRMSE"]
    pickle.dump(dict(sx=sx, models=models, names=names), open(os.path.join(OD, "surrogates.pkl"), "wb"))
    json.dump(dict(holdout=res, learning_curve=lc), open(os.path.join(OD, "surrogate_results.json"), "w"), indent=1, default=float)
    for o in OUTS: print(o, {k: round(v["R2"], 4) for k, v in res[o].items()})
    print(lc)

class Surr:
    def __init__(self):
        d = pickle.load(open(os.path.join(OD, "surrogates.pkl"), "rb")); self.d = d; self.b = ctx().b
        self.pc = {}
    def __call__(self, V):
        V = np.atleast_2d(V); Xs = self.d["sx"].transform(V); out = {}
        for o, m in self.d["models"].items():
            out[o] = m["model"].predict(Xs)
        if any(m["prior"] for m in self.d["models"].values()):
            pri = np.array([self._prior(v) for v in V])
            for o, m in self.d["models"].items():
                if m["prior"]: out[o] = out[o] + pri[:, ["WLC", "LCC"].index(o)]
        return out
    def _prior(self, v):
        key = tuple(np.round(v, 6))
        if key not in self.pc:
            p = EV.prior(ctx(), M.vec_to_x(self.b, v)); self.pc[key] = (p["WLC"], p["LCC"])
        return self.pc[key]

# ------------------------------------------------------------------ problems (pymoo)
from pymoo.core.problem import Problem
class Prob(Problem):
    def __init__(self, surr, objs, r0, fixed=None, lcc_cap=True, lcc_limit=None):
        b = ctx().b; lo, hi = M.bounds(b); self.surr = surr; self.objs = objs; self.r0 = r0; self.fixed = fixed or {}; self.lcc_cap = lcc_cap
        self.lcc_limit = 1.3 * r0["LCC"] if lcc_limit is None else lcc_limit
        self.names = [n for n, *_ in M.var_spec(b)]; self.types = [t for _, _, _, t, _ in M.var_spec(b)]
        super().__init__(n_var=len(lo), n_obj=len(objs), n_ieq_constr=3, xl=lo, xu=hi)
        self.nev = 0
    def clean(self, X):
        X = np.array(X, float)
        for j, t in enumerate(self.types):
            if t == "b": X[:, j] = np.round(X[:, j])
        for n, v in self.fixed.items(): X[:, self.names.index(n)] = v
        return X
    def _evaluate(self, X, out, *a, **k):
        X = self.clean(X); s = self.surr(X); self.nev += len(X)
        F = []
        for o in self.objs:
            F.append(-s["UDI"] if o == "UDI" else s[o])
        out["F"] = np.column_stack(F)
        r0 = self.r0
        out["G"] = np.column_stack([s["fglare"] - max(0.05, r0["fglare"]), s["overheat_h"] - r0["overheat_h"], (s["LCC"] - self.lcc_limit) if self.lcc_cap else -np.ones(len(X))])

def run_alg(name, prob, seed, budget=10000):
    from pymoo.optimize import minimize
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.algorithms.soo.nonconvex.ga import GA
    from pymoo.algorithms.soo.nonconvex.de import DE
    from pymoo.algorithms.soo.nonconvex.pso import PSO
    from pymoo.operators.sampling.lhs import LHS
    if name == "Random":
        lo, hi = prob.xl, prob.xu; V = prob.clean(lo + np.random.default_rng(seed).random((budget, prob.n_var)) * (hi - lo))
        out = {}; prob._evaluate(V, out); F, G = out["F"], out["G"]; feas = (G <= 0).all(1)
        k = np.argmin(np.where(feas, F[:, 0], np.inf)); return V[k:k+1], F[k:k+1]
    alg = {"NSGA-II": NSGA2(pop_size=100), "GA": GA(pop_size=100), "DE": DE(pop_size=100), "PSO": PSO(pop_size=100)}[name]
    gens = budget // 100
    res = minimize(prob, alg, ("n_gen", gens), seed=seed, verbose=False)
    X = np.atleast_2d(res.X) if res.X is not None else np.atleast_2d(res.pop.get("X")[:1])
    F = np.atleast_2d(res.F) if res.F is not None else np.atleast_2d(res.pop.get("F")[:1])
    return prob.clean(X), F

def a12(a, b):
    a, b = np.asarray(a), np.asarray(b); return float(((a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (len(a) * len(b)))

# ------------------------------------------------------------------ 4-objective NSGA-II + TOPSIS
def topsis(Fm):
    # Fm: rows designs, cols objectives (all minimised)
    P = (Fm - Fm.min(0)) + 1e-12; P = P / P.sum(0)
    e = -(P * np.log(P)).sum(0) / math.log(len(Fm)); w = (1 - e) / (1 - e).sum()
    N = Fm / np.sqrt((Fm**2).sum(0)); Vw = N * w
    best, worst = Vw.min(0), Vw.max(0)
    d1 = np.sqrt(((Vw - best)**2).sum(1)); d2 = np.sqrt(((Vw - worst)**2).sum(1))
    return np.argmax(d2 / (d1 + d2)), w

def stage_moo():
    surr = Surr(); x0, r0 = ref(); b = ctx().b; out = {}
    for tag, fixed in (("O1", None), ("O2", {"ec": 1, "louvre": 1})):
        prob = Prob(surr, ["WLC", "LCC", "UDI", "overheat_h"], r0, fixed, lcc_cap=(tag == "O1"))
        t0 = time.time(); X, F = run_alg("NSGA-II", prob, 0, 15000); t_opt = time.time() - t0
        X = np.unique(X, axis=0)
        t0 = time.time(); R = phys_many(X); t_rs = time.time() - t0
        feas = np.array([(constraints(r, r0)[:(3 if tag == "O1" else 2)] <= 1e-9).all() for r in R])
        Fm = np.array([[r["WLC"], r["LCC"], -r["UDI"], r["overheat_h"]] for r in R])
        idx = np.where(feas)[0] if feas.any() else np.arange(len(R)); k, w = topsis(Fm[idx]); kk = idx[k]
        sF = surr(X)
        err = np.abs(sF["WLC"] - np.array([r["WLC"] for r in R])) / np.array([r["WLC"] for r in R])
        out[tag] = dict(x=M.vec_to_x(b, X[kk]), r=R[kk], weights=w.tolist(), n_front=len(X), n_feasible=int(feas.sum()),
                        mean_surr_err_WLC=float(err.mean() * 100), max_surr_err_WLC=float(err.max() * 100), t_opt=t_opt, t_resim=t_rs, n_surr_evals=prob.nev,
                        front=[dict(WLC=r["WLC"], LCC=r["LCC"], UDI=r["UDI"], overheat_h=r["overheat_h"], feasible=bool(f)) for r, f in zip(R, feas)])
        print(tag, out[tag]["n_front"], out[tag]["n_feasible"], round(R[kk]["WLC"], 1), round(r0["WLC"], 1), out[tag]["x"])
    out["D0"] = dict(x=x0, r=r0)
    json.dump(out, open(os.path.join(OD, "moo_results.json"), "w"), indent=1, default=float)

# ------------------------------------------------------------------ B1 benchmark (single objective WLC)
def stage_b1():
    surr = Surr(); x0, r0 = ref(); res = {}
    for alg in ("NSGA-II", "GA", "DE", "PSO", "Random"):
        res[alg] = []
        for s in range(10):
            prob = Prob(surr, ["WLC"], r0)
            t0 = time.time(); X, F = run_alg(alg, prob, s, 10000); t = time.time() - t0
            k = int(np.argmin(F[:, 0])); r = phys(X[k])
            res[alg].append(dict(seed=s, WLC=r["WLC"], surr_WLC=float(F[k, 0]), feasible=bool((constraints(r, r0) <= 1e-9).all()), time_s=t, x=X[k].tolist()))
        print(alg, np.mean([q["WLC"] for q in res[alg]]), np.std([q["WLC"] for q in res[alg]]), sum(q["feasible"] for q in res[alg]))
    base = [q["WLC"] for q in res["NSGA-II"]]; others = [a for a in res if a != "NSGA-II"]
    kw = kruskal(*[[q["WLC"] for q in res[a]] for a in res])
    ps = [mannwhitneyu(base, [q["WLC"] for q in res[a]], alternative="two-sided").pvalue for a in others]
    holm = multipletests(ps, method="holm")[1]
    summ = {a: dict(mean=float(np.mean([q["WLC"] for q in res[a]])), sd=float(np.std([q["WLC"] for q in res[a]], ddof=1)),
                    min=float(np.min([q["WLC"] for q in res[a]])), max=float(np.max([q["WLC"] for q in res[a]])),
                    feasible=int(sum(q["feasible"] for q in res[a])), time=float(np.mean([q["time_s"] for q in res[a]])),
                    holm_p=(float(holm[others.index(a)]) if a in others else None), A12=(a12(base, [q["WLC"] for q in res[a]]) if a in others else None)) for a in res}
    json.dump(dict(runs=res, summary=summ, kruskal_p=float(kw.pvalue), ref_WLC=r0["WLC"]), open(os.path.join(OD, "b1_results.json"), "w"), indent=1, default=float)

# ------------------------------------------------------------------ B4 control smoothness
def stage_b4(fixed=None, tag=""):
    surr = Surr(); x0, r0 = ref(); b = ctx().b; alphas = [0, 0.01, 0.02, 0.05, 0.10]; runs = []
    capped = True
    if fixed:   # B4 as published: LCC may not exceed that of the adaptive retrofit of the drawn/existing openings
        xa = dict(x0, **fixed); ra = EV.evaluate(ctx(), xa); lcc_lim = ra["LCC"]
    else:
        lcc_lim = 1.3 * r0["LCC"]
    for s in range(10):
        prob = Prob(surr, ["WLC", "L1"], r0, fixed, lcc_cap=True, lcc_limit=lcc_lim)
        X, F = run_alg("NSGA-II", prob, s, 15000); X = np.unique(X, axis=0)
        sF = surr(X); G = np.column_stack([sF["fglare"] - max(0.05, r0["fglare"]), sF["overheat_h"] - r0["overheat_h"], sF["LCC"] - lcc_lim])
        fe = (G <= 0).all(1); Xf = X[fe] if fe.any() else X; wl = sF["WLC"][fe] if fe.any() else sF["WLC"]; l1 = sF["L1"][fe] if fe.any() else sF["L1"]
        R = phys_many(Xf)  # physics re-simulation of the whole feasible front
        pw = np.array([r["WLC"] for r in R]); pl = np.array([r["L1"] for r in R]); pf = np.array([(constraints(r, r0, lcc_lim) <= 1e-9).all() for r in R])
        rec = dict(seed=s, n_front=len(Xf), surrogate={}, physics={})
        for a in alphas:
            k = np.where(wl <= wl.min() * (1 + a))[0]; k = k[np.lexsort((wl[k], l1[k]))[0]]           # surrogate-order selection, then re-simulated
            rr = R[k]; rec["surrogate"][str(a)] = dict(WLC=rr["WLC"], L1=rr["L1"], L2=rr["L2"], ec=rr["ec_changes"], feasible=bool(pf[k]), x=Xf[k].tolist())
            ok = np.where(pf)[0]
            if len(ok):
                kk = ok[np.where(pw[ok] <= pw[ok].min() * (1 + a))[0]]; kk = kk[np.lexsort((pw[kk], pl[kk]))[0]]
                rr = R[kk]; rec["physics"][str(a)] = dict(WLC=rr["WLC"], L1=rr["L1"], L2=rr["L2"], ec=rr["ec_changes"], feasible=True, x=Xf[kk].tolist())
        rec["front"] = [dict(WLC=float(p), L1=float(q), feasible=bool(f)) for p, q, f in zip(pw, pl, pf)]
        runs.append(rec); print("seed", s, {a: (round(v["WLC"], 1), round(v["L1"], 1), v["ec"]) for a, v in rec["physics"].items()})
    # paired tests alpha=5% vs 0 (physics-checked)
    def col(order, a, k): return np.array([r[order][str(a)][k] for r in runs if str(a) in r[order]])
    tests = {}
    for order in ("surrogate", "physics"):
        for a in (0.01, 0.02, 0.05, 0.10):
            try:
                p = wilcoxon(col(order, a, "L1"), col(order, 0, "L1")).pvalue
            except ValueError:
                p = 1.0
            tests[f"{order}_{a}"] = dict(p_L1=float(p), mean_ec=float(col(order, a, "ec").mean()), mean_ec0=float(col(order, 0, "ec").mean()),
                                         mean_WLC=float(col(order, a, "WLC").mean()), mean_WLC0=float(col(order, 0, "WLC").mean()),
                                         penalty_pct=float(((col(order, a, "WLC") / col(order, 0, "WLC")) - 1).mean() * 100),
                                         max_penalty_pct=float(((col(order, a, "WLC") / col(order, 0, "WLC")) - 1).max() * 100),
                                         ec_reduction_pct=float((1 - col(order, a, "ec").mean() / max(col(order, 0, "ec").mean(), 1e-9)) * 100),
                                         feasible=int(sum(r[order][str(a)]["feasible"] for r in runs if str(a) in r[order])))
    for k in list(tests):
        pass
    ps = [tests[k]["p_L1"] for k in tests]; holm = multipletests(ps, method="holm")[1]
    for k, h in zip(tests, holm): tests[k]["holm_p_L1"] = float(h)
    json.dump(dict(runs=runs, tests=tests, alphas=alphas, fixed=fixed, lcc_cap=capped, lcc_limit=lcc_lim), open(os.path.join(OD, f"b4_results{tag}.json"), "w"), indent=1, default=float)
    for k, v in tests.items(): print(k, {a: round(b_, 3) for a, b_ in v.items()})

def stage_b4ec():
    # Eq. (14): EC glazing and louvres both required (delta_EC = delta_louvre = 1)
    stage_b4(fixed={"ec": 1, "louvre": 1}, tag="_ec")

if __name__ == "__main__":
    for s in STAGES:
        t0 = time.time(); globals()[f"stage_{s}"](); print("stage", s, round(time.time() - t0, 1), "s")
