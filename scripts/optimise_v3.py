"""LCBF-MC closed loop, version 3 (final revision), identical for the three buildings.
v3 changes: (i) 1,200-design dataset with fixed independent partitions 600 training / 200 model selection /
200 conformal calibration / 200 independent test (+ adaptive constraint-boundary designs added to training only);
selected learners are refitted on training + selection and then FROZEN (never refitted on calibration/test data);
one-sided split-conformal margins use the finite-sample quantile k = ceil((n+1)(1-a)); (ii) improved feasibility
classifier (boundary sampling, class weights, isotonic probability calibration on the selection set, threshold from the
selection set) compared with the original classifier; (iii) Eq. (10) revised in fast.py (per-actuator movements);
(iv) the B4 sub-space surrogates use the same 600/200/200/200 scheme.
Stages:
  data   600 LHS designs evaluated with the full evaluator (EnergyPlus-trained correction v2, PV, structure, LCA),
         plus the W1-W3 workflow evaluators (energy-led, no structural coupling, uncorrected thermal model)
  surr   learner comparison on one identical 450/150 partition (GBT, RF, GP, MLP, quadratic ridge response surface),
         90 % prediction intervals, one-sided split-conformal margins, feasibility classifier
  b1     single-objective WLC benchmark, NSGA-II GA DE PSO SA Random (30 seeds, 1e4 surrogate evaluations each),
         DIRECT (deterministic, 1e4 evaluations) and Gurobi (global optimum of the quadratic response-surface problem);
         surrogate-mean ("plain") and uncertainty-aware ("UA") constraint handling; physics re-simulation and physics repair
  b2     four-objective fronts (WLC, LCC, -UDI, overheating), hypervolume and IGD of the re-simulated fronts
  b3     workflows W1-W4 re-assessed by the closed-loop (W4) physics evaluator
  b4     control-smoothness study, Eq. (14)-(15), alpha = 0..10 %, surrogate and physics order
  moo    four-objective NSGA-II + entropy-TOPSIS designs O1 (free) and O2 (EC + louvres), physics re-simulated
  ctrl   hourly EC/louvre records of the B4 incumbents of each algorithm (for the switching heatmaps)
  land   2-D physics landscape around the best verified design (grid, feasibility, local minima)
  eplus  EnergyPlus re-simulation of every reported design with the controller states replayed
Usage: python optimise_v2.py <Harare|Regensburg|Xian> [stage ...]"""
import warnings; warnings.filterwarnings("ignore")
import sys, os, json, time, pickle, math, numpy as np, pandas as pd, multiprocessing as mp
sys.path.insert(0, os.path.dirname(__file__))
from scipy.stats import qmc, kruskal, mannwhitneyu, wilcoxon
from statsmodels.stats.multitest import multipletests
from lcbf_mc import model as M, evaluate as EV, fast, lca, structure as S, stats, OUT
from case_setup import setup

CASE = sys.argv[1] if len(sys.argv) > 1 else "Harare"; STAGES = sys.argv[2:] or ["data", "surr", "b1", "b2", "b3", "b4", "moo", "ctrl", "land"]
OD = os.path.join(OUT, CASE.lower(), "optimisation_v3"); os.makedirs(OD, exist_ok=True)
SEEDS = list(range(30)); BUDGET = 10000; BUDGET_B4 = 5000; NPROC = 4
OUTS = ["WLC", "LCC", "UDI", "overheat_h", "fglare", "upfront", "L1", "E_net", "WLC_nostruct", "LCC_nostruct", "WLC_nogp", "LCC_nogp"]
_CTX = None


def glare_k(case):
    fn = os.path.join(OUT, case.lower(), "radiance", "glare_calibration.json")
    return json.load(open(fn))["k_match"] if os.path.exists(fn) else None


def ctx():
    global _CTX
    if _CTX is None:
        b, epw, cal = setup(CASE)
        k = glare_k(CASE)
        if k is not None: b["glare_k"] = k
        _CTX = EV.Context(b, epw, cal)
        _CTX.load_gp(os.path.join(OUT, CASE.lower(), "correction_v2", "correction_v2.pkl"))
        x0 = M.as_drawn(b); r0 = fast.simulate(b, x0, _CTX.cl, calib=cal, sched=_CTX.sched)
        _CTX.fm0 = S.frame_mass(b, r0["P"], x0, _CTX.frames)
    return _CTX


def names_types():
    b = ctx().b; return [n for n, *_ in M.var_spec(b)], [t for _, _, _, t, _ in M.var_spec(b)]


# ------------------------------------------------------------------ physics evaluator (all workflows from one simulation)
def phys_x(x):
    c = ctx(); b = c.b
    out, r = EV.evaluate(c, x, return_sim=True); out.pop("items", None)
    Qh, Qc, _, _ = EV.corrected(c, x, r)
    fm = S.frame_mass(b, r["P"], x, c.frames)
    ns = lca.evaluate_carbon(b, x, c.cl, r, Qh, Qc, frame=dict(mass_kg=c.fm0))
    ng = lca.evaluate_carbon(b, x, c.cl, r, r["Qh"].sum() / 1000, r["Qc"].sum() / 1000, frame=dict(mass_kg=fm))
    out.update(E_net=out["eui_kwh_m2"] - out["pv_kwh_m2"], WLC_nostruct=ns["WLC"], LCC_nostruct=ns["LCC"], WLC_nogp=ng["WLC"], LCC_nogp=ng["LCC"])
    return {k: (float(v) if np.isscalar(v) else v) for k, v in out.items()}


def phys(v):
    return phys_x(M.vec_to_x(ctx().b, np.asarray(v, float)))


def pmap(fn, items, procs=NPROC):
    ctx()
    with mp.Pool(procs) as pool:
        return pool.map(fn, items, chunksize=max(1, len(items) // (procs * 8)))


def ref():
    fn = os.path.join(OD, "reference.json")
    if not os.path.exists(fn):   # reference designs are unchanged except L1 (Eq. 10 revised): recompute in v3
        pass
    if os.path.exists(fn):
        d = json.load(open(fn)); return d["x0"], d["r0"], d["ra"]
    b = ctx().b; x0 = M.as_drawn(b); r0 = phys_x(x0); xa = dict(x0, ec=1, louvre=1); ra = phys_x(xa)
    r0 = {k: v for k, v in r0.items() if np.isscalar(v)}; ra = {k: v for k, v in ra.items() if np.isscalar(v)}
    json.dump(dict(x0=x0, r0=r0, xa=xa, ra=ra, glare_k=b.get("glare_k", 0.35)), open(fn, "w"), indent=1, default=float)
    return x0, r0, ra


def limits(r0, lcc_limit=None):
    return dict(fglare=max(0.05, r0["fglare"]), overheat_h=r0["overheat_h"], LCC=1.3 * r0["LCC"] if lcc_limit is None else lcc_limit)


def g_of(r, lim, lcc_key="LCC"):
    return np.array([r["fglare"] - lim["fglare"], r["overheat_h"] - lim["overheat_h"] - 1e-9, r[lcc_key] - lim["LCC"]])


def feasible(r, lim, lcc_key="LCC"):
    return bool((g_of(r, lim, lcc_key) <= 1e-9).all())


# ------------------------------------------------------------------ data
N_TR, N_SEL, N_CAL, N_TE = 600, 200, 200, 200; N_ALL = N_TR + N_SEL + N_CAL + N_TE; N_BND = 300


def stage_data():
    b = ctx().b; lo, hi = M.bounds(b); names, _ = names_types()
    V = lo + qmc.LatinHypercube(d=len(lo), seed=5).random(N_ALL) * (hi - lo)
    t0 = time.time(); R = pmap(phys, [v for v in V]); t = time.time() - t0
    df = pd.DataFrame([{k: r[k] for k in r if np.isscalar(r[k])} for r in R]); df[names] = V
    df.to_csv(os.path.join(OD, "dataset_1200.csv"), index=False)
    x0, r0, ra = ref()
    # adaptive constraint-boundary sampling (training only): a provisional classifier on the 600 training designs picks,
    # from 20,000 LHS candidates, the 300 with the most uncertain feasibility (p closest to 0.5, maximin-thinned)
    from sklearn.ensemble import GradientBoostingClassifier
    tr = partition()[0]; lim = limits(r0); yf = np.array([feasible(df.iloc[i].to_dict(), lim) for i in tr]).astype(int)
    t1 = time.time(); nb = 0
    if 0 < yf.sum() < len(yf):
        c = GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=0).fit(V[tr], yf)
        C = lo + qmc.LatinHypercube(d=len(lo), seed=77).random(20000) * (hi - lo); pc = c.predict_proba(C)[:, 1]
        order = np.argsort(np.abs(pc - 0.5))[:3000]; U = (C[order] - lo) / (hi - lo); pick = [0]
        dmin = np.linalg.norm(U - U[0], axis=1)
        while len(pick) < N_BND:
            j = int(np.argmax(dmin)); pick.append(j); dmin = np.minimum(dmin, np.linalg.norm(U - U[j], axis=1))
        VB = C[order[pick]]; RB = pmap(phys, [v for v in VB]); nb = len(VB)
        dfb = pd.DataFrame([{k: r[k] for k in r if np.isscalar(r[k])} for r in RB]); dfb[names] = VB
        dfb.to_csv(os.path.join(OD, "dataset_boundary.csv"), index=False)
    json.dump(dict(t_dataset_s=t, n=N_ALL, t_per_eval_s=t * NPROC / N_ALL, n_boundary=nb, t_boundary_s=time.time() - t1,
                   partition=dict(train=N_TR, selection=N_SEL, calibration=N_CAL, test=N_TE, seed=0)), open(os.path.join(OD, "dataset_meta.json"), "w"), indent=1)
    print("dataset", round(t, 1), "s; boundary", nb, "; r0 WLC", round(r0["WLC"], 1), "fglare", round(r0["fglare"], 3), "oh", round(r0["overheat_h"], 1))


# ------------------------------------------------------------------ surrogates
def quad_feats(U, types):
    """Full quadratic basis on unit-scaled variables (squares of binary variables omitted)."""
    n = U.shape[1]; cols = [U]; idx = []
    for i in range(n):
        for j in range(i, n):
            if i == j and types[i] == "b": continue
            idx.append((i, j)); cols.append((U[:, i] * U[:, j])[:, None])
    return np.hstack(cols), idx


def unit(V):
    lo, hi = M.bounds(ctx().b); return (np.asarray(V, float) - lo) / (hi - lo)


class RS:
    """Quadratic ridge response surface on unit-scaled variables (also the Gurobi reference model)."""
    def __init__(self, alpha=1e-3):
        self.alpha = alpha
    def fit(self, V, y):
        from sklearn.linear_model import Ridge
        _, self.types = names_types(); F, self.idx = quad_feats(unit(V), self.types)
        self.m = Ridge(alpha=self.alpha).fit(F, y); return self
    def predict(self, V):
        return self.m.predict(quad_feats(unit(V), self.types)[0])


def make(kind, d):
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as Ck
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.compose import TransformedTargetRegressor
    if kind == "GBT": return make_pipeline(StandardScaler(), GradientBoostingRegressor(n_estimators=500, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0))
    if kind == "RF": return make_pipeline(StandardScaler(), RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=0, n_jobs=NPROC))
    if kind == "GP": return make_pipeline(StandardScaler(), GaussianProcessRegressor(Ck(1.0) * Matern(length_scale=np.ones(d), nu=2.5) + WhiteKernel(1e-3), normalize_y=True, random_state=0, n_restarts_optimizer=0))
    if kind == "MLP": return TransformedTargetRegressor(make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-3, max_iter=4000, early_stopping=True, random_state=0)), transformer=StandardScaler())
    if kind == "RS": return RS()
    raise ValueError(kind)


def pi90(kind, m, Xtr, ytr, Xte):
    """90 % prediction interval: GP predictive SD, GBT quantile models, RF tree quantiles (others: None)."""
    from sklearn.ensemble import GradientBoostingRegressor
    if kind == "GP":
        sc = m.steps[0][1]; gp = m.steps[1][1]; mu, sd = gp.predict(sc.transform(Xte), return_std=True); return mu - 1.645 * sd, mu + 1.645 * sd
    if kind == "GBT":
        sc = m.steps[0][1]
        q = [GradientBoostingRegressor(loss="quantile", alpha=a, n_estimators=500, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0).fit(sc.transform(Xtr), ytr).predict(sc.transform(Xte)) for a in (0.05, 0.95)]
        return q[0], q[1]
    if kind == "RF":
        sc = m.steps[0][1]; rf = m.steps[1][1]; P = np.array([t.predict(sc.transform(Xte)) for t in rf.estimators_]); return np.quantile(P, 0.05, 0), np.quantile(P, 0.95, 0)
    return None


def load_data(boundary=False):
    names, types = names_types(); df = pd.read_csv(os.path.join(OD, "dataset_1200.csv"))
    if boundary and os.path.exists(os.path.join(OD, "dataset_boundary.csv")):
        db = pd.read_csv(os.path.join(OD, "dataset_boundary.csv")); df = pd.concat([df, db[df.columns]], ignore_index=True)
    return df, names, types


def partition():
    """Fixed independent partition of the 1,200 LHS designs: training, model selection, conformal calibration, test."""
    idx = np.random.default_rng(0).permutation(1200)
    return idx[:600], idx[600:800], idx[800:1000], idx[1000:1200]


def conformal_q(res, alpha=0.10):
    """One-sided split-conformal quantile with finite-sample correction: k-th smallest residual, k = ceil((n+1)(1-alpha))."""
    r = np.sort(np.asarray(res, float)); n = len(r); k = int(math.ceil((n + 1) * (1 - alpha)))
    return float(r[min(k, n) - 1]) if k <= n else float("inf")


def clf_suite(X, yf, tr, sel, te, extra=None, tag=""):
    """Original classifier (GBT, unweighted, threshold 0.5, training designs only) and improved classifier (training +
    boundary designs, balanced class weights, isotonic calibration on the selection set, F1-optimal threshold chosen on
    the selection set). Both are evaluated once on the independent test set."""
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.frozen import FrozenEstimator
    from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, confusion_matrix, roc_curve, precision_recall_curve
    from sklearn.utils.class_weight import compute_sample_weight
    def metrics(p, thr):
        yt = yf[te]; yh = (p >= thr).astype(int); cm = confusion_matrix(yt, yh, labels=[0, 1])
        both = 0 < yt.sum() < len(yt)
        fpr, tpr, _ = roc_curve(yt, p) if both else ([], [], None); pr, rc, _ = precision_recall_curve(yt, p) if both else ([], [], None)
        return dict(AUC=float(roc_auc_score(yt, p)) if both else None, PR_AUC=float(average_precision_score(yt, p)) if both else None,
                    brier=float(brier_score_loss(yt, p)), threshold=float(thr), precision=float(precision_score(yt, yh, zero_division=0)),
                    recall=float(recall_score(yt, yh, zero_division=0)), F1=float(f1_score(yt, yh, zero_division=0)),
                    confusion=dict(TN=int(cm[0, 0]), FP=int(cm[0, 1]), FN=int(cm[1, 0]), TP=int(cm[1, 1])),
                    roc=dict(fpr=list(map(float, fpr)), tpr=list(map(float, tpr))), pr=dict(precision=list(map(float, pr)), recall=list(map(float, rc))),
                    threshold_sweep=[dict(thr=float(t_), precision=float(precision_score(yt, (p >= t_).astype(int), zero_division=0)),
                                          recall=float(recall_score(yt, (p >= t_).astype(int), zero_division=0)),
                                          F1=float(f1_score(yt, (p >= t_).astype(int), zero_division=0)), predicted_feasible=float((p >= t_).mean()))
                                     for t_ in np.round(np.arange(0.1, 0.91, 0.05), 2)])
    out = dict(feasible_share_train=float(yf[tr].mean()), feasible_share_test=float(yf[te].mean()), n_test=len(te))
    if not (0 < yf[tr].sum() < len(tr)): return None, None, 0.5, out
    c0 = GradientBoostingClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=0).fit(X[tr], yf[tr])
    out["original"] = metrics(c0.predict_proba(X[te])[:, 1], 0.5)
    Xa, ya = X[tr], yf[tr]
    if extra is not None and len(extra[0]): Xa, ya = np.vstack([Xa, extra[0]]), np.concatenate([ya, extra[1]])
    c1 = GradientBoostingClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=0).fit(Xa, ya, sample_weight=compute_sample_weight("balanced", ya))
    if 0 < yf[sel].sum() < len(sel):
        cc = CalibratedClassifierCV(FrozenEstimator(c1), method="isotonic").fit(X[sel], yf[sel])
        ps = cc.predict_proba(X[sel])[:, 1]; grid = np.round(np.arange(0.1, 0.91, 0.05), 2)
        thr = float(grid[int(np.argmax([f1_score(yf[sel], (ps >= t_).astype(int), zero_division=0) for t_ in grid]))])
    else:
        cc, thr = c1, 0.5
    out["improved"] = metrics(cc.predict_proba(X[te])[:, 1], thr); out["n_boundary_train"] = int(len(Xa) - len(tr))
    # the classifier used in the optimisation is chosen on the SELECTION set (F1), never on the test set
    f_o = f1_score(yf[sel], (c0.predict_proba(X[sel])[:, 1] >= 0.5).astype(int), zero_division=0)
    f_i = f1_score(yf[sel], (cc.predict_proba(X[sel])[:, 1] >= thr).astype(int), zero_division=0)
    out["selection_F1"] = dict(original=float(f_o), improved=float(f_i)); out["used"] = "improved" if f_i >= f_o else "original"
    if f_i < f_o: cc, thr = c0, 0.5
    print("classifier", tag, {k: (round(out[k]["AUC"] or 0, 3), round(out[k]["F1"], 3)) for k in ("original", "improved")}, "thr", thr, flush=True)
    return c0, cc, thr, out


def fit_select_freeze(X, Y, outs, kinds_main, tr, sel, cal, te, main_outs, Xb=None, Yb=None):
    """Learner selection on the selection set, refit on training (+boundary) + selection, freeze, conformal on the
    calibration set, single evaluation on the independent test set."""
    res, chosen, models, margins, cov, widths = {}, {}, {}, {}, {}, {}
    ck_tag = f"{len(X)}_{0 if Xb is None else len(Xb)}_{X.shape[1]}"
    for o in outs:
        ck = os.path.join(OD, "ckpt", f"surr_{ck_tag}_{o}.pkl")   # per-output checkpoint (worker restarts)
        if os.path.exists(ck):
            res[o], chosen[o], models[o], margins[o], cov[o], widths[o] = pickle.load(open(ck, "rb")); continue
        y = Y[o]; res[o] = {}; kinds = kinds_main if o in main_outs else ["GBT", "RS"]
        Xt, yt = X[tr], y[tr]
        if Xb is not None: Xt, yt = np.vstack([Xt, Xb]), np.concatenate([yt, Yb[o]])
        for kind in kinds:
            t0 = time.time(); m = make(kind, X.shape[1]).fit(Xt, yt); tf = time.time() - t0
            p = m.predict(X[sel]); sst = np.sum((y[sel] - y[sel].mean()) ** 2)
            res[o][kind] = dict(R2_sel=float(1 - np.sum((p - y[sel]) ** 2) / sst) if sst > 0 else float("nan"),
                                RMSE_sel=float(np.sqrt(np.mean((p - y[sel]) ** 2))), t_fit_s=tf)
        ok = {k: v for k, v in res[o].items() if v["R2_sel"] == v["R2_sel"]}; best = min(ok, key=lambda k: ok[k]["RMSE_sel"]) if ok else "GBT"
        chosen[o] = best
        Xf, yff = np.vstack([Xt, X[sel]]), np.concatenate([yt, y[sel]])
        t0 = time.time(); m = make(best, X.shape[1]).fit(Xf, yff); tf = time.time() - t0; models[o] = m      # frozen from here on
        rc = y[cal] - m.predict(X[cal]); q = max(conformal_q(rc, 0.10), 0.0); margins[o] = q
        t0 = time.time(); pt = m.predict(X[te]); tp = (time.time() - t0) / len(te); g = stats.gof(pt, y[te]); sst = np.sum((y[te] - y[te].mean()) ** 2)
        res[o]["test"] = dict(learner=best, R2=float(1 - np.sum((pt - y[te]) ** 2) / sst) if sst > 0 else float("nan"), RMSE=g["RMSE"], MAE=g["MAE"],
                              CVRMSE=g["CVRMSE"], NMBE=g.get("NMBE"), t_fit_final_s=tf, t_pred_s=tp)
        cov[o] = float((y[te] <= pt + q).mean())                     # one-sided upper-bound coverage (target 0.90)
        rc2 = np.abs(rc); q2 = conformal_q(rc2, 0.10); widths[o] = dict(two_sided_width=float(2 * q2), two_sided_coverage=float((np.abs(y[te] - pt) <= q2).mean()),
                                                                         one_sided_margin=float(q))
        os.makedirs(os.path.dirname(ck), exist_ok=True); pickle.dump((res[o], chosen[o], models[o], margins[o], cov[o], widths[o]), open(ck + ".tmp", "wb")); os.replace(ck + ".tmp", ck)
    return res, chosen, models, margins, cov, widths


def stage_surr():
    df, names, types = load_data(); X = df[names].values; tr, sel, cal, te = partition(); x0, r0, ra = ref(); lim = limits(r0)
    dfb = pd.read_csv(os.path.join(OD, "dataset_boundary.csv")) if os.path.exists(os.path.join(OD, "dataset_boundary.csv")) else None
    Xb = dfb[names].values if dfb is not None else None; Yb = {o: dfb[o].values for o in OUTS} if dfb is not None else None
    Y = {o: df[o].values for o in OUTS}
    main = ("WLC", "LCC", "UDI", "overheat_h", "fglare", "L1", "upfront")
    res, chosen, models, margins, cov, widths = fit_select_freeze(X, Y, OUTS, ["GBT", "RF", "GP", "MLP", "RS"], tr, sel, cal, te, main, Xb, Yb)
    # marginal / joint coverage and violation rates of the UA constraints on the independent test set
    cons = ["fglare", "overheat_h", "LCC"]; P = {o: models[o].predict(X[te]) for o in cons}
    gtrue = np.column_stack([Y["fglare"][te] - lim["fglare"], Y["overheat_h"][te] - lim["overheat_h"], Y["LCC"][te] - lim["LCC"]])
    gua = np.column_stack([P["fglare"] + margins["fglare"] - lim["fglare"], P["overheat_h"] + margins["overheat_h"] - lim["overheat_h"], P["LCC"] + margins["LCC"] - lim["LCC"]])
    gpl = np.column_stack([P["fglare"] - lim["fglare"], P["overheat_h"] - lim["overheat_h"], P["LCC"] - lim["LCC"]])
    yf = np.array([feasible(df.iloc[i].to_dict(), lim) for i in range(len(df))]).astype(int)
    yfb = np.array([feasible(dfb.iloc[i].to_dict(), lim) for i in range(len(dfb))]).astype(int) if dfb is not None else None
    c0, cc, thr, cinfo = clf_suite(X, yf, tr, sel, te, (Xb, yfb) if dfb is not None else None, "B1")
    pte = cc.predict_proba(X[te])[:, 1] if cc is not None else np.ones(len(te))
    ua_ok = (gua <= 0).all(1) & (pte >= thr); pl_ok = (gpl <= 0).all(1); true_ok = (gtrue <= 0).all(1)
    feas_cov = dict(marginal_coverage={c: float((Y[c][te] <= P[c] + margins[c]).mean()) for c in cons},
                    joint_coverage=float(np.all([Y[c][te] <= P[c] + margins[c] for c in cons], axis=0).mean()),
                    UA_predicted_feasible=int(ua_ok.sum()), UA_violation_rate=float((ua_ok & ~true_ok).sum() / max(ua_ok.sum(), 1)),
                    UA_missed_feasible_rate=float((~ua_ok & true_ok).sum() / max(true_ok.sum(), 1)),
                    plain_predicted_feasible=int(pl_ok.sum()), plain_violation_rate=float((pl_ok & ~true_ok).sum() / max(pl_ok.sum(), 1)),
                    true_feasible=int(true_ok.sum()))
    lc = {}
    for ntr in (150, 300, 450, 600):
        m = make(chosen["WLC"], X.shape[1]).fit(X[tr[:ntr]], Y["WLC"][tr[:ntr]]); lc[ntr] = stats.gof(m.predict(X[te]), Y["WLC"][te])["CVRMSE"]
    rs = {o: RS().fit(np.vstack([X[tr], X[sel]]), np.concatenate([Y[o][tr], Y[o][sel]])) for o in ("WLC", "LCC", "fglare", "overheat_h", "L1")}
    pickle.dump(dict(models=models, sel=chosen, margins=margins, clf=cc, clf_thr=thr, clf_original=c0, rs=rs, names=names), open(os.path.join(OD, "surrogates.pkl"), "wb"))
    json.dump(dict(learners=res, selected=chosen, margins90=margins, one_sided_coverage_test=cov, interval_widths=widths, feasibility_coverage=feas_cov,
                   classifier=cinfo, learning_curve_WLC_CVRMSE=lc, partition=dict(train=len(tr), selection=len(sel), calibration=len(cal), test=len(te),
                   boundary_train=0 if dfb is None else len(dfb), seed=0), feasible_share=float(yf.mean())),
              open(os.path.join(OD, "surrogate_results.json"), "w"), indent=1, default=float)
    for o in main: print(o, chosen[o], round(res[o]["test"]["R2"], 3), "cov", round(cov[o], 3), "margin", round(margins[o], 3))
    print("feasibility", {k: v for k, v in feas_cov.items()})


class Surr:
    def __init__(self):
        self.d = pickle.load(open(os.path.join(OD, "surrogates.pkl"), "rb"))
    def __call__(self, V, outs=None):
        V = np.atleast_2d(V); return {o: self.d["models"][o].predict(V) for o in (outs or OUTS)}
    def pfeas(self, V, key="clf"):
        if key not in self.d: self._add_clf(key)
        c = self.d[key]; return c.predict_proba(np.atleast_2d(V))[:, 1] if c is not None else np.ones(len(np.atleast_2d(V)))
    def _add_clf(self, key):
        """Feasibility classifier for the adaptive-retrofit constraint set of Eq. (13) (LCC cap = LCC of D0_ECL), with the
        same partition, boundary designs, class weighting and calibration as the B1 classifier."""
        df, names, _ = load_data(); X = df[names].values; x0, r0, ra = ref(); lim = limits(r0, ra["LCC"]); tr, sel, cal, te = partition()
        yf = np.array([feasible(df.iloc[i].to_dict(), lim) for i in range(len(df))]).astype(int)
        fb = os.path.join(OD, "dataset_boundary.csv"); extra = None
        if os.path.exists(fb):
            db = pd.read_csv(fb); extra = (db[names].values, np.array([feasible(db.iloc[i].to_dict(), lim) for i in range(len(db))]).astype(int))
        c0, cc, thr, info = clf_suite(X, yf, tr, sel, te, extra, key)
        self.d[key] = cc; self.d[key + "_thr"] = thr; self.d[key + "_info"] = info
        pickle.dump(self.d, open(os.path.join(OD, "surrogates.pkl"), "wb"))
        json.dump(info, open(os.path.join(OD, f"classifier_{key}.json"), "w"), indent=1, default=float)


class SurrB4(Surr):
    """Surrogates for the adaptive-retrofit sub-space of Eq. (13) (EC = louvre = 1, openings not below the drawing).
    In that sub-space the WLC and L1 differences between designs are of the order of the global surrogate error, so a
    dedicated set of 400 Latin-hypercube designs is simulated with full physics, learners are selected on a 300/100
    split, conformal margins are taken from the 100 test designs and the classifier is trained on the labels of (13)."""
    def __init__(self):
        fn = os.path.join(OD, "surrogates_b4.pkl")
        if not os.path.exists(fn): build_surr_b4()
        self.d = pickle.load(open(fn, "rb"))


def build_surr_b4(n=1200):
    b = ctx().b; names, types = names_types(); lo, hi = M.bounds(b); lo = lo.copy()
    if b.get("wwr_vars"):
        for k, v in (("wwr_n", b["wwr"]["N"]), ("wwr_e", b["wwr"]["E"])): lo[names.index(k)] = v
    V = lo + qmc.LatinHypercube(d=len(lo), seed=44).random(n) * (hi - lo)
    for k, v in B4_FIXED.items(): V[:, names.index(k)] = v
    t0 = time.time(); R = pmap(phys, [v for v in V]); t = time.time() - t0
    df = pd.DataFrame([{k: r[k] for k in r if np.isscalar(r[k])} for r in R]); df[names] = V
    df.to_csv(os.path.join(OD, "dataset_b4_1200.csv"), index=False)
    x0, r0, ra = ref(); lim = limits(r0, ra["LCC"]); X = df[names].values; tr, sel, cal, te = partition()
    outs = ["WLC", "LCC", "UDI", "overheat_h", "fglare", "upfront", "L1"]; Y = {o: df[o].values for o in outs}
    res, chosen, models, margins, cov, widths = fit_select_freeze(X, Y, outs, ["GBT", "RF", "GP", "RS"], tr, sel, cal, te, outs)
    yf = np.array([feasible(df.iloc[i].to_dict(), lim) for i in range(n)]).astype(int)
    c0, cc, thr, cinfo = clf_suite(X, yf, tr, sel, te, None, "B4")
    rs = {o: RS().fit(np.vstack([X[tr], X[sel]]), np.concatenate([Y[o][tr], Y[o][sel]])) for o in ("WLC", "LCC", "fglare", "overheat_h", "L1")}
    pickle.dump(dict(models=models, sel=chosen, margins=margins, clf=cc, clf_thr=thr, clf_b4=cc, clf_b4_thr=thr, rs=rs, names=names), open(os.path.join(OD, "surrogates_b4.pkl"), "wb"))
    json.dump(dict(n=n, partition=dict(train=600, selection=200, calibration=200, test=200, seed=0), seed_lhs=44, t_dataset_s=t, learners=res, selected=chosen,
                   margins90=margins, one_sided_coverage_test=cov, interval_widths=widths, classifier=cinfo,
                   WLC_range=[float(df.WLC.min()), float(df.WLC.max())], L1_range=[float(df.L1.min()), float(df.L1.max())]),
              open(os.path.join(OD, "surrogate_b4_results.json"), "w"), indent=1, default=float)
    print("surr_b4", {o: (chosen[o], round(res[o]["test"]["R2"], 3), round(cov[o], 2)) for o in outs}, flush=True)


# ------------------------------------------------------------------ problem definition shared by every algorithm
class Spec:
    """Objective/constraint evaluation on the surrogate: mode 'plain' (mean) or 'UA' (one-sided conformal margins + classifier)."""
    def __init__(self, surr, r0, obj="WLC", mode="UA", fixed=None, lcc_limit=None, lb=None, lcc_key="LCC"):
        b = ctx().b; self.lo, self.hi = M.bounds(b); self.names, self.types = names_types()
        if lb:
            for n, v in lb.items(): self.lo[self.names.index(n)] = v
        self.surr, self.r0, self.obj, self.mode, self.fixed = surr, r0, obj, mode, fixed or {}
        self.lim = limits(r0, lcc_limit); self.lcc_key = lcc_key; self.nev = 0
        self.clf_key = "clf" if (lcc_limit is None or abs(lcc_limit - 1.3 * r0["LCC"]) <= 1e-9 * abs(r0["LCC"])) else "clf_b4"   # classifier trained on the labels of the active constraint set
        self.scale = np.array([0.05, max(r0["overheat_h"], 10.0), abs(r0["LCC"])])
    def clean(self, V):
        V = np.array(np.atleast_2d(V), float); V = np.clip(V, self.lo, self.hi)
        for j, t in enumerate(self.types):
            if t == "b": V[:, j] = np.round(V[:, j])
        for n, v in self.fixed.items(): V[:, self.names.index(n)] = v
        return V
    def eval(self, V, objs=None):
        V = self.clean(V); self.nev += len(V); objs = objs or [self.obj]
        s = self.surr(V, list(dict.fromkeys(objs + ["fglare", "overheat_h", self.lcc_key])))
        mg = self.surr.d["margins"] if self.mode == "UA" else {}
        G = np.column_stack([s["fglare"] + mg.get("fglare", 0) - self.lim["fglare"], s["overheat_h"] + mg.get("overheat_h", 0) - self.lim["overheat_h"],
                             s[self.lcc_key] + mg.get(self.lcc_key, 0) - self.lim["LCC"]])
        if self.mode == "UA":
            G = np.column_stack([G, self.surr.d.get(self.clf_key + "_thr", 0.5) - self.surr.pfeas(V, self.clf_key)])
        F = np.column_stack([-s[o] if o == "UDI" else s[o] for o in objs])
        return V, F, G
    def penalised(self, F, G):
        viol = np.clip(G[:, :3], 0, None) / self.scale
        if G.shape[1] > 3: viol = np.column_stack([viol, np.clip(G[:, 3:], 0, None) * 2])
        return F[:, 0] + 10 * abs(self.r0[self.obj] if self.obj in self.r0 else 1.0) * viol.sum(1)


from pymoo.core.problem import Problem
from pymoo.core.callback import Callback


class PProb(Problem):
    def __init__(self, spec, objs=None, penal=False, weights=None, norm=None):
        self.spec, self.objs, self.penal, self.w, self.norm = spec, objs or [spec.obj], penal, weights, norm
        nc = 0 if penal else (4 if spec.mode == "UA" else 3)
        super().__init__(n_var=len(spec.lo), n_obj=1 if (penal or weights is not None) else len(self.objs), n_ieq_constr=nc, xl=spec.lo, xu=spec.hi)
    def _evaluate(self, X, out, *a, **k):
        V, F, G = self.spec.eval(X, self.objs)
        if self.w is not None:
            F = ((F - self.norm[0]) / (self.norm[1] - self.norm[0]) * self.w).sum(1)[:, None]
        if self.penal:
            out["F"] = self.spec.penalised(F, G)[:, None]
        else:
            out["F"] = F; out["G"] = G


class Hist(Callback):
    def __init__(self, spec):
        super().__init__(); self.h = []; self.spec = spec
    def notify(self, algorithm):
        pop = algorithm.pop; F = pop.get("F"); G = pop.get("G")
        pen = self.spec.penalised(F, G) if (G is not None and G.size and G.shape[1] > 0) else F[:, 0]
        best = float(pen.min()); self.h.append((int(algorithm.evaluator.n_eval), min(best, self.h[-1][1]) if self.h else best))


def pymoo_alg(name, n_obj=1):
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.algorithms.soo.nonconvex.ga import GA
    from pymoo.algorithms.soo.nonconvex.de import DE
    from pymoo.algorithms.soo.nonconvex.pso import PSO
    return {"NSGA-II": lambda: NSGA2(pop_size=100), "GA": lambda: GA(pop_size=100, eliminate_duplicates=True),
            "DE": lambda: DE(pop_size=50, variant="DE/rand/1/bin", CR=0.9), "PSO": lambda: PSO(pop_size=100, w=0.8, c1=0.5, c2=0.5, adaptive=False)}[name]()

ALG_SETTINGS = {"NSGA-II": "pop 100, SBX (eta 15, p 0.9), PM (eta 20), constrained domination", "GA": "pop 100, SBX + PM, static penalty",
                "DE": "pop 50, DE/rand/1/bin, CR 0.9, dithered F, static penalty", "PSO": "swarm 100, w 0.8, c1 = c2 = 0.5, static penalty",
                "SA": "very fast simulated annealing (Cauchy-type generator, T_k = T0 exp(-c k^(1/D))), chain 100, static penalty",
                "Random": "uniform sampling, best feasible", "DIRECT": "scipy.optimize.direct, locally biased, binaries rounded, static penalty",
                "Gurobi": "MIQCP on quadratic ridge response surfaces, NonConvex = 2, MIPGap 1e-6"}


def run_pymoo(name, spec, seed, budget, objs=None, weights=None, norm=None):
    from pymoo.optimize import minimize
    penal = name != "NSGA-II"
    prob = PProb(spec, objs, penal=penal, weights=weights, norm=norm); alg = pymoo_alg(name); cb = Hist(spec) if (weights is None and objs is None) else None
    popn = 50 if name == "DE" else 100
    res = minimize(prob, alg, ("n_evals", budget), seed=seed, verbose=False, **({"callback": cb} if cb else {}))
    pop = res.pop; X = spec.clean(pop.get("X")); _, F, G = spec.eval(X, objs or [spec.obj]); spec.nev -= len(X)
    return X, F, G, (cb.h if cb else None)


def run_sa(spec, seeds, budget, objs=None, weights=None, norm=None, chain=100):
    """Very fast simulated annealing, one chain per (seed, weight), all chains advanced together (independent RNG per chain)."""
    n = len(seeds); D = len(spec.lo); rngs = [np.random.default_rng(1000 + s) for s in seeds]; span = spec.hi - spec.lo
    def energy(V):
        _, F, G = spec.eval(V, objs or [spec.obj])
        if weights is not None:
            F = (((F - norm[0]) / (norm[1] - norm[0])) * weights).sum(1)[:, None]
        return spec.penalised(F, G)
    X = spec.clean(np.array([spec.lo + r.random(D) * span for r in rngs])); E = energy(X); best = X.copy(); Eb = E.copy()
    T0, c = 1.0, 1.0; k = 0; nev = n; hist = [[(1, float(e))] for e in Eb]
    Escale = np.abs(Eb).mean() * 0.01 + 1e-9
    while nev // n < budget:
        T = T0 * math.exp(-c * (k // chain) ** (1.0 / D)); k += 1
        U = np.array([r.random(D) for r in rngs]); y = np.sign(U - 0.5) * T * ((1 + 1 / max(T, 1e-12)) ** np.abs(2 * U - 1) - 1)
        Xn = spec.clean(X + y * span); En = energy(Xn); nev += n
        acc = (En < E) | (np.array([r.random() for r in rngs]) < np.exp(-(En - E) / (Escale * max(T, 1e-12))))
        X[acc] = Xn[acc]; E[acc] = En[acc]
        imp = E < Eb; best[imp] = X[imp]; Eb[imp] = E[imp]
        if k % 100 == 0:
            for i in range(n): hist[i].append((k + 1, float(Eb[i])))
    return best, Eb, hist


def run_random(spec, seed, budget, objs=None):
    V = spec.clean(spec.lo + np.random.default_rng(seed).random((budget, len(spec.lo))) * (spec.hi - spec.lo)); _, F, G = spec.eval(V, objs or [spec.obj])
    pen = spec.penalised(F, G); h = np.minimum.accumulate(pen); hist = [(i + 1, float(h[i])) for i in range(99, budget, 100)]
    return V, F, G, pen, hist


def run_direct(spec, budget):
    from scipy.optimize import direct
    trace = []
    def f(u):
        V, F, G = spec.eval(u[None, :]); p = float(spec.penalised(F, G)[0]); trace.append(p); return p
    r = direct(f, list(zip(spec.lo, spec.hi)), maxfun=budget, locally_biased=True, len_tol=1e-6)
    h = np.minimum.accumulate(trace); return spec.clean(r.x[None, :])[0], float(r.fun), [(i + 1, float(h[i])) for i in range(99, len(h), 100)], r.nfev


def run_gurobi(spec, rs, objective="WLC", tlim=300):
    """Global optimum of the response-surface problem: min RS_obj(u) s.t. RS constraints, u in [0,1]^d (binaries integral)."""
    import gurobipy as gp
    from gurobipy import GRB
    names, types = spec.names, spec.types; lo0, hi0 = M.bounds(ctx().b)
    m = gp.Model(); m.Params.OutputFlag = 0; m.Params.NonConvex = 2; m.Params.MIPGap = 1e-6; m.Params.TimeLimit = tlim
    u = []
    for j, (n, t) in enumerate(zip(names, types)):
        l = (spec.lo[j] - lo0[j]) / (hi0[j] - lo0[j]); h = (spec.hi[j] - lo0[j]) / (hi0[j] - lo0[j])
        if n in spec.fixed: l = h = (spec.fixed[n] - lo0[j]) / (hi0[j] - lo0[j])
        u.append(m.addVar(lb=l, ub=h, vtype=GRB.BINARY if t == "b" else GRB.CONTINUOUS, name=n))
    def expr(model):
        rr = model.m; e = gp.QuadExpr(rr.intercept_); d = len(u)
        for j in range(d): e += rr.coef_[j] * u[j]
        for k, (i, j) in enumerate(model.idx): e += rr.coef_[d + k] * u[i] * u[j]
        return e
    if "g1" in names and "g2" in names:
        i1, i2 = names.index("g1"), names.index("g2")
        m.addConstr(lo0[i2] + u[i2] * (hi0[i2] - lo0[i2]) >= lo0[i1] + u[i1] * (hi0[i1] - lo0[i1]) + 50)
    mg = spec.surr.d["margins"] if spec.mode == "UA" else {}
    m.addQConstr(expr(rs["fglare"]) + mg.get("fglare", 0) <= spec.lim["fglare"]); m.addQConstr(expr(rs["overheat_h"]) + mg.get("overheat_h", 0) <= spec.lim["overheat_h"])
    m.addQConstr(expr(rs["LCC"]) + mg.get("LCC", 0) <= spec.lim["LCC"])
    m.setObjective(expr(rs[objective]), GRB.MINIMIZE); t0 = time.time(); m.optimize()
    st = {GRB.OPTIMAL: "optimal", GRB.TIME_LIMIT: "time_limit", GRB.INFEASIBLE: "infeasible"}.get(m.Status, str(m.Status))
    if m.SolCount == 0: return None, dict(status=st, time_s=time.time() - t0)
    U = np.array([v.X for v in u]); V = spec.clean(lo0 + U * (hi0 - lo0))[0]
    return V, dict(status=st, obj_rs=m.ObjVal, bound=m.ObjBound, gap=m.MIPGap, time_s=time.time() - t0, nodes=m.NodeCount)


# ------------------------------------------------------------------ physics repair of incumbents that violate a constraint after re-simulation
def repair(args):
    v, r, lim, lcc_key, fixed, lb, budget = args
    spec = Spec(None, {"WLC": 1, "overheat_h": 1, "LCC": 1, "fglare": 0.0}, fixed=fixed, lb=lb); names = spec.names
    scale = np.array([0.05, max(lim["overheat_h"], 10.0), abs(lim["LCC"])])
    def viol(rr): return float((np.clip(g_of(rr, lim, lcc_key), 0, None) / scale).sum())
    cur, rc, vc = spec.clean(v)[0], r, viol(r); step = 0.25; nev = 0; free = [j for j, n in enumerate(names) if n not in (fixed or {})]
    while vc > 0 and nev < budget and step > 0.02:
        best = None
        for j in free:
            for sgn in (-1, 1):
                if nev >= budget: break
                cand = cur.copy(); cand[j] = cand[j] + sgn * step * (spec.hi[j] - spec.lo[j]) if spec.types[j] == "r" else 1 - cand[j]
                cand = spec.clean(cand)[0]
                if np.allclose(cand, cur): continue
                rr = phys(cand); nev += 1; vv = viol(rr)
                if best is None or (vv, rr["WLC"]) < (best[2], best[1]["WLC"]): best = (cand, rr, vv)
                if spec.types[j] == "b": break
        if best is not None and best[2] < vc: cur, rc, vc = best
        else: step /= 2
    return dict(v=cur.tolist(), r={k: rc[k] for k in ("WLC", "LCC", "fglare", "overheat_h", "UDI", "L1", "ec_changes")}, feasible=vc <= 1e-12, physics_evals=nev)


def a12(a, b):
    a, b = np.asarray(a), np.asarray(b); return float(((a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (len(a) * len(b)))


def compact(r):
    return {k: r[k] for k in ("WLC", "LCC", "UDI", "fglare", "overheat_h", "L1", "L2", "L1_agg", "L2_agg", "louvre_moves", "ec_magnitude", "ec_changes", "upfront", "E_net", "WLC_whole", "WLC_increment", "B6") if k in r}


# ------------------------------------------------------------------ B1
def stage_b1():
    surr = Surr(); x0, r0, ra = ref(); lim = limits(r0); out = {"settings": ALG_SETTINGS, "budget": BUDGET, "seeds": SEEDS, "limits": lim, "ref": compact(r0)}
    for mode in ("UA", "plain"):
        algs = ("NSGA-II", "GA", "DE", "PSO", "SA", "Random") if mode == "UA" else ("NSGA-II",)
        runs = {a: [] for a in algs}; hists = {a: [] for a in algs}; inc = []
        for a in algs:
            t0 = time.time()
            if a == "SA":
                spec = Spec(surr, r0, mode=mode); best, Eb, hist = run_sa(spec, SEEDS, BUDGET)
                for i, s in enumerate(SEEDS): runs[a].append(dict(seed=s, v=best[i].tolist(), surr_pen=float(Eb[i]))); hists[a].append(hist[i])
                tt = (time.time() - t0) / len(SEEDS)
                for q in runs[a]: q["time_s"] = tt
            else:
                for s in SEEDS:
                    spec = Spec(surr, r0, mode=mode); t1 = time.time()
                    if a == "Random":
                        V, F, G, pen, h = run_random(spec, s, BUDGET); k = int(np.argmin(pen))
                    else:
                        V, F, G, h = run_pymoo(a, spec, s, BUDGET); pen = spec.penalised(F, G); k = int(np.argmin(pen))
                    runs[a].append(dict(seed=s, v=V[k].tolist(), surr_pen=float(pen[k]), surr_WLC=float(F[k, 0]), time_s=time.time() - t1, n_eval=spec.nev)); hists[a].append(h)
            print(mode, a, round(time.time() - t0, 1), "s", flush=True)
        if mode == "UA":
            spec = Spec(surr, r0, mode=mode); t0 = time.time(); vd, fd, hd, nf = run_direct(spec, BUDGET)
            runs["DIRECT"] = [dict(seed=None, v=vd.tolist(), surr_pen=fd, time_s=time.time() - t0, n_eval=nf)]; hists["DIRECT"] = [hd]
            for gm in ("UA", "plain"):
                spec = Spec(surr, r0, mode=gm); vg, info = run_gurobi(spec, spec.surr.d["rs"])
                runs[f"Gurobi_{gm}"] = [dict(seed=None, v=(vg.tolist() if vg is not None else None), **info)]
        # physics re-simulation of every incumbent
        items = [(a, i) for a in runs for i, q in enumerate(runs[a]) if q["v"] is not None]
        R = pmap(phys, [np.array(runs[a][i]["v"]) for a, i in items])
        for (a, i), r in zip(items, R):
            runs[a][i]["phys"] = compact(r); runs[a][i]["feasible"] = feasible(r, lim)
        # physics repair of infeasible incumbents (<= 40 physics evaluations each)
        rep = [(a, i) for a, i in items if not runs[a][i]["feasible"]]
        if rep:
            RR = pmap(repair, [(np.array(runs[a][i]["v"]), runs[a][i]["phys"], lim, "LCC", None, None, 40) for a, i in rep])
            for (a, i), rr in zip(rep, RR): runs[a][i]["repaired"] = rr
        for a in runs:
            for q in runs[a]:
                if "phys" not in q: continue
                q["final_WLC"] = q["phys"]["WLC"] if q["feasible"] else (q["repaired"]["r"]["WLC"] if q.get("repaired", {}).get("feasible") else None)
        summ = {}
        for a in runs:
            Q = [q for q in runs[a] if "phys" in q]; w = [q["phys"]["WLC"] for q in Q]; fw = [q["final_WLC"] for q in Q if q["final_WLC"] is not None]
            summ[a] = dict(n=len(Q), feasible_after_resim=int(sum(q["feasible"] for q in Q)), feasible_after_repair=len(fw),
                           WLC_mean=float(np.mean(w)), WLC_sd=float(np.std(w, ddof=1)) if len(w) > 1 else 0.0, WLC_min=float(np.min(w)), WLC_max=float(np.max(w)),
                           final_WLC_mean=float(np.mean(fw)) if fw else None, final_WLC_sd=float(np.std(fw, ddof=1)) if len(fw) > 1 else 0.0,
                           final_WLC_min=float(np.min(fw)) if fw else None, time_s=float(np.mean([q["time_s"] for q in Q if "time_s" in q])) if any("time_s" in q for q in Q) else None,
                           repair_evals_mean=float(np.mean([q["repaired"]["physics_evals"] for q in Q if "repaired" in q])) if any("repaired" in q for q in Q) else 0.0)
        if mode == "UA":
            stoch = [a for a in algs]; base = [q["final_WLC"] if q["final_WLC"] is not None else q["phys"]["WLC"] for q in runs["NSGA-II"]]
            col = {a: [q["final_WLC"] if q["final_WLC"] is not None else q["phys"]["WLC"] for q in runs[a]] for a in stoch}
            kw = kruskal(*[col[a] for a in stoch]); others = [a for a in stoch if a != "NSGA-II"]
            ps = [mannwhitneyu(base, col[a], alternative="two-sided").pvalue for a in others]; holm = multipletests(ps, method="holm")[1]
            for a, p, h in zip(others, ps, holm): summ[a].update(p=float(p), holm_p=float(h), A12_vs_NSGA=a12(base, col[a]))
            out["kruskal_p"] = float(kw.pvalue)
        out[mode] = dict(runs=runs, summary=summ, hist={a: h for a, h in hists.items()})
        for a in summ: print(mode, a, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in summ[a].items()}, flush=True)
    json.dump(out, open(os.path.join(OD, "b1_results.json"), "w"), indent=0, default=float)


# ------------------------------------------------------------------ B2 (four objectives)
OBJ4 = ["WLC", "LCC", "UDI", "overheat_h"]


def hv_norm(F, ideal, nadir):
    from pymoo.indicators.hv import HV
    if len(F) == 0: return 0.0
    Fn = (F - ideal) / (nadir - ideal); Fn = Fn[(Fn <= 1.0).all(1)]
    return float(HV(ref_point=np.full(F.shape[1], 1.1))(Fn)) / 1.1 ** F.shape[1] if len(Fn) else 0.0


def nondom(F):
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
    return NonDominatedSorting().do(F, only_non_dominated_front=True) if len(F) else np.array([], int)


def stage_b2():
    surr = Surr(); x0, r0, ra = ref(); lim = limits(r0); df, names, _ = load_data()
    norm = np.array([[df[o].min() if o != "UDI" else -df[o].max() for o in OBJ4], [df[o].max() if o != "UDI" else -df[o].min() for o in OBJ4]])
    W = np.random.default_rng(99).dirichlet(np.ones(4), 10); algs = ["NSGA-II", "GA", "DE", "PSO", "SA", "Random"]; fronts = {a: [] for a in algs}
    for a in algs:
        t0 = time.time()
        if a == "SA":
            spec = Spec(surr, r0); allb = []
            for k, w in enumerate(W):
                best, Eb, _ = run_sa(spec, SEEDS, BUDGET // len(W), objs=OBJ4, weights=w, norm=norm); allb.append(best)
            for i, s in enumerate(SEEDS): fronts[a].append(np.array([allb[k][i] for k in range(len(W))]))
        else:
            for s in SEEDS:
                spec = Spec(surr, r0)
                if a == "NSGA-II":
                    V, F, G, _ = run_pymoo(a, spec, s, BUDGET, objs=OBJ4); ok = (G <= 0).all(1); V, F = V[ok], F[ok]; V = V[nondom(F)] if len(F) else V
                elif a == "Random":
                    V, F, G, _, _ = run_random(spec, s, BUDGET, objs=OBJ4); ok = (G <= 0).all(1); V, F = V[ok], F[ok]; V = V[nondom(F)] if len(F) else V
                else:
                    sol = []
                    for w in W:
                        Vw, Fw, Gw, _ = run_pymoo(a, spec, s, BUDGET // len(W), objs=OBJ4, weights=w, norm=norm)
                        sc = spec.penalised((((Fw - norm[0]) / (norm[1] - norm[0])) * w).sum(1)[:, None], Gw); sol.append(Vw[int(np.argmin(sc))])
                    V = np.array(sol)
                V = np.unique(V, axis=0)
                if len(V) > 20:   # 20 representatives spread along WLC
                    o = np.argsort(surr(V, ["WLC"])["WLC"]); V = V[o[np.linspace(0, len(V) - 1, 20).round().astype(int)]]
                fronts[a].append(V)
        print("b2", a, round(time.time() - t0, 1), "s", flush=True)
    items = [(a, i, j) for a in algs for i in range(len(SEEDS)) for j in range(len(fronts[a][i]))]
    R = pmap(phys, [fronts[a][i][j] for a, i, j in items]); PF = {}
    for (a, i, j), r in zip(items, R):
        PF.setdefault((a, i), []).append(([r["WLC"], r["LCC"], -r["UDI"], r["overheat_h"]], feasible(r, lim)))
    allF = np.array([f for v in PF.values() for f, ok in v if ok]); ideal, nadir = allF.min(0), allF.max(0); ref_front = allF[nondom(allF)]
    from pymoo.indicators.igd import IGD
    igd = IGD((ref_front - ideal) / (nadir - ideal)); res = {a: dict(HV=[], IGD=[], n_feasible=[], n=[]) for a in algs}
    for a in algs:
        for i in range(len(SEEDS)):
            v = PF.get((a, i), []); F = np.array([f for f, ok in v if ok])
            res[a]["n"].append(len(v)); res[a]["n_feasible"].append(len(F))
            res[a]["HV"].append(hv_norm(F, ideal, nadir) if len(F) else 0.0); res[a]["IGD"].append(float(igd((F - ideal) / (nadir - ideal))) if len(F) else None)
    summ = {}
    for a in algs:
        hv = np.array(res[a]["HV"]); ig = np.array([q for q in res[a]["IGD"] if q is not None])
        summ[a] = dict(HV_mean=float(hv.mean()), HV_sd=float(hv.std(ddof=1)), IGD_mean=float(ig.mean()) if len(ig) else None, IGD_sd=float(ig.std(ddof=1)) if len(ig) > 1 else None,
                       feasible_share=float(np.sum(res[a]["n_feasible"]) / max(np.sum(res[a]["n"]), 1)))
    others = [a for a in algs if a != "NSGA-II"]
    for key in ("HV", "IGD"):
        base = [q for q in res["NSGA-II"][key] if q is not None]
        ps = [mannwhitneyu(base, [q for q in res[a][key] if q is not None], alternative="two-sided").pvalue for a in others]; h = multipletests(ps, method="holm")[1]
        for a, p_ in zip(others, h): summ[a][f"holm_p_{key}"] = float(p_)
    json.dump(dict(summary=summ, per_seed=res, weights=W.tolist(), ideal=ideal.tolist(), nadir=nadir.tolist(), ref_front=ref_front.tolist(),
                   fronts={f"{a}|{i}": [[*f, ok] for f, ok in v] for (a, i), v in PF.items()}), open(os.path.join(OD, "b2_results.json"), "w"), indent=0, default=float)
    for a in summ: print("b2", a, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in summ[a].items()})


# ------------------------------------------------------------------ B3 (workflows)
def stage_b3():
    surr = Surr(); x0, r0, ra = ref(); lim = limits(r0)
    W = {"W1": ("E_net", "LCC"), "W2": ("WLC_nostruct", "LCC_nostruct"), "W3": ("WLC_nogp", "LCC_nogp"), "W4": ("WLC", "LCC")}
    res = {}
    for w, (obj, lk) in W.items():
        r0w = dict(r0); spec_lim = 1.3 * r0[lk]
        runs = []
        for s in SEEDS:
            spec = Spec(surr, r0w, obj=obj, lcc_limit=spec_lim, lcc_key=lk, mode="UA" if w == "W4" else "plain")
            V, F, G, _ = run_pymoo("NSGA-II", spec, s, BUDGET); pen = spec.penalised(F, G); runs.append(V[int(np.argmin(pen))])
        R = pmap(phys, runs)
        res[w] = dict(objective=obj, designs=[v.tolist() for v in runs], phys=[compact(r) for r in R], feasible=[feasible(r, lim) for r in R])
        wl = np.array([r["WLC"] for r in R]); print("b3", w, obj, round(wl.mean(), 1), round(wl.std(), 1), sum(res[w]["feasible"]), flush=True)
    base = [r["WLC"] for r in res["W4"]["phys"]]; ps = []; ws = ["W1", "W2", "W3"]
    for w in ws: ps.append(mannwhitneyu(base, [r["WLC"] for r in res[w]["phys"]], alternative="two-sided").pvalue)
    h = multipletests(ps, method="holm")[1]
    summ = {w: dict(WLC_mean=float(np.mean([r["WLC"] for r in res[w]["phys"]])), WLC_sd=float(np.std([r["WLC"] for r in res[w]["phys"]], ddof=1)),
                    LCC_mean=float(np.mean([r["LCC"] for r in res[w]["phys"]])), E_net_mean=float(np.mean([r["E_net"] for r in res[w]["phys"]])),
                    feasible=int(sum(res[w]["feasible"])), feasible_WLC_mean=float(np.mean([r["WLC"] for r, f in zip(res[w]["phys"], res[w]["feasible"]) if f])) if any(res[w]["feasible"]) else None) for w in W}
    for w, p_ in zip(ws, h): summ[w]["holm_p_vs_W4"] = float(p_); summ[w]["A12_vs_W4"] = a12(base, [r["WLC"] for r in res[w]["phys"]])
    json.dump(dict(summary=summ, runs=res), open(os.path.join(OD, "b3_results.json"), "w"), indent=0, default=float)
    for w in summ: print("b3", w, summ[w])


# ------------------------------------------------------------------ B4 (control smoothness, Eq. 14-15)
B4_FIXED = {"ec": 1, "louvre": 1}


def b4_spec(surr, r0, ra, mode="UA"):
    b = ctx().b; lb = {}
    if b.get("wwr_vars"): lb = {"wwr_n": b["wwr"]["N"], "wwr_e": b["wwr"]["E"]}   # openings may not shrink below the drawing
    return Spec(SurrB4(), r0, mode=mode, fixed=B4_FIXED, lcc_limit=ra["LCC"], lb=lb), lb


def stage_b4():
    surr = Surr(); x0, r0, ra = ref(); alphas = [0, 0.01, 0.02, 0.05, 0.10]; runs = []
    lim = limits(r0, ra["LCC"]); fronts = []
    for s in SEEDS:
        spec, lb = b4_spec(surr, r0, ra)
        X, F, G, _ = run_pymoo("NSGA-II", spec, s, BUDGET_B4, objs=["WLC", "L1"]); X = np.unique(X, axis=0)
        _, F, G = spec.eval(X, ["WLC", "L1"]); fe = (G <= 0).all(1); Xf = X[fe] if fe.any() else X; fronts.append((Xf, F[fe] if fe.any() else F))
    items = [(i, j) for i, (Xf, _) in enumerate(fronts) for j in range(len(Xf))]
    R = pmap(phys, [fronts[i][0][j] for i, j in items]); RR = {}
    for (i, j), r in zip(items, R): RR.setdefault(i, []).append(r)
    for i, s in enumerate(SEEDS):
        Xf, Fs = fronts[i]; Rs = RR[i]; wl, l1 = Fs[:, 0], Fs[:, 1]
        pw = np.array([r["WLC"] for r in Rs]); pl = np.array([r["L1"] for r in Rs]); pf = np.array([feasible(r, lim) for r in Rs])
        rec = dict(seed=s, n_front=len(Xf), n_feasible_phys=int(pf.sum()), surrogate={}, physics={})
        for a in alphas:
            k = np.where(wl <= wl.min() * (1 + a))[0]; k = k[np.lexsort((wl[k], l1[k]))[0]]
            rr = Rs[k]; rec["surrogate"][str(a)] = dict(WLC=rr["WLC"], L1=rr["L1"], L2=rr["L2"], L1_agg=rr["L1_agg"], louvre=rr["louvre_moves"], ec=rr["ec_changes"], feasible=bool(pf[k]), v=Xf[k].tolist())
            ok = np.where(pf)[0]
            if len(ok):
                kk = ok[np.where(pw[ok] <= pw[ok].min() * (1 + a))[0]]; kk = kk[np.lexsort((pw[kk], pl[kk]))[0]]
                rr = Rs[kk]; rec["physics"][str(a)] = dict(WLC=rr["WLC"], L1=rr["L1"], L2=rr["L2"], L1_agg=rr["L1_agg"], louvre=rr["louvre_moves"], ec=rr["ec_changes"], feasible=True, v=Xf[kk].tolist())
        rec["front"] = [dict(WLC=float(p), L1=float(q), feasible=bool(f)) for p, q, f in zip(pw, pl, pf)]
        runs.append(rec)
    def col(order, a, k): return np.array([r[order][str(a)][k] for r in runs if str(a) in r[order] and str(0) in r[order]])
    tests = {}
    for order in ("surrogate", "physics"):
        for a in alphas[1:]:
            x1, x0_ = col(order, a, "L1"), col(order, 0, "L1")
            try: p = wilcoxon(x1, x0_).pvalue
            except ValueError: p = 1.0
            w1, w0 = col(order, a, "WLC"), col(order, 0, "WLC")
            tests[f"{order}_{a}"] = dict(n=len(x1), p_L1=float(p), mean_L1=float(x1.mean()), mean_L1_0=float(x0_.mean()), L1_reduction_pct=float((1 - x1.mean() / max(x0_.mean(), 1e-9)) * 100),
                                         mean_ec=float(col(order, a, "ec").mean()), mean_ec0=float(col(order, 0, "ec").mean()),
                                         mean_WLC=float(w1.mean()), mean_WLC0=float(w0.mean()), penalty_pct=float(((w1 / w0) - 1).mean() * 100), max_penalty_pct=float(((w1 / w0) - 1).max() * 100),
                                         feasible=int(sum(r[order][str(a)]["feasible"] for r in runs if str(a) in r[order])))
    ps = [tests[k]["p_L1"] for k in tests]; holm = multipletests(ps, method="holm")[1]
    for k, h in zip(tests, holm): tests[k]["holm_p_L1"] = float(h)
    json.dump(dict(runs=runs, tests=tests, alphas=alphas, fixed=B4_FIXED, lcc_limit=ra["LCC"], ref_adaptive=compact(ra)), open(os.path.join(OD, "b4_results.json"), "w"), indent=0, default=float)
    for k, v in tests.items(): print("b4", k, {a: (round(b_, 3) if isinstance(b_, float) else b_) for a, b_ in v.items()})


# ------------------------------------------------------------------ O1/O2 four-objective designs (TOPSIS)
def topsis(Fm):
    P = (Fm - Fm.min(0)) + 1e-12; P = P / P.sum(0)
    e = -(P * np.log(P)).sum(0) / math.log(len(Fm)); w = (1 - e) / (1 - e).sum()
    N = Fm / np.sqrt((Fm ** 2).sum(0)); Vw = N * w; best, worst = Vw.min(0), Vw.max(0)
    d1 = np.sqrt(((Vw - best) ** 2).sum(1)); d2 = np.sqrt(((Vw - worst) ** 2).sum(1)); return int(np.argmax(d2 / (d1 + d2))), w


def stage_moo():
    surr = Surr(); x0, r0, ra = ref(); b = ctx().b; out = {}
    for tag, fixed, lcc in (("O1", None, None), ("O2", B4_FIXED, ra["LCC"])):
        spec = Spec(surr if fixed is None else SurrB4(), r0, fixed=fixed, lcc_limit=lcc, lb=(b4_spec(surr, r0, ra)[1] if fixed else None)); lim = limits(r0, lcc)
        X, F, G, _ = run_pymoo("NSGA-II", spec, 0, 15000, objs=OBJ4); ok = (G <= 0).all(1); X = np.unique(X[ok] if ok.any() else X, axis=0)
        R = pmap(phys, list(X)); feas = np.array([feasible(r, lim) for r in R])
        Fm = np.array([[r["WLC"], r["LCC"], -r["UDI"], r["overheat_h"]] for r in R]); idx = np.where(feas)[0] if feas.any() else np.arange(len(R))
        k, w = topsis(Fm[idx]); kk = idx[k]; sw = spec.surr(X, ["WLC"])["WLC"]; pw = np.array([r["WLC"] for r in R])
        out[tag] = dict(v=X[kk].tolist(), x=M.vec_to_x(b, X[kk]), r=compact(R[kk]), weights=w.tolist(), n_front=len(X), n_feasible=int(feas.sum()),
                        surr_err_WLC_mean_pct=float(np.mean(np.abs(sw - pw) / np.abs(pw)) * 100), surr_err_WLC_max_pct=float(np.max(np.abs(sw - pw) / np.abs(pw)) * 100),
                        front=[dict(WLC=r["WLC"], LCC=r["LCC"], UDI=r["UDI"], overheat_h=r["overheat_h"], feasible=bool(f)) for r, f in zip(R, feas)])
        print(tag, len(X), int(feas.sum()), round(R[kk]["WLC"], 1), round(r0["WLC"], 1), out[tag]["x"], flush=True)
    json.dump(out, open(os.path.join(OD, "moo_results.json"), "w"), indent=0, default=float)
    write_designs()


def write_designs():
    b = ctx().b; x0, r0, ra = ref(); d = {"D0": dict(v=M.x_to_vec(b, x0).tolist(), r=compact(r0)), "D0_ECL": dict(v=M.x_to_vec(b, dict(x0, ec=1, louvre=1)).tolist(), r=compact(ra))}
    fn = os.path.join(OD, "moo_results.json")
    if os.path.exists(fn):
        m = json.load(open(fn)); d.update({k: dict(v=m[k]["v"], r=m[k]["r"]) for k in ("O1", "O2")})
    fn = os.path.join(OD, "b1_results.json")
    if os.path.exists(fn):
        B = json.load(open(fn))["UA"]["runs"]; best = None
        for a, Q in B.items():
            for q in Q:
                if q.get("feasible") and (best is None or q["phys"]["WLC"] < best[1]["WLC"]): best = (q["v"], q["phys"], a)
                if q.get("repaired", {}).get("feasible") and (best is None or q["repaired"]["r"]["WLC"] < best[1]["WLC"]): best = (q["repaired"]["v"], q["repaired"]["r"], a + "+repair")
        if best: d["B1_best"] = dict(v=best[0], r=best[1], algorithm=best[2])
    fn = os.path.join(OD, "b4_results.json")
    if os.path.exists(fn):
        runs = json.load(open(fn))["runs"]
        for a in ("0", "0.05"):
            c = [r["physics"][a] for r in runs if a in r["physics"]]
            if c:
                med = sorted(c, key=lambda q: q["WLC"])[len(c) // 2]; d[f"B4_a{a}"] = dict(v=med["v"], r={k: med[k] for k in ("WLC", "L1", "ec")})
    json.dump(d, open(os.path.join(OD, "designs.json"), "w"), indent=1, default=float)


# ------------------------------------------------------------------ hourly control records for the switching heatmaps
def control_record(v):
    c = ctx(); b = c.b; x = M.vec_to_x(b, np.asarray(v, float)); r = fast.simulate(b, x, c.cl, calib=b["calib"], sched=c.sched)
    Qh, Qc, _, _ = EV.corrected(c, x, r); qh = r["Qh"].sum(1)[:8760] / 1000; qc = r["Qc"].sum(1)[:8760] / 1000
    fh = Qh / max(qh.sum(), 1e-9); fc = Qc / max(qc.sum(), 1e-9)   # annual correction ratio applied uniformly (documented)
    rec = dict(tint={f: np.asarray(t[:8760], np.int8) for f, t in r["tint"].items()}, louv={f: np.asarray(l[:8760], np.int8) for f, l in r["louv"].items()},
               heat_kwh=qh * fh, cool_kwh=qc * fc, occ=r["occ"][:8760])
    return rec


def stage_ctrl():
    surr = Surr(); x0, r0, ra = ref(); lim = limits(r0, ra["LCC"]); inc = {}
    for a in ("NSGA-II", "GA", "DE", "PSO"):
        spec, lb = b4_spec(surr, r0, ra); V, F, G, _ = run_pymoo(a, spec, 0, BUDGET_B4); inc[a] = V[int(np.argmin(spec.penalised(F, G)))]
    spec, lb = b4_spec(surr, r0, ra); best, Eb, _ = run_sa(spec, [0], BUDGET_B4); inc["SA"] = best[0]
    spec, lb = b4_spec(surr, r0, ra); vg, info = run_gurobi(spec, spec.surr.d["rs"]); info["mode"] = "UA"
    if vg is None:   # response-surface problem infeasible with conformal margins: solve with the mean response surfaces
        spec, lb = b4_spec(surr, r0, ra, mode="plain"); vg, info2 = run_gurobi(spec, spec.surr.d["rs"]); info = dict(UA=info, plain=info2, mode="plain")
    if vg is not None: inc["Gurobi"] = vg
    fn = os.path.join(OD, "b4_results.json")
    if os.path.exists(fn):
        runs = json.load(open(fn))["runs"]; r = [q for q in runs if q["seed"] == 0][0]
        if "0.05" in r["physics"]: inc["NSGA-II_a5"] = np.array(r["physics"]["0.05"]["v"])
    R = pmap(phys, list(inc.values())); recs = pmap(control_record, list(inc.values()))
    meta = {}
    arr = {}
    for (a, v), r, rec in zip(inc.items(), R, recs):
        meta[a] = dict(v=np.asarray(v).tolist(), phys=compact(r), feasible=feasible(r, lim),
                       switches={f: int(np.count_nonzero(np.diff(t))) for f, t in rec["tint"].items()}, louvre_moves={f: int(np.count_nonzero(np.diff(l))) for f, l in rec["louv"].items()})
        for f in rec["tint"]: arr[f"{a}|tint|{f}"] = rec["tint"][f]; arr[f"{a}|louv|{f}"] = rec["louv"][f]
        arr[f"{a}|heat"] = rec["heat_kwh"]; arr[f"{a}|cool"] = rec["cool_kwh"]; arr["occ"] = rec["occ"]
        print("ctrl", a, meta[a]["phys"]["WLC"], meta[a]["feasible"], meta[a]["switches"], flush=True)
    np.savez_compressed(os.path.join(OD, "control_records.npz"), **{k.replace("|", "__"): v for k, v in arr.items()})
    json.dump(dict(designs=meta, gurobi=info, problem="B4 (Eq. 14), alpha = 0 single-objective incumbents, seed 0; NSGA-II_a5 = alpha 5 % physics order"),
              open(os.path.join(OD, "control_records.json"), "w"), indent=1, default=float)


# ------------------------------------------------------------------ physics landscape
def land_eval(args):
    v, = args; r = phys(v); return [r["WLC"], r["LCC"], r["fglare"], r["overheat_h"], r["L1"]]


def stage_land(n=31):
    b = ctx().b; x0, r0, ra = ref(); lim = limits(r0); names, types = names_types()
    d = json.load(open(os.path.join(OD, "designs.json"))); vb = np.array(d["B1_best"]["v"]); rb = d["B1_best"]["r"]
    # the two continuous variables with the largest first-order effect on WLC in the 600-design dataset (binned variance ratio)
    df, _, _ = load_data(); eff = {}
    for j, (nm, t) in enumerate(zip(names, types)):
        if t != "r": continue
        q = pd.qcut(df[nm], 10, labels=False, duplicates="drop"); eff[nm] = float(df.groupby(q)["WLC"].mean().var() / df["WLC"].var())
    pair = sorted(eff, key=eff.get, reverse=True)[:2]; i1, i2 = names.index(pair[0]), names.index(pair[1]); lo, hi = M.bounds(b)
    g1 = np.linspace(lo[i1], hi[i1], n); g2 = np.linspace(lo[i2], hi[i2], n); V = []
    for a in g1:
        for c in g2:
            v = vb.copy(); v[i1] = a; v[i2] = c; V.append(v)
    R = np.array(pmap(land_eval, [(v,) for v in V])).reshape(n, n, 5)
    feas = (R[..., 2] <= lim["fglare"] + 1e-9) & (R[..., 3] <= lim["overheat_h"] + 1e-9) & (R[..., 1] <= lim["LCC"] + 1e-9)
    W = R[..., 0]; loc = []
    for i in range(n):
        for j in range(n):
            if not feas[i, j]: continue
            nb = [(i + di, j + dj) for di in (-1, 0, 1) for dj in (-1, 0, 1) if (di or dj) and 0 <= i + di < n and 0 <= j + dj < n and feas[i + di, j + dj]]
            if nb and all(W[i, j] < W[p] for p in nb): loc.append((i, j))
    np.savez_compressed(os.path.join(OD, "landscape.npz"), g1=g1, g2=g2, R=R, feas=feas)
    json.dump(dict(vars=pair, effects=eff, base_design=vb.tolist(), base_WLC=rb["WLC"], grid=n, local_minima=[dict(i=i, j=j, x1=float(g1[i]), x2=float(g2[j]), WLC=float(W[i, j])) for i, j in loc],
                   grid_min=dict(WLC=float(W[feas].min()) if feas.any() else None), feasible_share=float(feas.mean()), limits=lim),
              open(os.path.join(OD, "landscape.json"), "w"), indent=1, default=float)
    print("land", pair, "local minima", len(loc), "feasible", feas.mean())


# ------------------------------------------------------------------ EnergyPlus re-simulation of reported designs
def ep_one(args):
    from lcbf_mc import idf, eplus
    name, v = args; c = ctx(); b = c.b; x = M.vec_to_x(b, np.asarray(v, float)); r = fast.simulate(b, x, c.cl, calib=b["calib"], sched=c.sched)
    d = f"/tmp/ep_v2_{CASE}/{name}"
    p, _ = idf.write_idf(b, x, c.epw, d, states=r["st"], sched=c.sched if b["use"] == "residential" else None, calib=b["calib"], extra_outputs=False)
    err = eplus.run(p, c.epw, d); A = r["P"]["Af"].sum()
    h = eplus.hourly(d, "Zone Ideal Loads Supply Air Total Heating Energy").sum(axis=1).values / 3.6e6
    cc = eplus.hourly(d, "Zone Ideal Loads Supply Air Total Cooling Energy").sum(axis=1).values / 3.6e6
    Qh, Qc, _, _ = EV.corrected(c, x, r)
    return dict(design=name, ep_heat=h.sum() / A, ep_cool=cc.sum() / A, corr_heat=Qh / A, corr_cool=Qc / A, rc_heat=r["Qh"].sum() / 1000 / A, rc_cool=r["Qc"].sum() / 1000 / A,
                warnings=eplus.warnings(err))


def stage_eplus():
    d = json.load(open(os.path.join(OD, "designs.json"))); R = pmap(ep_one, [(k, v["v"]) for k, v in d.items()])
    json.dump(R, open(os.path.join(OD, "eplus_resim.json"), "w"), indent=1, default=float)
    for r in R: print("eplus", r["design"], {k: round(v, 2) for k, v in r.items() if isinstance(v, float)})


def full_one(v):
    r = phys(v); return {k: v_ for k, v_ in r.items() if np.isscalar(v_)}


def stage_final():
    """Full indicator set (EN 15978 modules, energy, comfort, control) of every reported design."""
    write_designs(); d = json.load(open(os.path.join(OD, "designs.json"))); R = pmap(full_one, [v["v"] for v in d.values()])
    b = ctx().b; out = {k: dict(v=d[k]["v"], x=M.vec_to_x(b, np.array(d[k]["v"])), r=r, scope=b.get("scope", "increment")) for k, r in zip(d, R)}
    json.dump(out, open(os.path.join(OD, "final_designs.json"), "w"), indent=1, default=float)
    for k, v in out.items(): print("final", k, round(v["r"]["WLC"], 1), round(v["r"]["LCC"], 1), round(v["r"]["UDI"], 3), round(v["r"]["overheat_h"], 1))


if __name__ == "__main__":
    for s in STAGES:
        t0 = time.time(); globals()[f"stage_{s}"](); print("stage", s, round(time.time() - t0, 1), "s", flush=True)
