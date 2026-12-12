"""Task 5: Monte Carlo uncertainty propagation (common random numbers across designs) and Sobol indices of the
uncertainty sources, for the reported designs of one building.
Sources (each sample draws all of them jointly):
  calibration   Regensburg/Xi'an: joint draw from the MCMC posterior (bayes_chain.npy); Harare (no metered data):
                assumed uniform priors on infiltration (x0.5-1.5), internal gains (x0.7-1.3) and COP (2.5-3.5)   [A]
  weather       typical year and every historical year built for the case, equally likely
                (Harare TMYx + ISD/POWER 2014-2024; Xi'an CSWD + ISD/POWER 2022; Regensburg TMYx + DWD 2017, 2018)
  materials     triangular draws of every LCA factor range (lca.F) and a +-20 % multiplier on dataset factors (emb_mult)
  structure     wind-load COV V_w in [0.15, 0.40] and model uncertainty mu_theta in [0.9, 1.1] -> reliability-based frame mass
  grid          static / moderate / deep decarbonisation pathway, equally likely
  surrogate     EnergyPlus-correction GP predictive SD (heating and cooling, independent standard-normal draws)
Usage: python3 mc_v2.py CASE [mc] [sobol] [N]"""
import warnings; warnings.filterwarnings("ignore")
import sys, os, json, time, copy, numpy as np, multiprocessing as mp
sys.path.insert(0, os.path.dirname(__file__))
CASE = sys.argv[1]; ST = [a for a in sys.argv[2:] if not a.isdigit()] or ["mc", "sobol"]; N = int(([a for a in sys.argv[2:] if a.isdigit()] or [10000])[0])
sys.argv = [sys.argv[0], CASE]
import optimise_v2 as O
from lcbf_mc import model as M, evaluate as EV, fast, lca, structure as S, OUT, DATA
from case_setup import EPW, xian_nonhvac

OD = os.path.join(OUT, CASE.lower(), "uncertainty_v2"); os.makedirs(OD, exist_ok=True)
WD = os.path.join(DATA, "derived", "weather")
WEATHER = {"Harare": [("TMYx", EPW["Harare"])] + [(str(y), os.path.join(WD, f"Harare_ISD-POWER_{y}.epw")) for y in range(2014, 2025)],
           "Xian": [("CSWD", EPW["Xian"]), ("2022", os.path.join(WD, "Xian_ISD-POWER_2022.epw"))],
           "Regensburg": [("TMYx", EPW["Regensburg"]), ("2017", os.path.join(WD, "DEU_Regensburg_DWD_2017.epw")), ("2018", os.path.join(WD, "DEU_Regensburg_DWD_2018.epw"))]}
VW = np.linspace(0.15, 0.40, 6); MU = (0.9, 1.0, 1.1); SCEN = ("static", "moderate", "deep")
_W = None


def world():
    """Per-process cache: context, climates and schedules per weather file, frame designs per (V_w, mu)."""
    global _W
    if _W is None:
        c = O.ctx(); b = c.b; W = []
        for tag, epw in WEATHER[CASE]:
            cl = fast.Climate(b, epw); sc = M.xian_schedules(cl.start_day) if b["use"] == "residential" else M.office_schedules(b, cl.start_day)
            extra = None
            if CASE == "Xian":
                extra = (xian_nonhvac(b, epw, 1.0, 0.0), xian_nonhvac(b, epw, 0.0, 1.0))   # linear in base load and DHW
            W.append((tag, cl, sc, extra))
        H, n = b["storey_h"], b["floors"]
        frames = {(i, j): {ld: S.design(CASE, H, n, ld, V_w=VW[i], mu_theta=MU[j]) for ld in ("louvre", "bipv")} for i in range(len(VW)) for j in range(len(MU))}
        chain = None
        if CASE in ("Regensburg", "Xian"):
            ch = np.load(os.path.join(OUT, CASE.lower(), "calibration", "bayes_chain.npy")); chain = ch
        _W = dict(c=c, W=W, frames=frames, chain=chain, b0=copy.deepcopy(b))
    return _W


PNAMES = {"Regensburg": ["gain_mult", "vent_ach", "hr_eff", "setback", "dT_cool"],
          "Xian": ["equip_w_m2", "inf_ach", "cop_heat", "cop_cool", "base_w_m2", "dhw_l_per_m2_day"],
          "Harare": ["inf_mult", "gain_mult", "cop"]}
HARARE_PRIOR = {"inf_mult": (0.5, 1.5), "gain_mult": (0.7, 1.3), "cop": (2.5, 3.5)}


def draw(rng):
    """One joint sample of all uncertainty sources, as a flat dict."""
    w = world(); s = {}
    if w["chain"] is not None:
        row = w["chain"][rng.integers(len(w["chain"]))]; s.update({k: float(v) for k, v in zip(PNAMES[CASE], row)})
    else:
        s.update({k: float(rng.uniform(*HARARE_PRIOR[k])) for k in PNAMES[CASE]})
    s["weather"] = int(rng.integers(len(WEATHER[CASE]))); s["scen"] = int(rng.integers(3))
    s["vw"] = int(rng.integers(len(VW))); s["mu"] = int(rng.integers(len(MU)))
    s["ov"] = {nm: float(rng.triangular(*lca.F[nm][0])) for nm in lca.F}; s["ov"]["emb_mult"] = float(rng.triangular(0.8, 1.0, 1.2))
    s["zh"], s["zc"] = float(rng.standard_normal()), float(rng.standard_normal())
    return s


def apply(s):
    """Set the case context to sample s (calibration, weather, structure); returns (ctx, frames)."""
    w = world(); c = w["c"]; b = c.b; b0 = w["b0"]
    tag, cl, sc, extra = w["W"][s["weather"]]; c.cl = cl; c.sched = sc
    if CASE == "Regensburg":
        b["calib"] = {k: s[k] for k in PNAMES[CASE]}
    elif CASE == "Xian":
        b["calib"] = dict(equip_mult=s["equip_w_m2"] / b0["equip_w_m2"], inf_mult=s["inf_ach"] / b0["infiltration_ach"], cop_heat=s["cop_heat"], cop_cool=s["cop_cool"])
        b["nonhvac_kwh_h"] = s["base_w_m2"] * extra[0] + s["dhw_l_per_m2_day"] * extra[1]
    else:
        b["calib"] = dict(inf_mult=s["inf_mult"], gain_mult=s["gain_mult"], cop_heat=s["cop"], cop_cool=s["cop"])
    return c, w["frames"][(s["vw"], s["mu"])]


_RMSE = {}


def _pred(c, q, fx):
    """Correction mean and SD. GPs give a predictive SD; for other learners (e.g. GBT) the SD is the
    RMSE on the 120 unseen EnergyPlus designs (learn_results.json), i.e. a homoscedastic error model."""
    m = c.gp[q]
    try:
        mu, sd = m.predict(fx, return_std=True); return mu, sd
    except TypeError:
        if q not in _RMSE:
            lr = json.load(open(os.path.join(OUT, CASE.lower(), "correction_v2", "learn_results.json")))
            _RMSE[q] = lr["learners"][q][lr["selected"][q]]["RMSE"]
        mu = m.predict(fx); return mu, np.full_like(mu, _RMSE[q])


def eval_design(c, frames, x, s):
    b = c.b; r = fast.simulate(b, x, c.cl, calib=b["calib"], sched=c.sched, free_running=True)
    A = r["P"]["Af"].sum(); qh = r["Qh"].sum() / 1000; qc = r["Qc"].sum() / 1000
    f = EV.features(b, x, r)
    if c.gp.get("extra_feature"): f = np.r_[f, sum(w_[3] for w_ in r["P"]["win"]) / A]
    fx = c.gp["sx"].transform(f[None, :])
    mh, sh = _pred(c, "heat", fx); mc_, sc_ = _pred(c, "cool", fx)
    Qh = max(qh + (mh[0] + s["zh"] * sh[0]) * A, 0.0); Qc = max(qc + (mc_[0] + s["zc"] * sc_[0]) * A, 0.0)
    fm = S.frame_mass(b, r["P"], x, frames)
    out = lca.evaluate_carbon(b, x, c.cl, r, Qh, Qc, frame=dict(mass_kg=fm), scen=SCEN[s["scen"]], ov=s["ov"])
    return dict(WLC=out["WLC"], LCC=out["LCC"], upfront=out["upfront"], B6=out["B6"], overheat_h=r["overheat_h"], fglare=r["fglare"], UDI=r["udi"])


DES = None


def designs():
    d = json.load(open(os.path.join(O.OD, "designs.json"))); b = O.ctx().b
    keys = [k for k in ("D0", "D0_ECL", "O1", "O2", "B1_best", "B4_a0.05") if k in d]
    return {k: M.vec_to_x(b, np.array(d[k]["v"])) for k in keys}


def one(s):
    c, frames = apply(s); return {k: eval_design(c, frames, x, s) for k, x in DES.items()}


def pool_init():
    world()


def stage_mc():
    global DES
    DES = designs(); rng = np.random.default_rng(2026); S_ = [draw(rng) for _ in range(N)]
    t0 = time.time()
    with mp.Pool(O.NPROC, initializer=pool_init) as p:
        R = p.map(one, S_, chunksize=50)
    t = time.time() - t0
    keys = list(DES); outs = ["WLC", "LCC", "upfront", "B6", "overheat_h", "fglare", "UDI"]
    Y = {k: {o: np.array([r[k][o] for r in R]) for o in outs} for k in keys}
    summ = {}
    for k in keys:
        summ[k] = {o: dict(mean=float(Y[k][o].mean()), sd=float(Y[k][o].std(ddof=1)), p5=float(np.percentile(Y[k][o], 5)), p50=float(np.median(Y[k][o])),
                           p95=float(np.percentile(Y[k][o], 95)), mcse=float(Y[k][o].std(ddof=1) / np.sqrt(N))) for o in outs}
    comp = {}
    for k in keys:
        if k == "D0": continue
        d = 1 - Y[k]["WLC"] / Y["D0"]["WLC"]
        comp[k] = dict(red_mean_pct=float(d.mean() * 100), red_p5=float(np.percentile(d, 5) * 100), red_p95=float(np.percentile(d, 95) * 100),
                       prob_lower_WLC=float((Y[k]["WLC"] < Y["D0"]["WLC"]).mean()), prob_lower_LCC=float((Y[k]["LCC"] < Y["D0"]["LCC"]).mean()))
    conv = {}
    for n in (100, 200, 500, 1000, 2000, 5000, 10000):
        if n > N: break
        conv[n] = {k: dict(mean=float(Y[k]["WLC"][:n].mean()), ci95=float(1.96 * Y[k]["WLC"][:n].std(ddof=1) / np.sqrt(n)), p5=float(np.percentile(Y[k]["WLC"][:n], 5)),
                           p95=float(np.percentile(Y[k]["WLC"][:n], 95))) for k in keys}
    # stratified by source (weather year, grid scenario)
    strat = {"weather": {}, "scen": {}}
    for j, (tag, _) in enumerate(WEATHER[CASE]):
        m = np.array([s["weather"] == j for s in S_]); strat["weather"][tag] = {k: float(Y[k]["WLC"][m].mean()) for k in keys} | {"n": int(m.sum())}
    for j, sc in enumerate(SCEN):
        m = np.array([s["scen"] == j for s in S_]); strat["scen"][sc] = {k: float(Y[k]["WLC"][m].mean()) for k in keys} | {"n": int(m.sum())}
    np.savez_compressed(os.path.join(OD, "mc_samples.npz"), **{f"{k}__{o}": Y[k][o] for k in keys for o in outs},
                        weather=np.array([s["weather"] for s in S_]), scen=np.array([s["scen"] for s in S_]), vw=np.array([s["vw"] for s in S_]),
                        **{f"theta__{p}": np.array([s[p] for s in S_]) for p in PNAMES[CASE]}, emb_mult=np.array([s["ov"]["emb_mult"] for s in S_]))
    json.dump(dict(N=N, time_s=t, designs={k: v for k, v in DES.items()}, summary=summ, vs_D0=comp, convergence=conv, stratified=strat,
                   weather_files=[w[0] for w in WEATHER[CASE]], sources=__doc__), open(os.path.join(OD, "mc_results.json"), "w"), indent=1, default=float)
    print(CASE, "MC", N, round(t, 1), "s"); print(json.dumps(comp, indent=0)); print({k: round(summ[k]["WLC"]["mean"], 1) for k in keys})


# ------------------------------------------------------------------ Sobol indices of the uncertainty sources (Saltelli, first and total order)
def sob_one(u):
    """Map a unit-hypercube row to a sample (inverse-CDF; posterior marginals by empirical quantiles: independence assumed)."""
    w = world(); s = {}; names = sob_names(); u = dict(zip(names, u))
    if w["chain"] is not None:
        for j, k in enumerate(PNAMES[CASE]): s[k] = float(np.quantile(w["chain"][:, j], u[k]))
    else:
        for k in PNAMES[CASE]: lo, hi = HARARE_PRIOR[k]; s[k] = lo + u[k] * (hi - lo)
    s["weather"] = min(int(u["weather"] * len(WEATHER[CASE])), len(WEATHER[CASE]) - 1); s["scen"] = min(int(u["grid"] * 3), 2)
    s["vw"] = min(int(u["structure"] * len(VW)), len(VW) - 1); s["mu"] = 1
    from scipy.stats import norm
    tri = lambda q, lo, mo, hi: lo + np.sqrt(q * (hi - lo) * (mo - lo)) if q < (mo - lo) / (hi - lo) else hi - np.sqrt((1 - q) * (hi - lo) * (hi - mo))
    s["ov"] = {nm: lca.F[nm][0][1] for nm in lca.F}
    for nm in ("ec_igu", "al_primary", "pv_std", "a4_frac"):
        s["ov"][nm] = float(tri(u[f"F_{nm}"], *lca.F[nm][0]))
    s["ov"]["emb_mult"] = float(tri(u["emb_mult"], 0.8, 1.0, 1.2))
    s["zh"], s["zc"] = float(norm.ppf(np.clip(u["corr_err"], 1e-6, 1 - 1e-6))), float(norm.ppf(np.clip(u["corr_err"], 1e-6, 1 - 1e-6)))
    c, frames = apply(s); r = {k: eval_design(c, frames, x, s)["WLC"] for k, x in DES.items()}
    return r


def sob_names():
    return PNAMES[CASE] + ["weather", "grid", "structure", "F_ec_igu", "F_al_primary", "F_pv_std", "F_a4_frac", "emb_mult", "corr_err"]


def stage_sobol(nbase=512):
    global DES
    from SALib.sample import sobol as ssample
    from SALib.analyze import sobol
    d = designs(); DES = {k: d[k] for k in ("D0", "O1") if k in d}
    names = sob_names(); prob = dict(num_vars=len(names), names=names, bounds=[[0, 1]] * len(names))
    X = ssample.sample(prob, nbase, calc_second_order=False, seed=7); t0 = time.time()
    with mp.Pool(O.NPROC, initializer=pool_init) as p:
        R = p.map(sob_one, list(X), chunksize=50)
    out = dict(names=names, n=len(X), nbase=nbase, time_s=time.time() - t0, note="inputs treated as independent (posterior marginals by empirical quantiles)")
    for key, Y in (("WLC_O1", np.array([r["O1"] for r in R])), ("WLC_D0", np.array([r["D0"] for r in R])),
                   ("reduction_pct", np.array([(1 - r["O1"] / r["D0"]) * 100 for r in R]))):
        Si = sobol.analyze(prob, Y, calc_second_order=False, seed=1)
        out[key] = dict(S1=Si["S1"].tolist(), S1_conf=Si["S1_conf"].tolist(), ST=Si["ST"].tolist(), ST_conf=Si["ST_conf"].tolist())
        print(key, sorted(zip(np.round(Si["ST"], 3), names), reverse=True)[:6])
    json.dump(out, open(os.path.join(OD, "sobol_results.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    for s in ST:
        t0 = time.time(); globals()[f"stage_{s}"](); print("stage", s, round(time.time() - t0, 1), "s", flush=True)
