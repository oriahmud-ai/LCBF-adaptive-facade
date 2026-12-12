"""Probabilistic (Bayesian) calibration with Gaussian-process emulators of EnergyPlus.

Regensburg: parameters as in calibrate_regensburg.py; emulators trained on 100 LHS EnergyPlus runs per year
(2017 existing, 2018 added here at the same points). Likelihood on 2017 monthly heating+cooling electricity
(hypothesis H2, COP 2.8/3.6); posterior predictive for the unseen 2018.
Xi'an: 2022 historical weather (NOAA ISD + NASA POWER). EnergyPlus LHS over zone sensible equipment gain and
infiltration; monthly electricity = heating/COP_h + cooling/COP_c + lights + non-HVAC base load + DHW term.
Leave-one-month-out posterior predictive.
Usage: python3 calib_bayes.py regensburg|xian
"""
import sys, os, json, time, numpy as np, pandas as pd, multiprocessing as mp
sys.path.insert(0, os.path.dirname(__file__))
from lcbf_mc import model, idf, eplus, stats, OUT, DATA
from scipy.stats import qmc
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel
import emcee

RNG = np.random.default_rng(7)


def fit_gp(X, Y):
    """One GP per output column on standardised outputs. Returns list of (gp, mu, sd)."""
    out = []
    for j in range(Y.shape[1]):
        y = Y[:, j]; mu, sd = y.mean(), y.std() + 1e-9
        if sd < 1e-6 * max(1.0, abs(mu)):
            out.append((None, mu, 0.0)); continue
        k = C(1.0) * Matern(length_scale=np.ones(X.shape[1]), nu=2.5, length_scale_bounds=(1e-2, 1e2)) + WhiteKernel(1e-4, (1e-8, 1e-1))
        gp = GaussianProcessRegressor(k, normalize_y=False, n_restarts_optimizer=2, random_state=0).fit(X, (y - mu) / sd)
        out.append((gp, mu, sd))
    return out


def gp_pred(gps, X, return_std=False):
    X = np.atleast_2d(X); m = np.zeros((len(X), len(gps))); s = np.zeros_like(m)
    for j, (gp, mu, sd) in enumerate(gps):
        if gp is None:
            m[:, j] = mu; continue
        if return_std:
            a, b = gp.predict(X, return_std=True); m[:, j] = mu + sd * a; s[:, j] = sd * b
        else:
            m[:, j] = mu + sd * gp.predict(X)
    return (m, s) if return_std else m


def emulator_check(X, Y, n_test=20):
    idx = RNG.permutation(len(X)); te, tr = idx[:n_test], idx[n_test:]
    g = fit_gp(X[tr], Y[tr]); P = gp_pred(g, X[te])
    tot_t, tot_p = Y[te].sum(1), P.sum(1)
    return dict(n_train=int(len(tr)), n_test=int(n_test),
                annual_R2=float(1 - np.sum((tot_t - tot_p) ** 2) / np.sum((tot_t - tot_t.mean()) ** 2)),
                annual_cvrmse_pct=float(100 * np.sqrt(np.mean((tot_t - tot_p) ** 2)) / tot_t.mean()),
                monthly_rmse=float(np.sqrt(np.mean((Y[te] - P) ** 2))))


def hpd_summary(chain, names):
    return {n: dict(mean=float(chain[:, i].mean()), sd=float(chain[:, i].std()),
                    q025=float(np.quantile(chain[:, i], 0.025)), q50=float(np.median(chain[:, i])),
                    q975=float(np.quantile(chain[:, i], 0.975))) for i, n in enumerate(names)}


# ----------------------------------------------------------------------------- Regensburg
def regensburg():
    import calibrate_regensburg as cr
    OD = os.path.join(OUT, "regensburg", "calibration")
    runs = json.load(open(os.path.join(OD, "calibration_runs.json")))
    names = [p[0] for p in cr.PAR]; lo = np.array([p[1] for p in cr.PAR]); hi = np.array([p[2] for p in cr.PAR])
    lhs17 = [r for r in runs if r["tag"].startswith("lhs") and r["year"] == 2017]
    lhs18 = [r for r in runs if r["tag"].startswith("lhs") and r["year"] == 2018]
    if len(lhs18) < len(lhs17):
        jobs = [(r["tag"], r["params"], 2018) for r in lhs17]
        t0 = time.time()
        with mp.Pool(4) as pool:
            res = pool.map(cr.sim, jobs)
        lhs18 = [dict(tag=t, year=y, params=c, heat=h, cool=cc) for t, y, c, h, cc in res]
        runs += lhs18; json.dump(runs, open(os.path.join(OD, "calibration_runs.json"), "w"), default=float)
        print("2018 runs", len(res), round(time.time() - t0), "s")
    kh, kc = cr.HYP["H2_electric"]
    def XY(rs):
        X = (np.array([[r["params"][n] for n in names] for r in rs]) - lo) / (hi - lo)
        Y = np.array([np.r_[np.array(r["heat"]) / kh, np.array(r["cool"]) / kc] for r in rs])  # electricity
        return X, Y
    X17, Y17 = XY(lhs17); d18 = {r["tag"]: r for r in lhs18}; X18, Y18 = XY([d18[r["tag"]] for r in lhs17])
    chk = dict(y2017=emulator_check(X17, Y17), y2018=emulator_check(X18, Y18))
    g17, g18 = fit_gp(X17, Y17), fit_gp(X18, Y18)
    M17 = np.r_[cr.MEAS["heat_2017"].values, cr.MEAS["cool_2017"].values]
    M18 = np.r_[cr.MEAS["heat_2018"].values, cr.MEAS["cool_2018"].values]
    mask_c = np.r_[np.zeros(12, bool), np.ones(12, bool)]
    def logp(TH):
        out = np.full(len(TH), -np.inf)
        ok = np.all((TH[:, :5] >= 0) & (TH[:, :5] <= 1), 1) & np.all((TH[:, 5:] > 3) & (TH[:, 5:] < 9), 1)
        if ok.any():
            m, s = gp_pred(g17, TH[ok, :5], True)
            sig = np.where(mask_c[None, :], np.exp(TH[ok, 6])[:, None], np.exp(TH[ok, 5])[:, None])
            var = sig ** 2 + s ** 2
            out[ok] = -0.5 * np.sum((M17 - m) ** 2 / var + np.log(var), 1)
        return out
    nw, ndim = 32, 7
    p0 = np.c_[RNG.uniform(0.2, 0.8, (nw, 5)), np.log(RNG.uniform(300, 900, (nw, 2)))]
    t0 = time.time()
    sm = emcee.EnsembleSampler(nw, ndim, logp, vectorize=True); sm.run_mcmc(p0, 6000, progress=False)
    try:
        tau = sm.get_autocorr_time(tol=0).tolist()
    except Exception:
        tau = None
    ch = sm.get_chain(discard=2000, thin=10, flat=True)
    acc = float(np.mean(sm.acceptance_fraction))
    par = lo + ch[:, :5] * (hi - lo)
    post = hpd_summary(np.c_[par, np.exp(ch[:, 5:])], names + ["sigma_heat_kWh", "sigma_cool_kWh"])
    # posterior predictive
    sel = ch[RNG.choice(len(ch), 2000, replace=False)]
    def ppred(g, M):
        m, s = gp_pred(g, sel[:, :5], True)
        sig = np.where(mask_c, np.exp(sel[:, [6]]), np.exp(sel[:, [5]]))
        draw = m + RNG.normal(size=m.shape) * np.sqrt(sig ** 2 + s ** 2)
        draw = np.clip(draw, 0, None)
        mean = m.mean(0); lo95, hi95 = np.quantile(draw, [0.025, 0.975], axis=0)
        lo_m, hi_m = np.quantile(m, [0.025, 0.975], axis=0)
        res = {}
        for k, sl in (("heat", slice(0, 12)), ("cool", slice(12, 24))):
            g_ = stats.gof(mean[sl], M[sl])
            cover = float(np.mean((M[sl] >= lo95[sl]) & (M[sl] <= hi95[sl])))
            ann = draw[:, sl].sum(1)
            res[k] = dict(sim_mean=mean[sl].tolist(), pi95_lo=lo95[sl].tolist(), pi95_hi=hi95[sl].tolist(),
                          ci95_model_lo=lo_m[sl].tolist(), ci95_model_hi=hi_m[sl].tolist(), meas=M[sl].tolist(),
                          gof=g_, coverage95=cover, annual_meas=float(M[sl].sum()),
                          annual_pred_mean=float(ann.mean()), annual_pi95=[float(np.quantile(ann, 0.025)), float(np.quantile(ann, 0.975))])
            # bootstrap CI of NMBE / CVRMSE over posterior draws (parameter uncertainty)
            nm = [stats.gof(mm[sl], M[sl]) for mm in m[:400]]
            res[k]["NMBE_ci95"] = [float(np.quantile([q["NMBE"] for q in nm], a)) for a in (0.025, 0.975)]
            res[k]["CVRMSE_ci95"] = [float(np.quantile([q["CVRMSE"] for q in nm], a)) for a in (0.025, 0.975)]
            res[k]["R2_ci95"] = [float(np.quantile([q["R2"] for q in nm], a)) for a in (0.025, 0.975)]
        return res
    out = dict(method="GP emulator (Matern 5/2, ARD) of 100 EnergyPlus LHS runs per year; emcee affine-invariant ensemble, 32 walkers x 6000 steps, burn-in 2000, thin 10; uniform priors on the calibration ranges; heteroscedastic Gaussian likelihood with inferred sigma (heating, cooling) plus emulator variance",
               hypothesis="H2 electricity (COP 2.8 heating, 3.6 cooling)", parameters=cr.PAR, emulator_check=chk,
               mcmc=dict(walkers=nw, steps=6000, burn=2000, thin=10, acceptance=acc, autocorr_time=tau, n_samples=int(len(ch)), seconds=round(time.time() - t0, 1)),
               posterior=post, calibration_2017=ppred(g17, M17), validation_2018=ppred(g18, M18))
    json.dump(out, open(os.path.join(OD, "bayes_results.json"), "w"), indent=1, default=float)
    np.save(os.path.join(OD, "bayes_chain.npy"), np.c_[par, np.exp(ch[:, 5:])])
    for k in ("calibration_2017", "validation_2018"):
        for q in ("heat", "cool"):
            g_ = out[k][q]["gof"]
            print(k, q, "NMBE %.1f CV %.1f R2 %.2f cover %.2f" % (g_["NMBE"], g_["CVRMSE"], g_["R2"], out[k][q]["coverage95"]))
    print(json.dumps({k: [round(v["q025"], 2), round(v["q50"], 2), round(v["q975"], 2)] for k, v in post.items()}))
    print("acc", acc, "tau", tau)


# ----------------------------------------------------------------------------- Xi'an
XEPW = os.path.join(DATA, "derived", "weather", "Xian_ISD-POWER_2022.epw")
XPAR = [("equip_w_m2", 1.0, 12.0), ("inf_ach", 0.3, 1.5)]


def xsim(args):
    tag, eq, ach = args
    b = model.xian(); x = model.as_drawn(b); sc = model.xian_schedules(idf.epw_start_day(XEPW))
    d = f"/tmp/calxb/{tag}"
    p, _ = idf.write_idf(b, x, XEPW, d, sched=sc, calib=dict(equip_mult=eq / b["equip_w_m2"], inf_mult=ach / b["infiltration_ach"]), extra_outputs=False)
    eplus.run(p, XEPW, d)
    h = eplus.hourly(d, "Zone Ideal Loads Supply Air Total Heating Energy").sum(axis=1).groupby(level=0).sum().values / 3.6e6
    c = eplus.hourly(d, "Zone Ideal Loads Supply Air Total Cooling Energy").sum(axis=1).groupby(level=0).sum().values / 3.6e6
    return tag, eq, ach, h.tolist(), c.tolist()


def xian():
    import calibrate_xian as cx
    from lcbf_mc.weather import read_epw
    OD = os.path.join(OUT, "xian", "calibration")
    fn = os.path.join(OD, "bayes_runs_2022.json")
    lo = np.array([p[1] for p in XPAR]); hi = np.array([p[2] for p in XPAR])
    if os.path.exists(fn):
        runs = json.load(open(fn))
    else:
        U = qmc.LatinHypercube(d=2, seed=3).random(48)
        jobs = [(f"x{i:03d}", *(lo + u * (hi - lo))) for i, u in enumerate(U)]
        t0 = time.time()
        with mp.Pool(4) as pool:
            res = pool.map(xsim, jobs)
        runs = [dict(tag=t, equip_w_m2=e, inf_ach=a, heat=h, cool=c) for t, e, a, h, c in res]
        json.dump(runs, open(fn, "w")); print("Xi'an 2022 runs", len(runs), round(time.time() - t0), "s")
    X = (np.array([[r["equip_w_m2"], r["inf_ach"]] for r in runs]) - lo) / (hi - lo)
    Y = np.array([np.r_[r["heat"], r["cool"]] for r in runs])
    chk = emulator_check(X, Y, 10)
    g = fit_gp(X, Y)
    b = model.xian(); A = 1692.0
    sc = model.xian_schedules(idf.epw_start_day(XEPW))
    mon = pd.date_range("2022-01-01", periods=8760, freq="h").month
    light = pd.Series(b["lights_w_m2"] * sc["lights"] * A / 1000.0).groupby(mon).sum().values       # kWh/month (A)
    eq_shape = pd.Series(sc["equip"]).groupby(mon).sum().values                                     # schedule-hours per month
    hrs = pd.Series(np.ones(8760)).groupby(mon).sum().values
    _, w, _ = read_epw(XEPW)
    tmon = w.groupby(w.month).tdb.mean().values
    # cold-water temperature: annual mean air temperature + 0.5*monthly deviation (lagged one month), a common mains model (A)
    tm = tmon.mean(); t_cold = tm + 0.5 * (np.roll(tmon, 1) - tm)
    dT = 45.0 - t_cold                                                                              # DHW set 45 C (A)
    days = hrs / 24.0
    M = cx.MEAS.copy()
    names = ["equip_w_m2", "inf_ach", "cop_heat", "cop_cool", "base_w_m2", "dhw_l_per_m2_day", "sigma_kWh"]
    # priors (class A, documented in the register): uniform on physically plausible ranges
    PR = dict(cop_heat=(1.8, 4.0), cop_cool=(2.0, 4.5), base_w_m2=(0.0, 8.0), dhw_l_per_m2_day=(0.0, 1.2))
    def model_elec(TH):
        TH = np.atleast_2d(TH); u = TH[:, :2]; ch_, cc_, base, dhw = [TH[:, [i]] for i in range(2, 6)]
        eq = lo[0] + u[:, [0]] * (hi[0] - lo[0])
        m, s = gp_pred(g, u, True)
        hvac = m[:, :12] / ch_ + m[:, 12:] / cc_
        sh = np.sqrt((s[:, :12] / ch_) ** 2 + (s[:, 12:] / cc_) ** 2)
        # zone equipment electricity (sensible gains modelled in EnergyPlus) + non-gain base load + DHW (electric, eff. 0.9)
        e = hvac + light + eq * eq_shape * A / 1000.0 + base * hrs * A / 1000.0 + dhw * A * days * 4.186 * dT / 3600.0 / 0.9
        return e, sh
    BL = np.array([[0, 1], [0, 1]] + [list(PR[k]) for k in ["cop_heat", "cop_cool", "base_w_m2", "dhw_l_per_m2_day"]] + [[3, 10]])
    def logp(TH, months):
        out = np.full(len(TH), -np.inf)
        ok = np.all((TH >= BL[:, 0]) & (TH <= BL[:, 1]), 1)
        if ok.any():
            e, sh = model_elec(TH[ok]); var = np.exp(TH[ok, 6])[:, None] ** 2 + sh ** 2
            out[ok] = -0.5 * np.sum(((M - e) ** 2 / var + np.log(var))[:, months], 1)
        return out
    def run(months, steps=5000, nw=32):
        p0 = np.c_[RNG.uniform(0.1, 0.9, (nw, 2)), RNG.uniform(2.2, 3.6, nw), RNG.uniform(2.4, 4.0, nw),
                   RNG.uniform(0.5, 6, nw), RNG.uniform(0.1, 1.0, nw), np.log(RNG.uniform(800, 2500, nw))]
        sm = emcee.EnsembleSampler(nw, 7, logp, args=(months,), vectorize=True); sm.run_mcmc(p0, steps, progress=False)
        try: tau = sm.get_autocorr_time(tol=0).tolist()
        except Exception: tau = None
        return sm.get_chain(discard=steps // 3, thin=10, flat=True), float(np.mean(sm.acceptance_fraction)), tau
    t0 = time.time()
    ch, acc, tau = run(np.arange(12), 8000)
    def pp(chain, k=None):
        sel = chain[RNG.choice(len(chain), min(1500, len(chain)), replace=False)]
        E, S = model_elec(sel)
        draw = E + RNG.normal(size=E.shape) * np.sqrt(np.exp(sel[:, [6]]) ** 2 + S ** 2)
        return E, draw
    E, D = pp(ch)
    mean = E.mean(0); lo95, hi95 = np.quantile(D, [0.025, 0.975], axis=0)
    full = dict(sim_mean=mean.tolist(), pi95_lo=lo95.tolist(), pi95_hi=hi95.tolist(), gof=stats.gof(mean, M),
                coverage95=float(np.mean((M >= lo95) & (M <= hi95))))
    nm = [stats.gof(e, M) for e in E[:400]]
    for q in ("NMBE", "CVRMSE", "R2"):
        full[f"{q}_ci95"] = [float(np.quantile([z[q] for z in nm], a)) for a in (0.025, 0.975)]
    # leave-one-month-out
    loo_mean = np.zeros(12); loo_lo = np.zeros(12); loo_hi = np.zeros(12); folds = []
    for k in range(12):
        tr = np.array([i for i in range(12) if i != k])
        c_k, a_k, _ = run(tr, 4000)
        E_k, D_k = pp(c_k)
        loo_mean[k] = E_k[:, k].mean(); loo_lo[k], loo_hi[k] = np.quantile(D_k[:, k], [0.025, 0.975])
        folds.append(dict(month=k + 1, acceptance=a_k, equip_w_m2_median=float(lo[0] + np.median(c_k[:, 0]) * (hi[0] - lo[0]))))
        print("fold", k + 1, round(loo_mean[k]), M[k], round(loo_lo[k]), round(loo_hi[k]))
    loo = dict(sim_mean=loo_mean.tolist(), pi95_lo=loo_lo.tolist(), pi95_hi=loo_hi.tolist(), gof=stats.gof(loo_mean, M),
               coverage95=float(np.mean((M >= loo_lo) & (M <= loo_hi))), folds=folds)
    par = np.c_[lo[0] + ch[:, 0] * (hi[0] - lo[0]), lo[1] + ch[:, 1] * (hi[1] - lo[1]), ch[:, 2:6], np.exp(ch[:, 6])]
    post = hpd_summary(par, names)
    # decomposition at posterior mean
    th_m = ch.mean(0); u = th_m[:2]; m_ = gp_pred(g, u[None, :])[0]
    eqm = lo[0] + u[0] * (hi[0] - lo[0])
    dec = dict(heating=float((m_[:12] / th_m[2]).sum()), cooling=float((m_[12:] / th_m[3]).sum()), lights=float(light.sum()),
               zone_equipment=float((eqm * eq_shape * A / 1000).sum()), base_non_gain=float((th_m[4] * hrs * A / 1000).sum()),
               dhw=float((th_m[5] * A * days * 4.186 * dT / 3600 / 0.9).sum()), measured=float(M.sum()))
    out = dict(weather="Xian_ISD-POWER_2022.epw (NOAA ISD 57036 + NASA POWER, actual 2022)",
               method="GP emulator of 48 EnergyPlus LHS runs (zone sensible equipment gain 1-12 W/m2, infiltration 0.3-1.5 ach); monthly electricity = heating/COP_h + cooling/COP_c + lights + equipment + non-gain base load + electric DHW; emcee 32 walkers; LOMO refits",
               priors=dict(PR, equip_w_m2=XPAR[0][1:], inf_ach=XPAR[1][1:]), emulator_check=chk,
               mcmc=dict(acceptance=acc, autocorr_time=tau, n_samples=int(len(ch)), seconds=round(time.time() - t0, 1)),
               posterior=post, calibrated=full, loo_cv=loo, decomposition_kWh=dec, measured=M.tolist())
    json.dump(out, open(os.path.join(OD, "bayes_results.json"), "w"), indent=1, default=float)
    np.save(os.path.join(OD, "bayes_chain.npy"), par)
    print("full", {k: round(v, 2) for k, v in full["gof"].items()}, "cover", full["coverage95"])
    print("loo", {k: round(v, 2) for k, v in loo["gof"].items()}, "cover", loo["coverage95"])
    print(json.dumps({k: [round(v["q025"], 2), round(v["q50"], 2), round(v["q975"], 2)] for k, v in post.items()}))
    print(dec)


if __name__ == "__main__":
    {"regensburg": regensburg, "xian": xian}[sys.argv[1]]()
