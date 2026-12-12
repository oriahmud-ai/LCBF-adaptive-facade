"""Xi'an v3: investigation of the out-of-sample CV(RMSE) of 16.2 % (leave-one-month-out, 2022 monthly electricity).

Weather    W0  NOAA ISD 57036 + NASA POWER 2022 (v2)
           W1  as W0 with POWER irradiance (GHI, DNI, DHI and illuminances) bias-corrected month by month with the ratio
               CSWD typical-year GHI / POWER 2001-2020 monthly climatology (satellite-vs-station bias removed, 2022
               anomaly kept). Evidence: POWER 2022 GHI 1,500 vs CSWD 1,181 kWh/m2 (27 %); POWER climatology itself is
               ~20 % above CSWD, i.e. most of the difference is systematic.
HVAC       C0  constant seasonal COPs (v2)
           C1  temperature-dependent COPs: COP_h,m = COP_h (1 + 0.025 (T_m - 7)), COP_c,m = COP_c (1 - 0.025 (T_m - 27)),
               slopes typical of split air-source units (A), monthly mean outdoor temperature T_m
Validation  (i) leave-one-month-out (as v2); (ii) temporal blocks: calibrate Jan-Jun -> predict Jul-Dec and the reverse;
           (iii) heating season (Nov-Mar) vs non-heating months. Metrics: NMBE, CV(RMSE), RMSE, MAE, R2, PI95 coverage.
Variance   posterior predictive variance of annual electricity split by source (equipment, infiltration, COPs,
           base load, DHW, residual sigma, emulator) by one-at-a-time posterior conditioning.
Every variant is reported (recal_results.json), whether or not it improves the fit.
"""
import warnings; warnings.filterwarnings("ignore")
import sys, os, json, time, numpy as np, pandas as pd, multiprocessing as mp
sys.path.insert(0, os.path.dirname(__file__))
from scipy.stats import qmc
import emcee
from lcbf_mc import model, idf, eplus, stats, OUT, DATA
from lcbf_mc.weather import read_epw, write_epw
import calib_bayes as cb, calibrate_xian as cx

OD = os.path.join(OUT, "xian", "recal_v3"); os.makedirs(OD, exist_ok=True)
W0 = os.path.join(DATA, "derived", "weather", "Xian_ISD-POWER_2022.epw")
W1 = os.path.join(DATA, "derived", "weather", "Xian_ISD-POWERbc_2022.epw")
CSWD = os.path.join(DATA, "raw", "xian", "CHN_SN_Xian.570360_CSWD.epw")
MEAS = cx.MEAS.astype(float); RNG = np.random.default_rng(11)
XPAR = cb.XPAR; LO = np.array([p[1] for p in XPAR]); HI = np.array([p[2] for p in XPAR])


def build_w1():
    pj = json.load(open(os.path.join(DATA, "raw/weather_hist/power/POWER_monthly_ALLSKY_Xian_2001-2022.json")))["properties"]["parameter"]["ALLSKY_SFC_SW_DWN"]
    clim = np.array([np.mean([pj[f"{y}{m:02d}"] for y in range(2001, 2021)]) for m in range(1, 13)])     # kWh/m2/day
    _, c, _ = read_epw(CSWD); cs = c.groupby(c.month).ghi.sum().values / 1000 / np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    k = cs / clim
    h, w, _ = read_epw(W0); w2 = w.copy()
    for col in ("ghi", "dni", "dhi", "gh_ill", "dn_ill", "dh_ill"):
        w2[col] = (w[col].values * k[w.month.values - 1]).round(0)
    h = list(h); h[5] = h[5].split(",")[0] + ",POWER irradiance bias-corrected to CSWD/POWER-climatology monthly ratios (recal_xian_v3.py)," + ",".join(h[5].split(",")[2:]) if h[5].startswith("COMMENTS 2") else h[5]
    write_epw(W1, h, w2)
    return dict(ratio=k.tolist(), power_clim_kwh_m2_d=clim.tolist(), cswd_kwh_m2_d=cs.tolist(),
                ghi_W0=float(w.ghi.sum() / 1000), ghi_W1=float(w2.ghi.sum() / 1000), ghi_cswd=float(c.ghi.sum() / 1000))


def xsim(args):
    tag, eq, ach, wf = args
    b = model.xian(); x = model.as_drawn(b); sc = model.xian_schedules(idf.epw_start_day(wf)); d = f"/tmp/calx3/{tag}"
    p, _ = idf.write_idf(b, x, wf, d, sched=sc, calib=dict(equip_mult=eq / b["equip_w_m2"], inf_mult=ach / b["infiltration_ach"]), extra_outputs=False)
    eplus.run(p, wf, d)
    h = eplus.hourly(d, "Zone Ideal Loads Supply Air Total Heating Energy").sum(axis=1).groupby(level=0).sum().values / 3.6e6
    c = eplus.hourly(d, "Zone Ideal Loads Supply Air Total Cooling Energy").sum(axis=1).groupby(level=0).sum().values / 3.6e6
    import shutil; shutil.rmtree(d, ignore_errors=True)
    return dict(tag=tag, equip_w_m2=eq, inf_ach=ach, heat=h.tolist(), cool=c.tolist())


def runs_for(wkey):
    if wkey == "W0":
        return json.load(open(os.path.join(OUT, "xian", "calibration", "bayes_runs_2022.json")))
    fn = os.path.join(OD, "runs_W1.json")
    if os.path.exists(fn): return json.load(open(fn))
    U = qmc.LatinHypercube(d=2, seed=3).random(48)        # same design as v2
    with mp.Pool(3) as pool:
        R = pool.map(xsim, [(f"w1x{i:03d}", *(LO + u * (HI - LO)), W1) for i, u in enumerate(U)])
    json.dump(R, open(fn, "w")); return R


def setup_model(runs, wf, cop_mode):
    X = (np.array([[r["equip_w_m2"], r["inf_ach"]] for r in runs]) - LO) / (HI - LO)
    Y = np.array([np.r_[r["heat"], r["cool"]] for r in runs]); g = cb.fit_gp(X, Y); chk = cb.emulator_check(X, Y, 10)
    b = model.xian(); A = 1692.0; sc = model.xian_schedules(idf.epw_start_day(wf))
    mon = pd.date_range("2022-01-01", periods=8760, freq="h").month
    light = pd.Series(b["lights_w_m2"] * sc["lights"] * A / 1000.0).groupby(mon).sum().values
    eq_shape = pd.Series(sc["equip"]).groupby(mon).sum().values; hrs = pd.Series(np.ones(8760)).groupby(mon).sum().values
    _, w, _ = read_epw(wf); tmon = w.groupby(w.month).tdb.mean().values; tm = tmon.mean(); t_cold = tm + 0.5 * (np.roll(tmon, 1) - tm)
    dT = 45.0 - t_cold; days = hrs / 24.0
    fh = 1 + 0.025 * (tmon - 7.0) if cop_mode == "C1" else np.ones(12); fc = 1 - 0.025 * (tmon - 27.0) if cop_mode == "C1" else np.ones(12)
    fh = np.clip(fh, 0.5, 1.6); fc = np.clip(fc, 0.5, 1.6)
    def model_elec(TH, comp=False):
        TH = np.atleast_2d(TH); u = TH[:, :2]; ch_, cc_, base, dhw = [TH[:, [i]] for i in range(2, 6)]
        eq = LO[0] + u[:, [0]] * (HI[0] - LO[0]); m, s = cb.gp_pred(g, u, True)
        hv_h = m[:, :12] / (ch_ * fh); hv_c = m[:, 12:] / (cc_ * fc)
        sh = np.sqrt((s[:, :12] / (ch_ * fh)) ** 2 + (s[:, 12:] / (cc_ * fc)) ** 2)
        parts = dict(heating=hv_h, cooling=hv_c, lights=np.broadcast_to(light, hv_h.shape), equipment=eq * eq_shape * A / 1000.0,
                     base=base * hrs * A / 1000.0, dhw=dhw * A * days * 4.186 * dT / 3600.0 / 0.9)
        e = sum(parts.values())
        return (e, sh, parts) if comp else (e, sh)
    return model_elec, chk


BL = np.array([[0, 1], [0, 1], [1.8, 4.0], [2.0, 4.5], [0.0, 8.0], [0.0, 1.2], [3, 10]])


def mcmc(model_elec, months, steps=5000, nw=32):
    def logp(TH):
        out = np.full(len(TH), -np.inf); ok = np.all((TH >= BL[:, 0]) & (TH <= BL[:, 1]), 1)
        if ok.any():
            e, sh = model_elec(TH[ok]); var = np.exp(TH[ok, 6])[:, None] ** 2 + sh ** 2
            out[ok] = -0.5 * np.sum(((MEAS - e) ** 2 / var + np.log(var))[:, months], 1)
        return out
    p0 = np.c_[RNG.uniform(0.1, 0.9, (nw, 2)), RNG.uniform(2.2, 3.6, nw), RNG.uniform(2.4, 4.0, nw), RNG.uniform(0.5, 6, nw), RNG.uniform(0.1, 1.0, nw),
               np.log(RNG.uniform(800, 2500, nw))]
    sm = emcee.EnsembleSampler(nw, 7, logp, vectorize=True); sm.run_mcmc(p0, steps, progress=False)
    return sm.get_chain(discard=steps // 3, thin=10, flat=True), float(np.mean(sm.acceptance_fraction))


def predict(model_elec, ch, n=1500):
    sel = ch[RNG.choice(len(ch), min(n, len(ch)), replace=False)]; E, S = model_elec(sel)
    D = E + RNG.normal(size=E.shape) * np.sqrt(np.exp(sel[:, [6]]) ** 2 + S ** 2)
    return E.mean(0), np.quantile(D, 0.025, 0), np.quantile(D, 0.975, 0)


def metr(pred, lo, hi, idx):
    g = stats.gof(pred[idx], MEAS[idx]); g["coverage95"] = float(np.mean((MEAS[idx] >= lo[idx]) & (MEAS[idx] <= hi[idx]))); g["n"] = int(len(idx)); return g


def variance_split(model_elec, ch):
    sel = ch[RNG.choice(len(ch), 1000, replace=False)]; med = np.median(ch, 0); out = {}
    groups = dict(equipment=[0], infiltration=[1], cop=[2, 3], base_load=[4], dhw=[5])
    tot = model_elec(sel)[0].sum(1).var()
    for k, ix in groups.items():
        TH = np.tile(med, (len(sel), 1)); TH[:, ix] = sel[:, ix]; out[k] = float(model_elec(TH)[0].sum(1).var() / tot)
    E, S = model_elec(sel); out["residual_sigma_annual_var_ratio"] = float((12 * np.exp(sel[:, 6]) ** 2).mean() / tot)
    out["emulator_var_ratio"] = float((S ** 2).sum(1).mean() / tot); out["total_param_var_kWh2"] = float(tot)
    return out


def main():
    t0 = time.time(); fn0 = os.path.join(OD, "recal_results.json")
    res = json.load(open(fn0)) if os.path.exists(fn0) else dict(weather_W1=build_w1(), variants={})
    if not os.path.exists(W1): res["weather_W1"] = build_w1()
    print("W1", res["weather_W1"]["ghi_W0"], "->", res["weather_W1"]["ghi_W1"], "CSWD", res["weather_W1"]["ghi_cswd"], flush=True)
    H1, H2 = np.arange(6), np.arange(6, 12); HS = np.array([0, 1, 2, 10, 11]); NH = np.array([3, 4, 5, 6, 7, 8, 9])
    for wk, wf in (("W0", W0), ("W1", W1)):
        runs = runs_for(wk)
        for cm in ("C0", "C1"):
            if f"{wk}_{cm}" in res["variants"]: continue
            me, chk = setup_model(runs, wf, cm); v = dict(emulator_check=chk)
            ch, acc = mcmc(me, np.arange(12), 6000); p, lo, hi = predict(me, ch); v["fit_all"] = metr(p, lo, hi, np.arange(12)); v["acceptance"] = acc
            v["posterior_median"] = dict(zip(["equip_w_m2", "inf_ach", "cop_heat", "cop_cool", "base_w_m2", "dhw_l_per_m2_day"],
                                             [float(LO[0] + np.median(ch[:, 0]) * (HI[0] - LO[0])), float(LO[1] + np.median(ch[:, 1]) * (HI[1] - LO[1]))] + np.median(ch[:, 2:6], 0).tolist()))
            v["variance_split"] = variance_split(me, ch)
            lp, ll, lh = np.zeros(12), np.zeros(12), np.zeros(12)
            for k in range(12):
                c_k, _ = mcmc(me, np.array([i for i in range(12) if i != k]), 3000); a, b_, c_ = predict(me, c_k); lp[k], ll[k], lh[k] = a[k], b_[k], c_[k]
            v["lomo"] = metr(lp, ll, lh, np.arange(12)); v["lomo_pred"] = lp.tolist()
            for nm, tr, te in (("JanJun_to_JulDec", H1, H2), ("JulDec_to_JanJun", H2, H1), ("heating_to_nonheating", HS, NH), ("nonheating_to_heating", NH, HS)):
                c_k, _ = mcmc(me, tr, 4000); a, b_, c_ = predict(me, c_k); v[nm] = metr(a, b_, c_, te); v[nm + "_pred"] = a.tolist()
            res["variants"][f"{wk}_{cm}"] = v
            print(wk, cm, "fit CV %.1f | LOMO NMBE %.1f CV %.1f R2 %.2f cov %.2f | H1->H2 CV %.1f NMBE %.1f | H2->H1 CV %.1f NMBE %.1f" % (
                v["fit_all"]["CVRMSE"], v["lomo"]["NMBE"], v["lomo"]["CVRMSE"], v["lomo"]["R2"], v["lomo"]["coverage95"], v["JanJun_to_JulDec"]["CVRMSE"],
                v["JanJun_to_JulDec"]["NMBE"], v["JulDec_to_JanJun"]["CVRMSE"], v["JulDec_to_JanJun"]["NMBE"]), v["variance_split"], flush=True)
            json.dump(res, open(os.path.join(OD, "recal_results.json"), "w"), indent=1, default=float)
    res["time_s"] = time.time() - t0; res["measured"] = MEAS.tolist()
    json.dump(res, open(os.path.join(OD, "recal_results.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
