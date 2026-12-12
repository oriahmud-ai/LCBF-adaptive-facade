"""Post-optimisation analyses for one case: direct EnergyPlus check of reported designs, IFC4 write-back and round trip,
import warnings; warnings.filterwarnings("ignore")
ablation, Monte Carlo uncertainty, Sobol/Morris sensitivity, reliability sweep, exports for MATLAB/Stata verification."""
import sys, os, json, time, math, pickle, numpy as np, pandas as pd, multiprocessing as mp, copy
sys.path.insert(0, os.path.dirname(__file__))
from lcbf_mc import model as M, evaluate as EV, fast, idf, eplus, lca, structure as S, ifcio, stats, OUT
from case_setup import setup
import optimise as O

CASE = sys.argv[1]; STAGES = sys.argv[2:] or ["eplus", "ifc", "ablation", "mc", "sens", "rel", "export"]
OD = os.path.join(OUT, CASE.lower(), "post"); os.makedirs(OD, exist_ok=True)
OPT = os.path.join(OUT, CASE.lower(), "optimisation")
O.CASE = CASE; O.OD = OPT

def designs():
    m = json.load(open(os.path.join(OPT, "moo_results.json"))); b4 = json.load(open(os.path.join(OPT, "b4_results_ec.json")))
    runs = b4["runs"]; w = [r["physics"]["0.05"]["WLC"] for r in runs if "0.05" in r["physics"]]
    med = sorted(range(len(w)), key=lambda i: w[i])[len(w) // 2]
    b = O.ctx().b
    return {"D0": m["D0"]["x"], "O1": m["O1"]["x"], "O2": m["O2"]["x"],
            "S5": M.vec_to_x(b, np.array(runs[med]["physics"]["0.05"]["x"])), "S0": M.vec_to_x(b, np.array(runs[med]["physics"]["0"]["x"]))}

def stage_eplus():
    c = O.ctx(); b = c.b; out = {}
    for k, x in designs().items():
        r, sim = EV.evaluate(c, x, return_sim=True)
        A = sim["P"]["Af"].sum(); d = f"/tmp/ver_{CASE}/{k}"
        p, _ = idf.write_idf(b, x, c.epw, d, states=sim["st"], sched=c.sched if CASE == "Xian" else None, calib=b["calib"], extra_outputs=True)
        t0 = time.time(); err = eplus.run(p, c.epw, d); t = time.time() - t0
        h = eplus.hourly(d, "Zone Ideal Loads Supply Air Total Heating Energy").sum(axis=1).values / 3.6e6
        cc = eplus.hourly(d, "Zone Ideal Loads Supply Air Total Cooling Energy").sum(axis=1).values / 3.6e6
        Ta = eplus.hourly(d, "Zone Mean Air Temperature")
        out[k] = dict(x=x, eplus_heat=h.sum() / A, eplus_cool=cc.sum() / A, model_heat=r["heat_kwh_m2"], model_cool=r["cool_kwh_m2"],
                      rc_heat=sim["Qh"].sum() / 1000 / A, rc_cool=sim["Qc"].sum() / 1000 / A, t_eplus=t, warnings=eplus.warnings(err), indicators=r)
        # hourly comparison of the corrected-profile model vs EnergyPlus (building total heating+cooling, kW)
        qh = sim["Qh"].sum(1) / 1000; qc = sim["Qc"].sum(1) / 1000
        qh = qh * r["heat_kwh_m2"] * A / max(qh.sum(), 1e-9); qc = qc * r["cool_kwh_m2"] * A / max(qc.sum(), 1e-9)
        g = stats.gof(qh + qc, h + cc); out[k]["hourly_gof"] = g
        pd.DataFrame({"eplus_heat_kWh": h, "eplus_cool_kWh": cc, "model_heat_kWh": qh, "model_cool_kWh": qc}).to_csv(os.path.join(OD, f"hourly_{k}.csv"), index=False)
        print(k, {a: round(v, 2) for a, v in out[k].items() if isinstance(v, float)})
    json.dump(out, open(os.path.join(OD, "eplus_verification.json"), "w"), indent=1, default=float)

def stage_ifc():
    c = O.ctx(); b = c.b; x = designs()["O1"]; r = EV.evaluate(c, x); r.pop("items")
    rt = ifcio.roundtrip(b, x, r, os.path.join(OD, f"{CASE}_O1.ifc"), c.frames)
    r2 = EV.evaluate(c, rt["x_recovered"]); r2.pop("items")
    rt["reevaluation_max_abs_diff"] = max(abs(r2[k] - r[k]) for k in r if isinstance(r[k], (int, float)) and k != "t_eval")
    rt["x_recovered"] = {k: v for k, v in rt["x_recovered"].items()}
    json.dump(rt, open(os.path.join(OD, "ifc_roundtrip.json"), "w"), indent=1, default=float); print(rt)

def stage_ablation():
    c = O.ctx(); x = designs()["O1"]; base = EV.evaluate(c, x); out = {"O1": base["WLC"]}
    variants = {"no PV": dict(roof_pv=0.0, bipv=0.0), "no low-carbon materials": dict(m_al=0, m_pv=0, **({"m_ins": 0} if "m_ins" in x else {})),
                "no EC glazing": dict(ec=0), "no hoods": dict(hood=0.0)}
    if "wall_ins" in x: variants["no insulation"] = dict(wall_ins=0.0, roof_ins=0.0)
    for k, v in variants.items():
        r = EV.evaluate(c, dict(x, **v)); out[k] = dict(WLC=r["WLC"], dWLC=r["WLC"] - base["WLC"], UDI=r["UDI"], overheat_h=r["overheat_h"])
    # rule-of-thumb facade aluminium (12 kg/m2 facade, as in the original W2 workflow) vs designed frame
    r = EV.evaluate(c, x, reliability=False); out["partial-factor frame only"] = dict(WLC=r["WLC"], dWLC=r["WLC"] - base["WLC"], frame_kg=r["frame_kg"])
    out["designed frame kg"] = base["frame_kg"]
    json.dump(out, open(os.path.join(OD, "ablation.json"), "w"), indent=1, default=float); print(out)

def stage_mc(n=1000):
    c = O.ctx(); b = c.b; D = designs(); rng = np.random.default_rng(42)
    cl_w = copy.copy(c.cl); cl_w.te = c.cl.te + 1.5
    sims = {}
    for k in ("D0", "O1"):
        for warm, cl in (("0K", c.cl), ("+1.5K", cl_w)):
            r = fast.simulate(b, D[k], cl, calib=b["calib"], sched=c.sched); Qh, Qc, _, _ = EV.corrected(c, D[k], r)
            fm = S.frame_mass(b, r["P"], D[k], c.frames); sims[(k, warm)] = (r, Qh, Qc, fm, lca.pv_hourly(b, D[k], c.cl, r["P"]))
    names = list(lca.F.keys()); res = {s: [] for s in ("static", "moderate", "deep")}
    for scen in res:
        for i in range(n):
            ov = {nm: rng.triangular(*lca.F[nm][0]) for nm in names}
            warm = "+1.5K" if rng.random() < 0.5 else "0K"
            v = {}
            for k in ("D0", "O1"):
                r, Qh, Qc, fm, pv = sims[(k, warm)]
                v[k] = lca.evaluate_carbon(b, D[k], c.cl, r, Qh, Qc, frame=dict(mass_kg=fm), scen=scen, ov=ov, pv=pv)["WLC"]
            res[scen].append(dict(D0=v["D0"], O1=v["O1"], warm=warm))
    summ = {s: dict(frac_O1_better=float(np.mean([q["O1"] < q["D0"] for q in v])), D0_mean=float(np.mean([q["D0"] for q in v])),
                    O1_mean=float(np.mean([q["O1"] for q in v])), D0_p5=float(np.percentile([q["D0"] for q in v], 5)), D0_p95=float(np.percentile([q["D0"] for q in v], 95)),
                    O1_p5=float(np.percentile([q["O1"] for q in v], 5)), O1_p95=float(np.percentile([q["O1"] for q in v], 95)),
                    red_mean_pct=float(np.mean([(1 - q["O1"] / q["D0"]) * 100 for q in v])), red_p5=float(np.percentile([(1 - q["O1"] / q["D0"]) * 100 for q in v], 5)),
                    red_p95=float(np.percentile([(1 - q["O1"] / q["D0"]) * 100 for q in v], 95))) for s, v in res.items()}
    json.dump(dict(summary=summ, samples=res), open(os.path.join(OD, "mc_uncertainty.json"), "w"), indent=1, default=float); print(summ)

def stage_sens():
    from SALib.sample import saltelli, morris as msample
    from SALib.analyze import sobol, morris
    c = O.ctx(); b = c.b; lo, hi = M.bounds(b); names = [n for n, *_ in M.var_spec(b)]
    prob = dict(num_vars=len(names), names=names, bounds=[[l, h] for l, h in zip(lo, hi)])
    surr = O.Surr()
    X = saltelli.sample(prob, 1024, calc_second_order=False)
    t0 = time.time(); Y = surr(X)["WLC"]; t = time.time() - t0
    Si = sobol.analyze(prob, Y, calc_second_order=False, seed=1)
    Xm = msample.sample(prob, 20, num_levels=4, seed=1)
    with mp.Pool(4) as pool:
        Ym = np.array([r["WLC"] for r in pool.map(O.phys, list(Xm))])
    Mi = morris.analyze(prob, Xm, Ym, num_levels=4, seed=1)
    out = dict(sobol=dict(names=names, S1=Si["S1"].tolist(), ST=Si["ST"].tolist(), ST_conf=Si["ST_conf"].tolist(), n=len(X), t_surrogate_s=t),
               morris=dict(names=names, mu_star=Mi["mu_star"].tolist(), sigma=Mi["sigma"].tolist(), n=len(Xm)))
    json.dump(out, open(os.path.join(OD, "sensitivity.json"), "w"), indent=1, default=float)
    print(sorted(zip(Si["ST"], names), reverse=True)[:5]); print(sorted(zip(Mi["mu_star"], names), reverse=True)[:5])

def stage_rel():
    b = O.ctx().b; H, n = b["storey_h"], b["floors"]; wk = S.WIND[CASE]["wk"]; rows = []
    pf = S.design(CASE, H, n, "louvre", reliability=False)
    for mu in (0.9, 1.0, 1.1):
        for V in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
            d = S.design(CASE, H, n, "louvre", V_w=V, mu_theta=mu)
            b_pf = S.form(pf["section"]["W"], pf["checks"]["m_unit"], pf["checks"]["m_dead"], wk, V_w=V, mu_theta=mu)["beta"]
            isr = S.importance_sampling(d["section"]["W"], d["checks"]["m_unit"], d["checks"]["m_dead"], wk, d["form"], V_w=V, mu_theta=mu)
            rows.append(dict(mu_theta=mu, V_w=V, section_pf=pf["section"]["name"], beta_pf=b_pf, section_rel=d["section"]["name"], beta_rel=d["form"]["beta"],
                             beta_IS=isr["beta"], mass_ratio=d["section"]["mass"] / pf["section"]["mass"], binding=bool(b_pf < 3.8)))
    pd.DataFrame(rows).to_csv(os.path.join(OD, "reliability_sweep.csv"), index=False)
    print(pd.DataFrame(rows)[["mu_theta", "V_w", "beta_pf", "section_rel", "beta_rel", "beta_IS", "mass_ratio", "binding"]].round(3).to_string())

def stage_eplus_wlc():
    """Whole-life carbon recomputed with EnergyPlus annual loads in place of the corrected reduced-order loads."""
    c = O.ctx(); b = c.b; ev = json.load(open(os.path.join(OD, "eplus_verification.json"))); out = {}
    for k, v in ev.items():
        x = v["x"]; r = fast.simulate(b, x, c.cl, calib=b["calib"], sched=c.sched); A = r["P"]["Af"].sum()
        fm = S.frame_mass(b, r["P"], x, c.frames)
        w_m = lca.evaluate_carbon(b, x, c.cl, r, v["model_heat"] * A, v["model_cool"] * A, frame=dict(mass_kg=fm))["WLC"]
        w_e = lca.evaluate_carbon(b, x, c.cl, r, v["eplus_heat"] * A, v["eplus_cool"] * A, frame=dict(mass_kg=fm))["WLC"]
        out[k] = dict(WLC_model=w_m, WLC_eplus=w_e, diff_pct=100 * (w_m / w_e - 1))
    if "D0" in out and "O1" in out:
        out["reduction_O1_vs_D0_pct"] = dict(model=100 * (1 - out["O1"]["WLC_model"] / out["D0"]["WLC_model"]), eplus=100 * (1 - out["O1"]["WLC_eplus"] / out["D0"]["WLC_eplus"]))
    json.dump(out, open(os.path.join(OD, "eplus_wlc_check.json"), "w"), indent=1, default=float); print(out)

def stage_ctrl():
    """Which controller rule generates EC switching? (design S0, EC required; thresholds G1/G2 swept over their bounds)"""
    c = O.ctx(); b = c.b; x0 = designs()["S0"]; P = fast.build(b, x0, c.cl, b["calib"]); occ = c.sched["occ"]; out = {}
    def n_sw(x, **kw):
        st, tint, louv = fast.controller(b, x, c.cl, P, occ, **kw)
        return int(sum(np.count_nonzero(np.diff(tint[l])) for l in tint))
    for nm, kw in (("full rule", {}), ("no glare override", dict(glare_rule=False)), ("no unoccupied rules", dict(unocc_rule=False)),
                   ("thresholds only", dict(glare_rule=False, unocc_rule=False))):
        out[nm] = dict(S0=n_sw(x0, **kw), G1_50_G2_350=n_sw(dict(x0, g1=50.0, g2=350.0), **kw), G1_300_G2_800=n_sw(dict(x0, g1=300.0, g2=800.0), **kw))
    out["S0_thresholds"] = dict(g1=x0["g1"], g2=x0["g2"])
    json.dump(out, open(os.path.join(OD, "control_diagnostic.json"), "w"), indent=1); print(out)

def stage_export():
    """Identical inputs for the independent MATLAB/Stata implementations."""
    c = O.ctx(); b = c.b; ed = os.path.join(OUT, "verification_export", CASE.lower()); os.makedirs(ed, exist_ok=True)
    # 1) frame: OpenSees results for the designed post (5 posts) + geometry/loads for an independent direct-stiffness solver
    d = c.frames["louvre"]; H, n = b["storey_h"], b["floors"]
    res = S.opensees_frame(H, n, 5, d["section"], S.WIND[CASE]["wk"], S.DEAD["louvre"])
    json.dump(dict(H=H, n_storeys=n, n_posts=5, spacing=S.SPACING, E=S.E_AL, G=S.G_AL, section=d["section"], rail=S.RAIL, wk=S.WIND[CASE]["wk"],
                   qd=S.DEAD["louvre"], ecc=0.10, rails_per_storey=2, opensees=res, form=d["form"], m_unit=d["checks"]["m_unit"], m_dead=d["checks"]["m_dead"],
                   F_O=S.F_O), open(os.path.join(ed, "frame.json"), "w"), indent=1, default=float)
    # 2) 5R1C: one zone, hourly inputs and Python outputs (as-drawn design)
    x = M.as_drawn(b); r = fast.simulate(b, x, c.cl, calib=b["calib"], sched=c.sched)
    P = r["P"]; zi = P["win"][0][0]; I = r["_inputs"]
    sl = lambda a: np.ascontiguousarray(a[:, zi:zi + 1]) if np.ndim(a) == 2 else np.array([a[zi]])
    args = (I["te"], I["tg"], sl(I["phi_ia"]), sl(I["phi_st"]), sl(I["phi_m"]), sl(I["Htrw"]), sl(I["Htrem"]), sl(I["Htrms"]), sl(I["Htris"]),
            sl(I["Hve"]), sl(I["Hg"]), sl(I["Cm"]), np.zeros((1, 1)), sl(I["hsp"]), sl(I["csp"]))
    Qh, Qc, Ta, Top = fast._rc(*args, True, np.array([20.0]))
    Qh, Qc, Ta, Top = fast._rc(*args, True, Ta[-1].copy())
    pd.DataFrame(dict(te=I["te"], tg=I["tg"], phi_ia=args[2][:, 0], phi_st=args[3][:, 0], phi_m=args[4][:, 0], Hve=args[9][:, 0], hsp=args[13][:, 0], csp=args[14][:, 0],
                      py_Qh=Qh[:, 0], py_Qc=Qc[:, 0], py_Ta=Ta[:, 0], py_Ta_init_pass2=np.r_[Ta[-1, 0], np.full(8759, np.nan)])).to_csv(os.path.join(ed, "rc_zone_hourly.csv"), index=False)
    json.dump(dict(zone=P["zs"][zi]["name"], Htrw=float(args[5][0]), Htrem=float(args[6][0]), Htrms=float(args[7][0]), Htris=float(args[8][0]), Hg=float(args[10][0]),
                   Cm=float(args[11][0]), note="two passes: pass 1 from 20 C, pass 2 from final air temperature of pass 1 (as in fast.simulate)"), open(os.path.join(ed, "rc_zone.json"), "w"), indent=1)
    # monthly validation data
    if CASE == "Xian":
        cr = json.load(open(os.path.join(OUT, "xian", "calibration", "calibration_results.json")))
        pd.DataFrame(dict(month=range(1, 13), measured=cr["measured"], blind=cr["blind"]["sim"], calibrated=cr["calibrated_all_months"]["sim"], loo=cr["loo_cv"]["sim"], trnsys=cr["trnsys_published"]["sim"])).to_csv(os.path.join(ed, "monthly_validation.csv"), index=False)
    else:
        cr = json.load(open(os.path.join(OUT, "regensburg", "calibration", "calibration_results.json"))); h = cr["selected_hypothesis"]; rr = cr["summary"][h]["results"]
        rows = []
        for key, v in rr.items():
            for m in range(12):
                rows.append(dict(run=key, month=m + 1, sim_heat=v["heat"][m], meas_heat=v["meas_heat_equiv"][m], sim_cool=v["cool"][m], meas_cool=v["meas_cool_equiv"][m]))
        pd.DataFrame(rows).to_csv(os.path.join(ed, "monthly_validation.csv"), index=False)
    # surrogate split indices (same as optimise.stage_surr)
    idx = np.random.default_rng(0).permutation(600); pd.DataFrame(dict(idx=idx, set=["train"] * 450 + ["test"] * 150)).to_csv(os.path.join(ed, "surrogate_split.csv"), index=False)
    # 3) surrogate dataset and benchmark results for statistical re-analysis
    df = pd.read_csv(os.path.join(OPT, "dataset_600.csv")); df.to_csv(os.path.join(ed, "dataset_600.csv"), index=False)
    b1 = json.load(open(os.path.join(OPT, "b1_results.json")))
    pd.DataFrame([dict(alg=a, **{k: v for k, v in q.items() if k != "x"}) for a, L in b1["runs"].items() for q in L]).to_csv(os.path.join(ed, "b1_runs.csv"), index=False)
    b4 = json.load(open(os.path.join(OPT, "b4_results_ec.json")))
    pd.DataFrame([dict(seed=r["seed"], order=o, alpha=float(a), **{k: v for k, v in q.items() if k != "x"}) for r in b4["runs"] for o in ("surrogate", "physics") for a, q in r[o].items()]).to_csv(os.path.join(ed, "b4_runs.csv"), index=False)
    print("exported", ed)

if __name__ == "__main__":
    for s in STAGES:
        t0 = time.time(); globals()[f"stage_{s}"](); print("stage", s, round(time.time() - t0, 1), "s")
