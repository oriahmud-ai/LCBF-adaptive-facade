"""R5: controlled climate-swapping and mechanism simulations with the unchanged LCBF physics chain.
Weather (environment variable LCBF_WX):
  typ  (default, primary results) - the design-year files used for Sections 4.2-4.7: Harare TMYx 2011-2025, Regensburg TMYx
       2011-2025, Xi'an CSWD (climate.onebuilding.org; SHA-256 identical to the provenance register). Place them at the
       paths in scripts/case_setup.py (EPW dict). Output suffix: none.
  hist (supplementary robustness check) - measured historical years archived in the repository: Harare ISD+POWER 2022,
       Regensburg DWD 2018, Xi'an ISD+bias-corrected POWER 2022. Output suffix: _hist.
Every comparison is made between runs that share one weather file.
(a) climate swap: each building geometry, with its own calibrated parameters, schedules and grid, is simulated under the
    weather of all three sites (designs D0, D0_ECL, O1, O2, B1_best); grid factor held at the building's own pathway;
(b) grid swap: the D0_ECL - D0 difference re-evaluated with the other sites' grid pathways (climate held at own site);
(c) season-aware control: D0_ECL and O2 with a controller variant that keeps the glazing clear for irradiance in
    heating-like hours (theta_e < theta_h - 2 K) unless the glare rule requires tinting;
(d) daylight-linked lighting: lighting power dimmed per perimeter zone to the electric light needed to reach 300 lx from the
    split-flux illuminance (core zones undimmed), fed back into gains and electricity;
(e) PV attribution: B1_best and O1 with roof PV and BIPV removed;
(f) WWR and orientation sweeps of the D0_ECL - D0 difference (own climate);
(g) hourly free-running operative temperature of the perimeter zones (D0, D0_ECL, B1_best) for heatmaps."""
from common import *
import copy, pandas as pd, multiprocessing as mp
WX = os.environ.get("LCBF_WX", "typ"); SUF = "" if WX == "typ" else "_hist"
TYP = {k: CS.EPW[k] for k in CASES}
CASES_W = dict(TYP) if WX == "typ" else {k: HIST[k] for k in CASES}
for _f in CASES_W.values(): assert os.path.exists(_f), "missing weather file " + _f
DS = ["D0", "D0_ECL", "O1", "O2", "B1_best"]

def climate_indicators(epw, case="Xian"):
    from lcbf_mc.weather import read_epw
    _, w, _ = read_epw(epw); t = w.tdb.values[:8760]; dm = t.reshape(365, 24).mean(1)
    CS.EPW[case] = epw; b, _, _ = CS.setup(case); cl = fast.Climate(b, epw)
    vert = {}
    for lab, az in (("S", 180), ("E", 90), ("N", 0), ("W", 270)):
        bm, df = cl._poa(90.0, az); vert[lab] = float((bm + df).sum() / 1000)
    return dict(T_mean=float(t.mean()), T_max=float(t.max()), T_min=float(t.min()), HDD18=float(np.clip(18 - dm, 0, None).sum()),
                CDD18=float(np.clip(dm - 18, 0, None).sum()), CDD24=float(np.clip(dm - 24, 0, None).sum()), GHI_kWh_m2=float(w.ghi.values[:8760].sum() / 1000), vertical_kWh_m2=vert)

def make_ctx(case, epw, north_axis=None, wwr_mult=None):
    CS.EPW[case] = epw; b, _, cal = CS.setup(case)
    if north_axis is not None: b["north_axis"] = north_axis
    if wwr_mult is not None: b["wwr"] = {k: min(0.9, v * wwr_mult) for k, v in b["wwr"].items()}
    c = EV.Context(b, epw, cal); c.load_gp(os.path.join(OUT, case.lower(), "correction_v2", "correction_v2.pkl"))
    return c

def season_aware_controller(b, x, cl, P, occ, glare_rule=True, unocc_rule=True):
    st, tint, louv = ORIG_CONTROLLER(b, x, cl, P, occ, glare_rule, unocc_rule)
    heating_like = cl.te < b["heat_sp"] - 2.0
    vt = np.array([s[1] for s in P["Uw_states"][:3]]); az = {w[1]: w[2] for w in P["win"]}
    for f in tint:
        bm, df = cl.poa[az[f]]; G = bm + df; Ev = G * cl.eff
        t = tint[f].copy()
        if x.get("ec"):
            t = np.where(heating_like, 0, t)
            for k in (0, 1):
                glare = 6.22e-5 * (vt[t] * Ev * b.get("glare_k", 0.35)) + 0.184 > 0.40
                t = np.where(glare & (occ > 0) & (t == k) & heating_like, k + 1, t)
        l = louv[f].copy()
        if x.get("louvre"):
            glare = 6.22e-5 * (vt[t] * Ev * b.get("glare_k", 0.35)) + 0.184 > 0.40
            l = np.where(heating_like, (glare & (occ > 0)).astype(int), l)
        tint[f] = t; louv[f] = l; st[f] = 3 * l + t
    return st, tint, louv
ORIG_CONTROLLER = fast.controller

def run(c, x, controller=None, dimming=False, return_sim=False):
    fast.controller = controller or ORIG_CONTROLLER
    try:
        o, r = EV.evaluate(c, x, return_sim=True)
        if dimming:
            sched = dict(c.sched); A = r["P"]["Af"]; f = np.ones((8760, len(A)))
            for i, z in enumerate(r["P"]["zs"]):
                if z["name"] in r.get("Eavg_z", {}): f[:, i] = np.clip(1 - r["Eavg_z"][z["name"]] / 300.0, 0, 1)
            sched["lights"] = c.sched["lights"] * (f * A).sum(1) / A.sum()
            old = c.sched; c.sched = sched
            try: o2, r2 = EV.evaluate(c, x, return_sim=True)
            finally: c.sched = old
            le0 = (c.b["lights_w_m2"] * c.b["calib"].get("gain_mult", 1.0) * c.sched["lights"]).sum() / 1000
            le1 = (c.b["lights_w_m2"] * c.b["calib"].get("gain_mult", 1.0) * sched["lights"]).sum() / 1000
            o2["lighting_kwh_m2_sched"] = float(le0); o2["lighting_kwh_m2_dimmed"] = float(le1)
            o, r = o2, r2
    finally:
        fast.controller = ORIG_CONTROLLER
    o.pop("items", None)
    # solar gains through glazing (kWh/m2 floor)
    o["solar_gain_kwh_m2"] = None
    if return_sim: return o, r
    return o

KEEP = ["WLC", "WLC_whole", "upfront", "B4", "C", "B6", "heat_kwh_m2", "cool_kwh_m2", "elec_kwh_m2", "eui_kwh_m2", "pv_kwh_m2", "self_consumption",
        "UDI", "fglare", "overheat_h", "L1", "ec_changes", "lighting_kwh_m2_sched", "lighting_kwh_m2_dimmed"]
def slim(o): return {k: float(o[k]) for k in KEEP if k in o and o[k] is not None}

def solar_gain(c, x, controller=None):
    fast.controller = controller or ORIG_CONTROLLER
    try:
        r = fast.simulate(c.b, x, c.cl, calib=c.b["calib"], sched=c.sched, free_running=False)
    finally: fast.controller = ORIG_CONTROLLER
    P = r["P"]; shgc = np.array([s[0] for s in P["Uw_states"]]); tot = np.zeros(8760); htg = cl_heat = c.cl.te < c.b["heat_sp"] - 2.0
    for i, lab, az, Aw, wh in P["win"]:
        bm, df = c.cl.poa[az]; fb, fd = fast.hood_factors(c.cl, az, x.get("hood", 0.0), wh)
        tot += (bm * fb + df * fd) * Aw * shgc[r["st"][lab]]
    A = P["Af"].sum()
    return dict(solar_gain_kwh_m2=float(tot.sum() / 1000 / A), solar_gain_heating_hours_kwh_m2=float(tot[htg].sum() / 1000 / A))

def gp_domain(c, x):
    """Is the GP correction applied inside its training domain? The GP (trained on EnergyPlus runs in the building's own
    design-year climate) takes the design vector and the 5R1C annual Qh, Qc as features but no weather input. Report the
    position of Qh, Qc relative to the training range, the scaled nearest-neighbour distance relative to the training
    set's own NN distances (95th percentile), and the GP predictive standard deviations."""
    r = fast.simulate(c.b, x, c.cl, calib=c.b["calib"], sched=c.sched); A = r["P"]["Af"].sum()
    f = EV.features(c.b, x, r)
    if c.gp.get("extra_feature"): f = np.r_[f, sum(w[3] for w in r["P"]["win"]) / A]
    sx = c.gp["sx"]; Xt = c.gp["heat"].X_train_; z = sx.transform(f[None, :])
    Xr = sx.inverse_transform(Xt); iq = len(f) - (3 if c.gp.get("extra_feature") else 2)
    d = np.sqrt(((Xt - z) ** 2).sum(1)).min()
    from scipy.spatial.distance import cdist
    D = cdist(Xt, Xt); np.fill_diagonal(D, np.inf); nn95 = float(np.percentile(D.min(1), 95))
    std = lambda m: float(m.predict(z, return_std=True)[1][0]) if hasattr(m, "kernel_") else None   # GBT models give no std
    sh, sc = std(c.gp["heat"]), std(c.gp["cool"])
    return dict(Qh=float(f[iq]), Qc=float(f[iq + 1]), Qh_train=[float(Xr[:, iq].min()), float(Xr[:, iq].max())],
                Qc_train=[float(Xr[:, iq + 1].min()), float(Xr[:, iq + 1].max())],
                in_range=bool(Xr[:, iq].min() <= f[iq] <= Xr[:, iq].max() and Xr[:, iq + 1].min() <= f[iq + 1] <= Xr[:, iq + 1].max()),
                nn_dist=float(d), nn95_train=nn95, gp_std_heat=sh, gp_std_cool=sc, model_heat=type(c.gp["heat"]).__name__, model_cool=type(c.gp["cool"]).__name__)

def job_swap(args):
    geom, wcase = args
    c = make_ctx(geom, CASES_W[wcase]); fd = final_designs(geom); out = {}
    for k in DS:
        o = slim(run(c, fd[k]["x"])); o.update(solar_gain(c, fd[k]["x"]))
        o_nogp = EV.evaluate(c, fd[k]["x"], use_gp=False); o["WLC_5R1C_only"] = float(o_nogp["WLC"])
        o["nogp"] = slim(o_nogp); o["gp_domain"] = gp_domain(c, fd[k]["x"])
        out[k] = o
    return (geom, wcase), out

def job_own(geom):
    c = make_ctx(geom, CASES_W[geom]); fd = final_designs(geom); out = {}
    # (c) season-aware control
    for k in ("D0_ECL", "O2"):
        o = slim(run(c, fd[k]["x"], controller=season_aware_controller)); o.update(solar_gain(c, fd[k]["x"], season_aware_controller)); out[f"{k}_season_aware"] = o
    # (d) daylight-linked lighting
    for k in ("D0", "D0_ECL", "O2", "B1_best"):
        out[f"{k}_dimming"] = slim(run(c, fd[k]["x"], dimming=True))
    # (e) PV attribution
    for k in ("B1_best", "O1", "O2"):
        x = dict(fd[k]["x"]); x["roof_pv"] = 0.0; x["bipv"] = 0.0; out[f"{k}_noPV"] = slim(run(c, x))
    # (b) grid swap of D0 / D0_ECL / B1_best
    for gcase in CASES:
        saved = copy.deepcopy(lca.GRID[geom]); lca.GRID[geom] = dict(lca.GRID[gcase])
        try:
            for k in ("D0", "D0_ECL", "B1_best", "O2"): out[f"{k}_grid_{gcase}"] = slim(run(c, fd[k]["x"]))
        finally: lca.GRID[geom] = saved
    # (g) hourly operative temperature (free-running, perimeter zones, area-weighted) and occupancy
    temps = {}
    for k in ("D0", "D0_ECL", "B1_best", "O2"):
        o, r = run(c, fd[k]["x"], return_sim=True)
        P = r["P"]; per = np.array([any(w[0] == i for w in P["win"] if w[3] > 0) for i in range(P["nz"])])
        Af = P["Af"]; top = (r["Top_fr"][:, per] * Af[per]).sum(1) / Af[per].sum()
        lim = 0.31 * c.cl.t_pma + 17.8 + 3.5
        temps[k] = dict(top=top.astype(np.float32), lim=lim.astype(np.float32), occ=(c.sched["occ"] > 0).astype(np.int8))
    np.savez_compressed(f"results/r5_temperature_{geom}{SUF}.npz", **{f"{k}__{q}": v for k, d_ in temps.items() for q, v in d_.items()})
    # (f) sweeps of the EC+louvre retrofit benefit (D0_ECL - D0, own climate)
    sw = {"wwr_mult": {}, "north_axis": {}}
    for m in (0.5, 0.75, 1.0, 1.5, 2.0):
        cc = make_ctx(geom, CASES_W[geom], wwr_mult=m)
        x0 = dict(fd["D0"]["x"]); x1 = dict(fd["D0_ECL"]["x"])
        for x in (x0, x1):
            for kk in ("wwr_n", "wwr_e"):
                if kk in x: x[kk] = min(0.9, x[kk] * m)
        a, bb = slim(run(cc, x0)), slim(run(cc, x1)); sw["wwr_mult"][str(m)] = dict(D0=a, D0_ECL=bb)
    for na in (0.0, 45.0, 90.0, 180.0):
        cc = make_ctx(geom, CASES_W[geom], north_axis=na)
        a, bb = slim(run(cc, fd["D0"]["x"])), slim(run(cc, fd["D0_ECL"]["x"])); sw["north_axis"][str(na)] = dict(D0=a, D0_ECL=bb)
    out["sweeps"] = sw
    return geom, out

if __name__ == "__main__" and os.environ.get("R5_SWAP_ONLY"):
    res = json.load(open(f"results/r5_climate_mechanisms{SUF}.json"))
    with mp.Pool(4) as pool: sw = pool.map(job_swap, [(g, w) for g in CASES for w in CASES])
    res["swap"] = {f"{g}|{w}": v for (g, w), v in sw}
    json.dump(res, open(f"results/r5_climate_mechanisms{SUF}.json", "w"), indent=1, default=float)
    for (g, w), v in sw:
        print("%-10s in %-10s" % (g, w), " ".join("%s:%s Qh %.0f[%.0f-%.0f] Qc %.0f[%.0f-%.0f] nn %.1f/%.1f" % (k, "IN " if v[k]["gp_domain"]["in_range"] else "OUT", v[k]["gp_domain"]["Qh"], *v[k]["gp_domain"]["Qh_train"], v[k]["gp_domain"]["Qc"], *v[k]["gp_domain"]["Qc_train"], v[k]["gp_domain"]["nn_dist"], v[k]["gp_domain"]["nn95_train"]) for k in ("D0", "D0_ECL")))
    raise SystemExit

if __name__ == "__main__":
    res = {"weather_files": {k: os.path.basename(v) for k, v in CASES_W.items()}, "climate": {k: climate_indicators(v) for k, v in CASES_W.items()}}
    print(json.dumps(res["climate"], indent=0))
    with mp.Pool(4) as pool:
        sw = pool.map(job_swap, [(g, w) for g in CASES for w in CASES])
        own = pool.map(job_own, CASES)
    res["swap"] = {f"{g}|{w}": v for (g, w), v in sw}
    res["own"] = {g: v for g, v in own}
    json.dump(res, open(f"results/r5_climate_mechanisms{SUF}.json", "w"), indent=1, default=float)
    for (g, w), v in sw:
        d0, de = v["D0"], v["D0_ECL"]
        print("%-10s in %-10s D0 WLC %.1f  ECL dWLC %+.1f (%+.1f%%) [5R1C %+.1f%%]  dHeat %+.1f dCool %+.1f dUDI %+.3f dGl %+.3f dOH %+.0f  B1 dWLC %+.1f%%" % (
            g, w, d0["WLC"], de["WLC"] - d0["WLC"], 100 * (de["WLC"] / d0["WLC"] - 1), 100 * (de["WLC_5R1C_only"] / d0["WLC_5R1C_only"] - 1), de["heat_kwh_m2"] - d0["heat_kwh_m2"],
            de["cool_kwh_m2"] - d0["cool_kwh_m2"], de["UDI"] - d0["UDI"], de["fglare"] - d0["fglare"], de["overheat_h"] - d0["overheat_h"], 100 * (v["B1_best"]["WLC"] / d0["WLC"] - 1)))
