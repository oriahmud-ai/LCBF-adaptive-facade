"""Reduced-order multi-zone model (LCBF-MC 'prior'):
ISO 13790 hourly 5R1C network per zone, explicitly coupled to neighbouring zones (partitions and slabs);
Hay-Davies transposition; rule-based EC/louvre controller (identical controller replayed in EnergyPlus);
simplified split-flux daylight, simplified DGPs glare proxy, adaptive-comfort overheating (free-running run)."""
import math, numpy as np, pandas as pd, pvlib
from numba import njit
from . import model as M
from .idf import window_states, layers_for, u_value, season_mask, epw_start_day, ground_temps
from .weather import read_epw

MASS = {"medium": (2.5, 165000.0), "heavy": (3.0, 260000.0)}

class Climate:
    """Weather-derived arrays shared by every evaluation of one site (computed once)."""
    def __init__(self, b, epw):
        hdr, w, meta = read_epw(epw)
        self.epw = epw; self.w = w; self.start_day = epw_start_day(epw)
        self.te = w.tdb.values.astype(float)
        tz = "Etc/GMT%+d" % (-int(b["tz"]))
        idx = pd.date_range("2001-01-01 00:30", periods=8760, freq="h", tz=tz)
        self.month = idx.month.values
        sp = pvlib.solarposition.get_solarposition(idx, b["lat"], b["lon"], altitude=b["elev"])
        self.zen = sp.apparent_zenith.values; self.azi = sp.azimuth.values
        self.alt = 90 - self.zen
        dni_extra = pvlib.irradiance.get_extra_radiation(idx).values
        self.ghi, self.dni, self.dhi = w.ghi.values.astype(float), w.dni.values.astype(float), w.dhi.values.astype(float)
        self.dni_extra = dni_extra
        self.ws = w.wspd.values.astype(float)
        self.poa = {}
        for az in sorted({round(e[3]) for z in M.zones(b) for e in z["ext"]}):
            self.poa[az] = self._poa(90.0, az)
        self.tsky_dt = 11.0
        self.ground = np.array(ground_temps(epw))[self.month - 1]
        # prevailing mean outdoor temperature (7-day running mean of daily means) for adaptive comfort
        dm = pd.Series(self.te).groupby(np.arange(8760) // 24).mean()
        pm = dm.rolling(7, min_periods=1).mean().shift(1).bfill().values
        self.t_pma = np.repeat(pm, 24)[:8760]
        # luminous efficacy (A): 110 lm/W for global irradiance
        self.eff = 110.0

    def _poa(self, tilt, az):
        r = pvlib.irradiance.get_total_irradiance(tilt, az, self.zen, self.azi, self.dni, self.ghi, self.dhi,
                                                  dni_extra=self.dni_extra, model="haydavies", albedo=0.2)
        beam = np.nan_to_num(np.asarray(r["poa_direct"], float)); dif = np.nan_to_num(np.asarray(r["poa_diffuse"], float))
        return beam, dif

def hood_factors(cl, az, depth, win_h, gap=0.05):
    """Sunlit fraction of beam and diffuse factor for a continuous horizontal hood above a window."""
    if depth <= 0.01 or win_h <= 1e-6:   # no hood, or a zero-area window (WWR = 0)
        return np.ones(8760), 1.0
    gamma = np.radians(cl.azi - az)
    tan_prof = np.tan(np.radians(np.clip(cl.alt, 0, 89.9))) / np.maximum(np.cos(gamma), 1e-3)
    shade_len = depth * tan_prof - gap
    fb = 1 - np.clip(shade_len / win_h, 0, 1)
    fd = 1 - 0.5 * math.atan(depth / win_h) / (math.pi / 2)  # A: sky-view reduction
    return fb, fd

def build(b, x, cl, calib=None):
    """Assemble zone parameters for design x."""
    calib = calib or {}
    zs = M.zones(b); nz = len(zs); H = b["storey_h"]
    Uw_states = window_states(b, x)
    Uw = Uw_states[0][2]
    Uwall = u_value(layers_for(b, "wall", x), "wall"); Uroof = u_value(layers_for(b, "roof", x), "roof")
    Ugr = b["U"]["ground"]
    am, cm = MASS[b["mass"]]
    Af = np.array([z["area"] for z in zs]); V = Af * H
    Hw = np.zeros(nz); Hop = np.zeros(nz); Hg = np.zeros(nz)
    win = []  # (zone index, facade label, azimuth, area, height, length)
    opq = []  # (zone, az, area) for opaque solar
    for i, z in enumerate(zs):
        for p1, p2, lab, az in z["ext"]:
            Lw = math.dist(p1, p2); Ag = Lw * H; wwr = M.wwr_of(b, x, lab)
            ww = Lw - 0.4; wh = min(H - 0.3, wwr * Lw * H / ww) if wwr > 0 else 0
            Aw = ww * wh
            Hw[i] += Uw * Aw; Hop[i] += Uwall * (Ag - Aw)
            win.append((i, lab, round(az), Aw, wh)); opq.append((i, round(az), Ag - Aw, Uwall))
        if z["floor"] == b["floors"] - 1:
            Hop[i] += Uroof * z["area"]; opq.append((i, "roof", z["area"], Uroof))
        if z["floor"] == 0:
            Hg[i] += Ugr * z["area"]
    # coupling: same-floor neighbours (partition) and vertical (slab)
    K = np.zeros((nz, nz))
    names = {z["name"]: i for i, z in enumerate(zs)}
    Upart = 2.0 if b["case"] == "Xian" else 1.8  # A
    for i, z in enumerate(zs):
        for p1, p2, other in z["inter"]:
            j = names[f"F{z['floor']+1}_{other}"]
            K[i, j] += Upart * math.dist(p1, p2) * H + 0.5 * 1200 * 0.25 * min(V[i], V[j]) / 3600 * 0.2  # A: 0.05 ACH exchange
        up = f"F{z['floor']+2}_{z['key']}"
        if up in names:
            j = names[up]; K[i, j] += 2.5 * z["area"]; K[j, i] += 2.5 * z["area"]  # A: slab U 2.5
    return dict(zs=zs, nz=nz, Af=Af, V=V, Hw=Hw, Hop=Hop, Hg=Hg, K=K, win=win, opq=opq, am=am, cm=cm,
                Uw_states=Uw_states, Uwall=Uwall, Uroof=Uroof)

def controller(b, x, cl, P, occ, glare_rule=True, unocc_rule=True):
    """Hourly EC tint (0,1,2) and louvre (0/1) per facade; identical rule replayed in EnergyPlus (Eq. 9 analogue)."""
    facades = sorted({w[1] for w in P["win"]})
    az = {w[1]: w[2] for w in P["win"]}
    heating_like = cl.te < b["heat_sp"] - 2.0   # Eq. (9): unoccupied and theta_e < theta_h - 2 K -> clear
    st = {}; tint = {}; louv = {}
    vt = np.array([s[1] for s in P["Uw_states"][:3]])
    for f in facades:
        beam, dif = cl.poa[az[f]]; G = beam + dif
        Ev = G * cl.eff
        t = np.zeros(8760, int); l = np.zeros(8760, int)
        if x.get("ec"):
            t = np.where(G >= x["g1"], 1, 0) + np.where(G >= x["g2"], 1, 0)
            # glare override (occupied): darken until DGPs proxy <= 0.40
            if glare_rule:
                for k in (0, 1):
                    glare = 6.22e-5 * (vt[t] * Ev * b.get("glare_k", 0.35)) + 0.184 > 0.40
                    t = np.where(glare & (occ > 0) & (t == k), k + 1, t)
            if unocc_rule:
                un = occ <= 0
                t = np.where(un & heating_like, 0, t)
        if x.get("louvre"):
            glare = 6.22e-5 * (vt[t] * Ev * b.get("glare_k", 0.35)) + 0.184 > 0.40
            l = ((G > x["g2"]) | (glare & (occ > 0))).astype(int)
        tint[f] = t; louv[f] = l; st[f] = 3 * l + t
    return st, tint, louv

@njit(cache=True)
def _rc(te, tg, phi_ia, phi_st, phi_m, Htrw, Htrem, Htrms, Htris, Hve, Hg, Cm, K, hsp, csp, hvac, tm0):
    n, nz = phi_ia.shape
    tm = tm0.copy(); tm_prev = tm0.copy()
    Qh = np.zeros((n, nz)); Qc = np.zeros((n, nz)); Ta = np.zeros((n, nz)); Top = np.zeros((n, nz))
    for t in range(n):
        for i in range(nz):
            # explicit coupling with neighbours (previous hour)
            # explicit coupling between mass nodes (stable: large zone capacities), previous hour
            cpl = 0.0
            for j in range(nz):
                if K[i, j] > 0:
                    cpl += K[i, j] * (tm_prev[j] - tm_prev[i])
            hve = Hve[t, i]
            H1 = 1.0 / (1.0 / hve + 1.0 / Htris[i]); H2 = H1 + Htrw[i]; H3 = 1.0 / (1.0 / H2 + 1.0 / Htrms[i])
            pia = phi_ia[t, i]
            pm = phi_m[t, i] + Hg[i] * (tg[t] - te[t]) + cpl
            te_t = te[t]
            a = Cm[i] / 3600.0 - 0.5 * (H3 + Htrem[i]); c = Cm[i] / 3600.0 + 0.5 * (H3 + Htrem[i])
            def_phi = 0.0
            # air temperature is linear in phi_hc: compute for 0 and 1 W
            res = np.zeros(2)
            for k in range(2):
                ph = float(k) * 1000.0
                pmt = pm + Htrem[i] * te_t + H3 * (phi_st[t, i] + Htrw[i] * te_t + H1 * ((pia + ph) / hve + te_t)) / H2
                tmn = (tm[i] * a + pmt) / c
                tmm = 0.5 * (tmn + tm[i])
                ts = (Htrms[i] * tmm + phi_st[t, i] + Htrw[i] * te_t + H1 * (te_t + (pia + ph) / hve)) / (Htrms[i] + Htrw[i] + H1)
                res[k] = (Htris[i] * ts + hve * te_t + pia + ph) / (Htris[i] + hve)
            ta0 = res[0]; slope = (res[1] - res[0]) / 1000.0
            ph = 0.0
            if hvac:
                if ta0 < hsp[t, i]:
                    ph = (hsp[t, i] - ta0) / slope
                elif ta0 > csp[t, i]:
                    ph = (csp[t, i] - ta0) / slope
            pmt = pm + Htrem[i] * te_t + H3 * (phi_st[t, i] + Htrw[i] * te_t + H1 * ((pia + ph) / hve + te_t)) / H2
            tmn = (tm[i] * a + pmt) / c
            tmm = 0.5 * (tmn + tm[i])
            ts = (Htrms[i] * tmm + phi_st[t, i] + Htrw[i] * te_t + H1 * (te_t + (pia + ph) / hve)) / (Htrms[i] + Htrw[i] + H1)
            ta = (Htris[i] * ts + hve * te_t + pia + ph) / (Htris[i] + hve)
            tm[i] = tmn
            Ta[t, i] = ta; Top[t, i] = 0.3 * ta + 0.7 * ts
            if ph > 0: Qh[t, i] = ph
            else: Qc[t, i] = -ph
        for i in range(nz):
            tm_prev[i] = tm[i]
    return Qh, Qc, Ta, Top

def simulate(b, x, cl, calib=None, sched=None, P=None, states=None, free_running=True):
    """Annual hourly simulation of design x. Returns dict of hourly and annual results."""
    calib = calib or b.get("calib", {}) or {}
    P = P or build(b, x, cl, calib)
    nz = P["nz"]; Af = P["Af"]; V = P["V"]
    if sched is None:
        sched = M.xian_schedules(cl.start_day) if b["use"] == "residential" else M.office_schedules(b, cl.start_day)
    occ, lts, eqp = sched["occ"], sched["lights"], sched["equip"]
    st, tint, louv = states if states is not None else controller(b, x, cl, P, occ)
    # internal gains (W) per zone
    gm = calib.get("gain_mult", 1.0); em = calib.get("equip_mult", 1.0)
    if b["case"] == "Regensburg":
        ppl = occ[:, None] * (Af / b["people_m2_per_person"]) * 120 * 0.6  # A: sensible 60% of 120 W
    else:
        ppl = occ[:, None] * Af * b["people_m2"] * b["people_sensible_w"]
    phi_int = ppl + (b["lights_w_m2"] * gm * lts)[:, None] * Af + (b["equip_w_m2"] * gm * em * eqp)[:, None] * Af
    # solar gains
    phi_sol = np.zeros((8760, nz)); Evz = np.zeros((8760, nz)); Awz = np.zeros(nz); glare_h = np.zeros((8760, nz))
    shgc = np.array([s[0] for s in P["Uw_states"]]); vt = np.array([s[1] for s in P["Uw_states"]])
    for i, lab, az, Aw, wh in P["win"]:
        beam, dif = cl.poa[az]
        fb, fd = hood_factors(cl, az, x.get("hood", 0.0), wh)
        I = beam * fb + dif * fd
        s = st[lab]
        phi_sol[:, i] += I * Aw * shgc[s]
        Evz[:, i] += I * cl.eff * vt[s] * Aw; Awz[i] += Aw
        glare_h[:, i] = np.maximum(glare_h[:, i], 6.22e-5 * (vt[s] * I * cl.eff * b.get("glare_k", 0.35)) + 0.184)
    for i, az, A, U in P["opq"]:
        if az == "roof":
            I = cl.ghi; Fr = 1.0
        else:
            beam, dif = cl.poa[az]; I = beam + dif; Fr = 0.5
        phi_sol[:, i] += 0.7 * 0.04 * U * A * I - Fr * 0.04 * U * A * 4.14 * cl.tsky_dt  # ISO 13790 11.3.5
    # transmission
    am, cm = P["am"], P["cm"]; Am = am * Af; At = 4.5 * Af
    Htrms = 9.1 * Am; Htris = 3.45 * At
    Htrem = 1.0 / (1.0 / np.maximum(P["Hop"], 1e-3) - 1.0 / Htrms)
    Htrem = np.maximum(Htrem, 1e-3)
    phi_ia = 0.5 * phi_int
    frac_m = Am / At; frac_st = 1 - Am / At - P["Hw"] / (9.1 * At)
    phi_m = frac_m * (0.5 * phi_int + phi_sol); phi_st = frac_st * (0.5 * phi_int + phi_sol)
    # ventilation
    inf = b["infiltration_ach"] * calib.get("inf_mult", 1.0)
    vent = calib.get("vent_ach", b.get("vent_ach", 0.0)); hr = calib.get("hr_eff", b.get("hr_eff", 0.0))
    Hve = np.tile(1200.0 * V * inf / 3600.0, (8760, 1)) + 1e-3
    Hve = Hve + (occ[:, None] * 1200.0 * V * vent * (1 - hr) / 3600.0)
    Hve_fr = Hve.copy()
    # set-points
    if b["case"] == "Regensburg":
        on = occ > 0
        hsp = np.where(on, b["heat_sp"] + calib.get("dT_heat", 0.0), calib.get("setback", b["heat_setback"]))
        csp = np.where(on, b["cool_sp"] + calib.get("dT_cool", 0.0), b["cool_setup"])
        # economiser (A): extra outdoor air up to 4 ACH when outdoor air is cooler (occupied hours, mechanical OA present)
        if vent > 0:
            econ = on & (cl.te < 22.0)
            Hve = Hve + (econ[:, None] * 1200.0 * V * max(0.0, 4.0 - vent) / 3600.0) * 0.0  # applied only when cooling (below)
    else:
        hm, cmk = season_mask(b, b["heat_season"]), season_mask(b, b["cool_season"])
        hsp = np.where(hm, b["heat_sp"] + calib.get("dT_heat", 0.0), -50.0); csp = np.where(cmk, b["cool_sp"], 100.0)
    hsp = np.tile(hsp[:, None], (1, nz)); csp = np.tile(csp[:, None], (1, nz))
    tm0 = np.full(nz, 20.0)
    args = (cl.te, cl.ground, phi_ia, phi_st, phi_m, P["Hw"], Htrem, Htrms, Htris)
    # warm-up: run December-January twice is approximated by running the year once and restarting from final state
    Qh, Qc, Ta, Top = _rc(*args, Hve, P["Hg"], cm * Af, P["K"], hsp, csp, True, tm0)
    Qh, Qc, Ta, Top = _rc(*args, Hve, P["Hg"], cm * Af, P["K"], hsp, csp, True, Ta[-1].copy())
    if b["case"] == "Regensburg" and vent > 0:
        # economiser correction: cooling hours with cool outdoor air can be met by outdoor air (A, linear)
        cap = 1200.0 * V * max(0.0, 4.0 - vent) / 3600.0 * np.clip(csp - cl.te[:, None], 0, None)
        free = (occ[:, None] > 0) & (cl.te[:, None] < csp - 2)
        Qc = np.where(free, np.maximum(Qc - cap, 0.0), Qc)
    res = dict(Qh=Qh, Qc=Qc, Ta=Ta, st=st, tint=tint, louv=louv, occ=occ, lts=lts, eqp=eqp, P=P)
    res["_inputs"] = dict(te=cl.te, tg=cl.ground, phi_ia=phi_ia, phi_st=phi_st, phi_m=phi_m, Htrw=P["Hw"], Htrem=Htrem, Htrms=Htrms,
                          Htris=Htris, Hve=Hve, Hg=P["Hg"], Cm=cm * Af, hsp=hsp, csp=csp)
    if free_running:
        _, _, Taf, Topf = _rc(*args, Hve_fr, P["Hg"], cm * Af, P["K"], hsp, csp, False, Ta[-1].copy())
        res["Top_fr"] = Topf
    # daylight (simplified split-flux average illuminance; perimeter zones only)
    per = Awz > 0
    if per.any():
        Atot = 2 * Af + 2 * (Af ** 0.5) * 4 * b["storey_h"]  # A: room surface area approximation
        E = Evz / (Atot * (1 - 0.5 ** 2))
        occh = occ > 0 if b["case"] == "Regensburg" else ((occ > 0) & (cl.ghi > 0))
        udi = ((E >= 100) & (E <= 2000))[occh][:, per].mean()
        fglare = (glare_h[occh][:, per] > 0.40).mean()
    else:
        udi = np.nan; fglare = 0.0
    res["udi"] = float(udi); res["fglare"] = float(fglare)
    if per.any():   # per-zone values for the Radiance comparison
        res["udi_z"] = {P["zs"][i]["name"]: float(((E[:, i] >= 100) & (E[:, i] <= 2000))[occh].mean()) for i in np.where(per)[0]}
        res["fglare_z"] = {P["zs"][i]["name"]: float((glare_h[occh, i] > 0.40).mean()) for i in np.where(per)[0]}
        res["Eavg_z"] = {P["zs"][i]["name"]: E[:, i] for i in np.where(per)[0]}
        res["occh"] = occh
    # overheating (free-running; adaptive limit ASHRAE 55: 0.31*Tpma + 17.8 + 3.5)
    if free_running:
        lim = 0.31 * cl.t_pma + 17.8 + 3.5
        occb = occ > 0
        res["overheat_h"] = float((res["Top_fr"][:, per] > lim[:, None])[occb].mean(axis=1).sum()) if per.any() else 0.0
    # control smoothness, Eq. (10) revised (v3): movements of each actuator are taken BEFORE aggregation, so that
    # opposite movements on different facades (or of EC and louvre) cannot cancel. Per facade f and step t:
    #   m_{f,t} = (|s_{f,t}-s_{f,t-1}|/2 + |l_{f,t}-l_{f,t-1}|) / n_a   (n_a = number of actuator types present)
    #   L1 = sum_t sum_f (A_f/sum A) m_{f,t},  L2 = sqrt(sum_t (sum_f (A_f/sum A) m_{f,t})^2)
    # The original aggregate-then-difference form (v2 Eq. 10) is kept as L1_agg / L2_agg for comparison.
    adapt = []; wts = []; mov = []; fac_stats = {}
    na = int(bool(x.get("ec"))) + int(bool(x.get("louvre")))
    for lab in st:
        Aw = sum(w[3] for w in P["win"] if w[1] == lab)
        comps = []; m = 0.0
        if x.get("ec"):
            comps.append(tint[lab] / 2.0); m = m + np.abs(np.diff(tint[lab])) / 2.0
        if x.get("louvre"):
            comps.append(louv[lab].astype(float)); m = m + np.abs(np.diff(louv[lab].astype(float)))
        if comps:
            adapt.append(np.mean(comps, axis=0)); wts.append(Aw); mov.append(m / na)
            fac_stats[lab] = dict(area_m2=float(Aw),
                                  ec_changes=int(np.count_nonzero(np.diff(tint[lab]))) if x.get("ec") else 0,
                                  ec_magnitude=float(np.abs(np.diff(tint[lab])).sum() / 2.0) if x.get("ec") else 0.0,
                                  louvre_moves=int(np.count_nonzero(np.diff(louv[lab]))) if x.get("louvre") else 0)
    if adapt:
        wn = np.array(wts) / np.sum(wts)
        u = np.average(np.array(adapt), axis=0, weights=wts); du = np.diff(u)
        res["L1_agg"] = float(np.abs(du).sum()); res["L2_agg"] = float(np.sqrt((du ** 2).sum()))
        mt = (np.array(mov) * wn[:, None]).sum(0)
        res["L1"] = float(mt.sum()); res["L2"] = float(np.sqrt((mt ** 2).sum()))
        res["ec_changes"] = int(sum(v["ec_changes"] for v in fac_stats.values()))
        res["louvre_moves"] = int(sum(v["louvre_moves"] for v in fac_stats.values()))
        res["ec_magnitude"] = float(sum(v["ec_magnitude"] for v in fac_stats.values()))
        res["actuator_facades"] = fac_stats
    else:
        res["L1"] = res["L2"] = res["L1_agg"] = res["L2_agg"] = 0.0; res["ec_changes"] = 0; res["louvre_moves"] = 0
        res["ec_magnitude"] = 0.0; res["actuator_facades"] = {}
    return res
