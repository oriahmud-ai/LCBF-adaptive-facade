"""Full-physics evaluator of LCBF-MC: reduced-order model + EnergyPlus-trained GP correction + PV + structure + LCA.
Also a massless steady-state 'physics prior' used by the surrogates (Eq. 12)."""
import os, json, time, pickle, numpy as np
from . import model as M, fast, lca, structure as S, OUT

class Context:
    def __init__(self, b, epw, calib=None):
        self.b = b; b["calib"] = calib or {}
        self.epw = epw; self.cl = fast.Climate(b, epw)
        self.sched = M.xian_schedules(self.cl.start_day) if b["use"] == "residential" else M.office_schedules(b, self.cl.start_day)
        self.gp = None
        H, n = b["storey_h"], b["floors"]
        self.frames = {load: S.design(b["case"], H, n, load) for load in ("louvre", "bipv")}
        self.frames_pf = {load: S.design(b["case"], H, n, load, reliability=False) for load in ("louvre", "bipv")}
        self.ref = None

    def load_gp(self, path):
        self.gp = pickle.load(open(path, "rb"))

def features(b, x, r):
    A = r["P"]["Af"].sum()
    v = list(M.x_to_vec(b, x))
    return np.array(v + [r["Qh"].sum() / 1000 / A, r["Qc"].sum() / 1000 / A])

def corrected(ctx, x, r):
    A = r["P"]["Af"].sum(); qh = r["Qh"].sum() / 1000; qc = r["Qc"].sum() / 1000
    if ctx.gp is None:
        return qh, qc, 0.0, 0.0
    f = features(ctx.b, x, r)
    if ctx.gp.get("extra_feature"):
        f = np.r_[f, sum(w[3] for w in r["P"]["win"]) / A]
    f = f[None, :]
    dh = float(ctx.gp["heat"].predict(ctx.gp["sx"].transform(f))[0]); dc = float(ctx.gp["cool"].predict(ctx.gp["sx"].transform(f))[0])
    return max(qh + dh * A, 0.0), max(qc + dc * A, 0.0), dh, dc

def evaluate(ctx, x, scen="moderate", lvl=1, ov=None, reliability=True, return_sim=False, use_gp=True):
    t0 = time.perf_counter()
    b = ctx.b; r = fast.simulate(b, x, ctx.cl, calib=b["calib"], sched=ctx.sched)
    if use_gp:
        Qh, Qc, dh, dc = corrected(ctx, x, r)
    else:
        Qh, Qc = r["Qh"].sum() / 1000, r["Qc"].sum() / 1000
    frames = ctx.frames if reliability else ctx.frames_pf
    fm = S.frame_mass(b, r["P"], x, frames)
    c = lca.evaluate_carbon(b, x, ctx.cl, r, Qh, Qc, frame=dict(mass_kg=fm), scen=scen, lvl=lvl, ov=ov)
    out = dict(c); out.pop("items", None)
    out.update(UDI=r["udi"], fglare=r["fglare"], overheat_h=r["overheat_h"], L1=r["L1"], L2=r["L2"], ec_changes=r["ec_changes"], L1_agg=r["L1_agg"], L2_agg=r["L2_agg"], louvre_moves=r["louvre_moves"], ec_magnitude=r["ec_magnitude"],
               frame_kg=fm, items=c["items"], t_eval=time.perf_counter() - t0)
    if return_sim:
        return out, r
    return out

def prior(ctx, x, scen="moderate"):
    """Massless steady-state hourly balance (building level) passed through the same PV and LCA chain."""
    b = ctx.b; cl = ctx.cl; P = fast.build(b, x, cl, b["calib"])
    A = P["Af"].sum(); V = P["V"].sum()
    occ = ctx.sched["occ"]
    cal = b["calib"]
    Htot = P["Hw"].sum() + P["Hop"].sum() + P["Hg"].sum() + 1200 * V * b["infiltration_ach"] * cal.get("inf_mult", 1.0) / 3600
    st, tint, louv = fast.controller(b, x, cl, P, occ)
    shgc = np.array([s[0] for s in P["Uw_states"]])
    sol = np.zeros(8760)
    for i, lab, az, Aw, wh in P["win"]:
        beam, dif = cl.poa[az]; fb, fd = fast.hood_factors(cl, az, x.get("hood", 0.0), wh)
        sol += (beam * fb + dif * fd) * Aw * shgc[st[lab]]
    gm = cal.get("gain_mult", 1.0); em = cal.get("equip_mult", 1.0)
    gains = (b["lights_w_m2"] * gm * ctx.sched["lights"] + b["equip_w_m2"] * gm * em * ctx.sched["equip"]) * A + sol
    if b["case"] == "Regensburg":
        hs = np.where(occ > 0, b["heat_sp"], cal.get("setback", b["heat_setback"])); cs = np.where(occ > 0, b["cool_sp"] + cal.get("dT_cool", 0), b["cool_setup"])
    else:
        from .idf import season_mask
        hs = np.where(season_mask(b, b["heat_season"]), b["heat_sp"], -50); cs = np.where(season_mask(b, b["cool_season"]), b["cool_sp"], 100)
    qh = np.clip(Htot * (hs - cl.te) - gains, 0, None); qc = np.clip(gains - Htot * (cs - cl.te), 0, None)
    r = dict(P=P, Qh=np.tile((qh / P["nz"])[:, None], (1, P["nz"])), Qc=np.tile((qc / P["nz"])[:, None], (1, P["nz"])),
             lts=ctx.sched["lights"], eqp=ctx.sched["equip"])
    fm = S.frame_mass(b, P, x, ctx.frames)
    c = lca.evaluate_carbon(b, x, cl, r, None, None, frame=dict(mass_kg=fm), scen=scen)
    return dict(WLC=c["WLC"], LCC=c["LCC"], upfront=c["upfront"])
