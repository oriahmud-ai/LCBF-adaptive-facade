"""EN 15978 module reporting, carbon payback and sensitivity of the reported designs (v3).
For each building and design in optimisation_v3/designs.json (D0, D0_ECL, O1, O2, B1_best, B4 ...):
  * modules A1-A3, A4, A5, B4, B6, C3-C4 (C1-C2 not modelled), D (reported separately, not netted), for the
    incremental scope (components a design adds) and the whole-building scope (adds existing/drawn fabric);
  * carbon payback year of each design against D0: first year in which the cumulative operational saving
    sum_y [B6_y(D0) - B6_y(x)] covers the cumulative added embodied carbon (A1-A5 at installation and replacement, C at
    the end of each cycle) - for each grid pathway (static, moderate, deep);
  * sensitivity of WLC to the grid pathway and to the service lives of EC glazing (15/20/30/40 a), controllers
    (10/15/20 a) and PV (25/30/35 a).
Usage: python3 wlc_v3.py CASE   -> outputs/<case>/wlc_v3/wlc_results.json"""
import warnings; warnings.filterwarnings("ignore")
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
CASE = sys.argv[1]; sys.argv = [sys.argv[0], CASE]
import optimise_v3 as O
from lcbf_mc import model as M, evaluate as EV, lca, structure as S, OUT

OD = os.path.join(OUT, CASE.lower(), "wlc_v3"); os.makedirs(OD, exist_ok=True)
SCEN = ("static", "moderate", "deep")


def carbon(x, scen="moderate", ov=None):
    c = O.ctx(); b = c.b
    out, r = EV.evaluate(c, x, return_sim=True)
    Qh, Qc, _, _ = EV.corrected(c, x, r); fm = S.frame_mass(b, r["P"], x, c.frames)
    return lca.evaluate_carbon(b, x, c.cl, r, Qh, Qc, frame=dict(mass_kg=fm), scen=scen, ov=ov)


def payback(cx, c0):
    sav = np.cumsum(c0["B6_y"] - cx["B6_y"]); emb = np.cumsum(cx["emb_y"] - c0["emb_y"])
    net = sav - emb
    if emb[-1] <= 0 and sav[0] >= 0: return 0
    idx = np.where(net >= 0)[0]
    # first year after which the balance stays non-negative
    for i in idx:
        if (net[i:] >= -1e-9).all(): return int(i + 1)
    return None


def modules(c):
    return dict(A1_A3=c["A1_A3"], A4=c["A4"], A5=c["A5"], B4=c["B4"], B6=c["B6"], C3_C4=c["C"], D=c["D_increment"],
                WLC_incremental=c["WLC_increment"],
                base_A1_A3=c["base_A1_A3"], base_A4_A5=c["base_A1_A5"] - c["base_A1_A3"], base_B4=c["base_B4"], base_C3_C4=c["base_C"], base_D=c["D_base"],
                WLC_whole=c["WLC_whole"])


def main():
    d = json.load(open(os.path.join(O.OD, "designs.json"))); b = O.ctx().b
    X = {k: M.vec_to_x(b, np.array(v["v"])) for k, v in d.items()}
    res = dict(case=CASE, scope_reported="whole" if b.get("scope") == "whole" else "incremental", designs={}, note="C1-C2 (deconstruction, transport to EoL) not modelled; D not netted")
    base = {s: carbon(X["D0"], s) for s in SCEN}
    for k, x in X.items():
        rk = {}
        for s in SCEN:
            c = carbon(x, s); rk[s] = dict(modules=modules(c), payback_years=payback(c, base[s]) if k != "D0" else None,
                                           B6_y=np.round(c["B6_y"], 4).tolist(), emb_y=np.round(c["emb_y"], 4).tolist())
        sens = {}
        for nm, vals in (("life_ec", (15, 20, 30, 40)), ("life_controller", (10, 15, 20)), ("life_pv", (25, 30, 35))):
            sens[nm] = {str(v): float(carbon(x, "moderate", {nm: v})["WLC"]) for v in vals}
        rk["service_life_sensitivity_WLC"] = sens
        res["designs"][k] = rk
        print(CASE, k, "WLC inc %.1f whole %.1f" % (rk["moderate"]["modules"]["WLC_incremental"], rk["moderate"]["modules"]["WLC_whole"]),
              "payback", {s: rk[s]["payback_years"] for s in SCEN}, flush=True)
    json.dump(res, open(os.path.join(OD, "wlc_results.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
