"""R1: carbon break-even analysis of adaptive facade measures (new Section 2.7 / 4.10 of the revised manuscript).
Inputs: archived year-resolved operational (B6_y) and embodied (emb_y) carbon of every reported design under the three grid
pathways (outputs/<case>/wlc_v3/wlc_results.json, typical-year weather), and the unchanged LCA inventory of the library
(embodied carbon does not depend on weather; it is re-evaluated only to vary service lives and the study period).

  dC_WLC(T) = dC_emb + dC_rep(T) + dC_maint(T) + dC_EOL(T) - sum_{t<=T} dE_t EF_t           (Eq. 17)
  dE_t      = -(B6_t(x) - B6_t(D0)) / EF_t                                                  (net imported electricity saving)
  E_min(T)  = [dC_emb + dC_rep(T) + dC_EOL(T)] / sum_{t<=T} EF_t                              (Eq. 18, uniform saving)
  C_max(T)  = sum_{t<=T} dE_t EF_t                                                           (Eq. 19)
  delta*    : decarbonisation fraction of the grid factor at which dC_WLC(T) = 0 (linear in delta, Eq. 20)
All buildings are all-electric (heat pumps / split units; no gas carrier: B6_gas = 0 in every archived record), so the
multi-carrier form of Eq. (17) reduces to one carrier here; the code keeps the carrier sum for generality.
dC_maint is not modelled in the inventory (no maintenance datasets) and is set to 0; this is stated as a limitation."""
from common import *
import copy
OUTD = "results"; os.makedirs(OUTD, exist_ok=True)
SC = ("static", "moderate", "deep")

def efp(case, scen, T=60):
    return lca.ef_path(case, scen)[:T]

def delta_star(case, S_t, emb, T=60):
    g = lca.GRID[case]; y = lca.START + np.arange(T); yr = g["moderate"][0]
    w = np.clip((y - lca.START) / (yr - lca.START), 0, 1)
    a = (g["ef0"] * S_t[:T]).sum(); bb = (g["ef0"] * S_t[:T] * w).sum()
    return (a - emb) / bb if bb > 0 else np.nan

res = {}
for case in CASES:
    W = wlc_results(case)["designs"]; g = lca.GRID[case]
    r = {"ef0": g["ef0"], "pathways": {s: dict(target_year=(g[s][0] if s != "static" else None), target=(g[s][1] if s != "static" else g["ef0"]), sum_EF_60=float(efp(case, s).sum())) for s in SC}, "designs": {}}
    d0 = W["D0"]
    for k in W:
        if k == "D0": continue
        out = {}
        S_t = -(np.array(W[k]["static"]["B6_y"]) - np.array(d0["static"]["B6_y"])) / g["ef0"]       # kWh/m2 per year (saving > 0)
        demb = np.array(W[k]["moderate"]["emb_y"]) - np.array(d0["moderate"]["emb_y"])
        m = W[k]["moderate"]["modules"]; m0 = d0["moderate"]["modules"]
        comp = dict(dA1_A5=m["A1_A3"] + m["A4"] + m["A5"] - (m0["A1_A3"] + m0["A4"] + m0["A5"]), dB4=m["B4"] - m0["B4"], dC3_C4=m["C3_C4"] - m0["C3_C4"], dMaint=0.0)
        comp["dEmb_total"] = comp["dA1_A5"] + comp["dB4"] + comp["dC3_C4"]
        out["components_60a"] = comp
        out["mean_annual_saving_kWh_m2"] = float(S_t.mean()); out["year1_saving_kWh_m2"] = float(S_t[0])
        for s in SC:
            ef = efp(case, s); cum = np.cumsum(demb - S_t * ef)
            emb60 = demb.sum(); sav60 = (S_t * ef).sum()
            out[s] = dict(dWLC_60=float(cum[-1]), dWLC_60_pct_of_D0=float(100 * cum[-1] / sum(d0[s]["B6_y"])) if True else None,
                          E_min_60=float(emb60 / ef.sum()), ratio_saving_to_Emin=float((sav60 / ef.sum()) / (emb60 / ef.sum())) if emb60 > 0 else None,
                          C_emb_max_60=float(sav60), payback=W[k][s]["payback_years"],
                          curve=[float(v) for v in cum])
        out["delta_star_60"] = float(delta_star(case, S_t, demb.sum()))
        r["designs"][k] = out
    res[case] = r

# ---- service-life and study-period sensitivity (embodied re-evaluated with the unchanged inventory; operation from archive)
def embodied(c, x, T=60, ov=None):
    lca.T = T
    o, sim = EV.evaluate(c, x, ov=ov, return_sim=True)
    lca.T = 60
    return o["upfront"] + o["B4"] + o["C"]

sens = {}
for case in CASES:
    c = context(case, HIST[case]); fd = final_designs(case); W = wlc_results(case)["designs"]; g = lca.GRID[case]
    sens[case] = {}
    for k in ("D0_ECL", "O2", "B1_best", "O1"):
        x = fd[k]["x"]
        chk = embodied(c, x); arch = W[k]["moderate"]["modules"]
        e_arch = arch["A1_A3"] + arch["A4"] + arch["A5"] + arch["B4"] + arch["C3_C4"]
        S_t = -(np.array(W[k]["static"]["B6_y"]) - np.array(W["D0"]["static"]["B6_y"])) / g["ef0"]
        d = dict(check_embodied_reeval=chk, check_embodied_archive=e_arch)
        if x.get("ec"):
            d["life_ec"] = {}
            for L in (10, 15, 20, 25, 30, 40):
                e = embodied(c, x, ov={"life_ec": L, "life_controller": min(L, 15)})
                d["life_ec"][L] = {s: float(e - (S_t * efp(case, s)).sum()) for s in SC}
        d["study_period"] = {}
        for T in (10, 15, 20, 25, 30, 40, 50, 60):
            e = embodied(c, x, T=T)
            d["study_period"][T] = {s: float(e - (S_t[:T] * efp(case, s, T)).sum()) for s in SC}
        sens[case][k] = d
        print(case, k, "embodied re-eval %.2f archive %.2f" % (chk, e_arch), flush=True)

# ---- normalised decision boundary per m2 of adaptive glazing (EC + louvres package of D0_ECL)
norm = {}
for case in CASES:
    c = context(case, HIST[case]); fd = final_designs(case); W = wlc_results(case)["designs"]
    P = fast.build(c.b, fd["D0"]["x"], c.cl, c.b["calib"]); A = P["Af"].sum(); Aw = sum(w[3] for w in P["win"])
    comp = res[case]["designs"]["D0_ECL"]["components_60a"]
    norm[case] = dict(floor_area=float(A), glazing_area=float(Aw), glazing_to_floor=float(Aw / A),
                      emb_per_m2_glazing_60a=float(comp["dEmb_total"] * A / Aw),
                      saving_per_m2_glazing=float(res[case]["designs"]["D0_ECL"]["mean_annual_saving_kWh_m2"] * A / Aw),
                      ef0=lca.GRID[case]["ef0"])
res["_service_life_sensitivity"] = sens; res["_normalised_glazing"] = norm

# ---- R7: assessment-boundary audit (Finding 1 and 3)
bnd = {}
for case in CASES:
    W = wlc_results(case)["designs"]; m0 = W["D0"]["moderate"]["modules"]
    bnd[case] = {}
    for k in W:
        m = W[k]["moderate"]["modules"]
        base = m["WLC_whole"] - m["WLC_incremental"]
        bnd[case][k] = dict(incremental=m["WLC_incremental"], whole=m["WLC_whole"], base=base,
                            d_incremental_pct=100 * (m["WLC_incremental"] / m0["WLC_incremental"] - 1),
                            d_whole_pct=100 * (m["WLC_whole"] / m0["WLC_whole"] - 1),
                            d_base_vs_D0=base - (m0["WLC_whole"] - m0["WLC_incremental"]))
res["_boundary"] = bnd
json.dump(res, open(os.path.join(OUTD, "r1_breakeven.json"), "w"), indent=1, default=float)
for case in CASES:
    for k, v in res[case]["designs"].items():
        print(case, k, "S=%.2f kWh/m2a" % v["mean_annual_saving_kWh_m2"], "dEmb=%.1f" % v["components_60a"]["dEmb_total"],
              " ".join("%s:dWLC=%.1f Emin=%.2f pb=%s" % (s, v[s]["dWLC_60"], v[s]["E_min_60"], v[s]["payback"]) for s in SC), "delta*=%.2f" % v["delta_star_60"])
    for k, v in bnd[case].items(): print("  boundary", k, {kk: round(vv, 1) for kk, vv in v.items()})
print(json.dumps(norm, indent=1))
