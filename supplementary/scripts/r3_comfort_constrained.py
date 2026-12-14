"""R3: comfort-constrained carbon optimisation on the archived full-physics designs (typical-year weather):
1,200 Latin-hypercube designs + 300 boundary designs per building (dataset_1200.csv, dataset_boundary.csv).
Base constraints are those of Eq. (12): f_glare <= max(0.05, f_glare,0), H_oh <= H_oh,0, LCC <= 1.3 LCC_0 (beta >= 3.8 holds by
construction). The minimum-WLC design is then found under progressively stricter indoor-environment requirements, and the
'price of comfort' is the increase in WLC, delivered energy (EUI) and LCC relative to the minimum under the base constraints.
Also: the four-objective non-dominated set [EUI, WLC, D_visual = 1 - UDI, D_thermal = H_oh] (Eq. 21)."""
from common import *
import pandas as pd
def nondom(F):
    n = len(F); keep = np.ones(n, bool)
    for i in range(n):
        if not keep[i]: continue
        dom = np.all(F <= F[i], 1) & np.any(F < F[i], 1)
        if dom.any(): keep[i] = False
    return keep
res = {}
for case in CASES:
    ref = json.load(open(f"{OUT}/{case.lower()}/optimisation_v3/reference.json"))
    r0 = final_designs(case)["D0"]["r"]
    d = pd.concat([pd.read_csv(f"{OUT}/{case.lower()}/optimisation_v3/dataset_1200.csv"), pd.read_csv(f"{OUT}/{case.lower()}/optimisation_v3/dataset_boundary.csv")], ignore_index=True)
    g0, h0, l0, u0 = r0["fglare"], r0["overheat_h"], r0["LCC"], r0["UDI"]
    base = (d.fglare <= max(0.05, g0)) & (d.overheat_h <= h0) & (d.LCC <= 1.3 * l0)
    def best(mask):
        m = base & mask
        if not m.any(): return None
        i = d.loc[m, "WLC"].idxmin(); r = d.loc[i]
        return dict(n_feasible=int(m.sum()), WLC=float(r.WLC), WLC_whole=float(r.WLC_whole), EUI=float(r.eui_kwh_m2), LCC=float(r.LCC), UDI=float(r.UDI), fglare=float(r.fglare), overheat_h=float(r.overheat_h),
                    ec=int(r.ec), louvre=int(r.louvre), hood=float(r.hood), roof_pv=float(r.roof_pv), bipv=float(r.bipv), g1=float(r.g1), g2=float(r.g2), L1=float(r.L1))
    b0 = best(pd.Series(True, index=d.index))
    out = dict(D0=dict(WLC=r0["WLC"], UDI=u0, fglare=g0, overheat_h=h0, LCC=l0, EUI=r0["eui_kwh_m2"]), n_total=len(d), base=b0, sweeps={})
    sw = {}
    sw["UDI_min"] = {f"{u:.2f}": best(d.UDI >= u) for u in np.round(np.arange(0.50, 0.90, 0.025), 3)}
    sw["fglare_max"] = {f"{g:.3f}": best(d.fglare <= g) for g in (0.05, 0.04, 0.03, 0.02, 0.01, 0.005, 0.0)}
    sw["overheat_frac_of_D0"] = {f"{k:.2f}": best(d.overheat_h <= k * h0) for k in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3)}
    strict = (d.UDI >= max(u0, 0.0)) & (d.fglare <= 0.01) & (d.overheat_h <= 0.8 * h0)
    sw["combined_strict"] = best(strict)
    out["sweeps"] = sw
    F = d.loc[base, ["eui_kwh_m2", "WLC", "UDI", "overheat_h"]].values.copy(); F[:, 2] = 1 - F[:, 2]
    nd = nondom(F)
    idx = d.index[base][nd]
    out["pareto4"] = dict(n_feasible=int(base.sum()), n_nondominated=int(nd.sum()),
                          points=d.loc[idx, ["eui_kwh_m2", "WLC", "UDI", "overheat_h", "fglare", "ec", "louvre", "roof_pv"]].round(5).values.tolist(),
                          feasible_points=d.loc[base, ["eui_kwh_m2", "WLC", "UDI", "overheat_h", "ec", "louvre"]].round(5).values.tolist(),
                          spearman_WLC_UDI_on_front=float(pd.Series(F[nd, 1]).corr(pd.Series(1 - F[nd, 2]), method="spearman")),
                          spearman_WLC_EUI_on_front=float(pd.Series(F[nd, 1]).corr(pd.Series(F[nd, 0]), method="spearman")),
                          spearman_WLC_Hoh_on_front=float(pd.Series(F[nd, 1]).corr(pd.Series(F[nd, 3]), method="spearman")))
    res[case] = out
    print(case, "base", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in b0.items()})
    for k, v in sw.items():
        if isinstance(v, dict) and "WLC" not in v:
            print(" ", k, {kk: (None if vv is None else (round(vv["WLC"], 1), round(vv["UDI"], 3), vv["n_feasible"])) for kk, vv in v.items()})
        else: print(" ", k, None if v is None else {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})
    print("  pareto4", out["pareto4"]["n_feasible"], out["pareto4"]["n_nondominated"], out["pareto4"]["spearman_WLC_UDI_on_front"], out["pareto4"]["spearman_WLC_EUI_on_front"], out["pareto4"]["spearman_WLC_Hoh_on_front"])
json.dump(res, open("results/r3_comfort_constrained.json", "w"), indent=1, default=float)
