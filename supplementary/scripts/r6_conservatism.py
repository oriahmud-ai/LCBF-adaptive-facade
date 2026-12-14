"""R6: mechanism of the carbon penalty of uncertainty-aware (UA) constraints (Finding 4), from archived B1 incumbents
(outputs/<case>/optimisation_v3/b1_results.json, NSGA-II, 30 seeds, physics re-simulated) and conformal margins
(surrogate_results.json). For each building: median design vectors of plain and UA incumbents, the physics slack of each
constraint g_j at the incumbents (negative = inside the limit), the conformal margin q_j relative to the constraint scale,
and the WLC penalty. 'Margin-to-slack ratio' q_j / |median plain slack_j| > 1 indicates that the margin forces the search away
from the active constraint."""
from common import *
res = {}
for case in CASES:
    B = json.load(open(f"{OUT}/{case.lower()}/optimisation_v3/b1_results.json")); S = json.load(open(f"{OUT}/{case.lower()}/optimisation_v3/surrogate_results.json"))
    CS.EPW[case] = HIST[case]; b, _, _ = CS.setup(case); names = [s[0] for s in M.var_spec(b)]
    lim = B["limits"]; q = S["margins90"]
    out = {"limits": lim, "margins90": {k: q[k] for k in ("overheat_h", "fglare", "LCC", "WLC")}}
    for mode in ("plain", "UA"):
        runs = B[mode]["runs"]["NSGA-II"]
        V = np.array([r["v"] for r in runs]); ph = [r["phys"] for r in runs]
        slack = {j: [p[j] - (lim[j] if j != "fglare" else max(0.05, lim[j])) for p in ph] for j in ("overheat_h", "fglare", "LCC")}
        out[mode] = dict(median_v=dict(zip(names, np.median(V, 0).round(4).tolist())), WLC_median=float(np.median([r["final_WLC"] for r in runs])),
                         phys_WLC_median_before_repair=float(np.median([p["WLC"] for p in ph])), n_feasible=int(sum(r["feasible"] for r in runs)),
                         slack_median={j: float(np.median(v)) for j, v in slack.items()},
                         overheat_median=float(np.median([p["overheat_h"] for p in ph])), LCC_median=float(np.median([p["LCC"] for p in ph])),
                         E_net_median=float(np.median([p["E_net"] for p in ph])), upfront_median=float(np.median([p["upfront"] for p in ph])))
    out["UA_penalty_pct"] = 100 * (out["UA"]["WLC_median"] / out["plain"]["WLC_median"] - 1)
    out["margin_to_constraint_scale"] = {"overheat_h": q["overheat_h"] / lim["overheat_h"], "LCC": q["LCC"] / lim["LCC"]}
    res[case] = out
    print(case, "penalty %.2f%%" % out["UA_penalty_pct"], "q/limit oh %.3f LCC %.3f" % (out["margin_to_constraint_scale"]["overheat_h"], out["margin_to_constraint_scale"]["LCC"]))
    for mode in ("plain", "UA"): print("  ", mode, out[mode]["WLC_median"], out[mode]["n_feasible"], out[mode]["slack_median"], "oh", round(out[mode]["overheat_median"]), "Enet", round(out[mode]["E_net_median"], 1), out[mode]["median_v"])
json.dump(res, open("results/r6_conservatism.json", "w"), indent=1, default=float)
