"""Re-simulate every B1 incumbent and record constraint margins (g <= 0 feasible): fglare, overheating, LCC cap."""
import sys, json, os, numpy as np
CASE = sys.argv[1]; sys.argv = ["x", CASE]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import optimise as O
b = json.load(open(O.OD + "/b1_results.json")); x0, r0 = O.ref(); out = dict(LCC_cap=1.3 * r0["LCC"], overheat_ref=r0["overheat_h"], runs=[])
for a, L in b["runs"].items():
    for q in L:
        r = O.phys(np.array(q["x"])); g = O.constraints(r, r0)
        out["runs"].append(dict(alg=a, seed=q["seed"], WLC=r["WLC"], g_glare=g[0], g_overheat=g[1], g_LCC=g[2], g_LCC_pct_of_cap=100 * g[2] / out["LCC_cap"]))
viol = [r for r in out["runs"] if max(r["g_glare"], r["g_overheat"], r["g_LCC"]) > 0]
out["n_violating"] = len(viol); out["max_LCC_violation_pct"] = max([r["g_LCC_pct_of_cap"] for r in viol], default=0.0)
out["max_overheat_violation_h"] = max([r["g_overheat"] for r in viol], default=0.0)
json.dump(out, open(O.OD + "/b1_constraint_margins.json", "w"), indent=1, default=float)
print(CASE, out["n_violating"], "of", len(out["runs"]), "violate; max LCC excess %", round(out["max_LCC_violation_pct"], 2), "max overheat excess h", round(out["max_overheat_violation_h"], 1))
