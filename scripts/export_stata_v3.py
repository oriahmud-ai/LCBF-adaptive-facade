"""CSV inputs for the Stata v3 verification and the Python reference values (stats_v3.json, b4, recalibration)."""
import os, json, numpy as np, pandas as pd, sys
sys.path.insert(0, os.path.dirname(__file__))
from lcbf_mc import OUT
VD = os.path.join(os.path.dirname(OUT), "verification", "stata_v3"); os.makedirs(VD, exist_ok=True); ref = {}
for case in ("Harare", "Regensburg", "Xian"):
    d = os.path.join(OUT, case.lower(), "optimisation_v3"); cd = os.path.join(VD, case.lower()); os.makedirs(cd, exist_ok=True); ref[case] = {}
    fn = os.path.join(d, "b1_results.json")
    if os.path.exists(fn):
        B = json.load(open(fn)); rows = []
        for a in ("NSGA-II", "GA", "DE", "PSO", "SA", "Random"):
            for q in B["UA"]["runs"][a]:
                f = q.get("final_WLC")
                # rank-preserving code for infeasible runs: 1e9 (ranked behind every feasible run, as +inf in Python)
                rows.append(dict(alg=a, seed=q["seed"], feasible=int(f is not None), wlc_inf=f if f is not None else 1e9, wlc_raw=f if f is not None else q["phys"]["WLC"]))
        pd.DataFrame(rows).to_csv(os.path.join(cd, "b1_runs.csv"), index=False)
        st = json.load(open(os.path.join(d, "stats_v3.json")))["B1"]
        ref[case]["b1"] = dict(kruskal_p=st["kruskal_p"], pairwise=st["pairwise"], kruskal_p_raw=st["sensitivity_raw_WLC"]["kruskal_p"])
    fn = os.path.join(d, "b4_results.json")
    if os.path.exists(fn):
        B = json.load(open(fn)); rows = []
        for r in B["runs"]:
            for order in ("surrogate", "physics"):
                for a, q in r[order].items(): rows.append(dict(seed=r["seed"], order=order, alpha=float(a), l1=q["L1"], l1agg=q.get("L1_agg"), ec=q["ec"], wlc=q["WLC"]))
        pd.DataFrame(rows).to_csv(os.path.join(cd, "b4_runs.csv"), index=False)
        ref[case]["b4"] = {k: dict(p=v["p_L1"], holm=v.get("holm_p_L1")) for k, v in B["tests"].items()}
# Regensburg recalibration: monthly 2018 predictions of every structure (p = 0, out of sample)
R = json.load(open(os.path.join(OUT, "regensburg", "recal_v3", "recal_results.json"))); rows = []
for k, s in R["structures"].items():
    for o in ("heat", "cool"):
        for i in range(12): rows.append(dict(set=k, out=o, month=i + 1, meas=R["measured"]["2018"][o][i], sim=s["pred_2018"][o][i]))
        ref.setdefault("Regensburg", {})[f"{k}_{o}"] = {q: s["gof_2018"][o][q] for q in ("NMBE", "CVRMSE", "R2")}
pd.DataFrame(rows).to_csv(os.path.join(VD, "regensburg", "recal_2018.csv"), index=False)
X = json.load(open(os.path.join(OUT, "xian", "recal_v3", "recal_results.json"))); rows = []
for vk, v in X["variants"].items():
    for i in range(12): rows.append(dict(variant=vk, month=i + 1, meas=X["measured"][i], loo=v["lomo_pred"][i]))
    ref.setdefault("Xian", {})[vk] = {q: v["lomo"][q] for q in ("NMBE", "CVRMSE", "R2")}
pd.DataFrame(rows).to_csv(os.path.join(VD, "xian", "lomo.csv"), index=False)
json.dump(ref, open(os.path.join(VD, "python_reference.json"), "w"), indent=1, default=float); print("exported", VD)
