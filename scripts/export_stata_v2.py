"""CSV inputs for the Stata v2 verification (three buildings, 30 seeds) and the Python reference values to compare."""
import os, json, numpy as np, pandas as pd, sys
sys.path.insert(0, os.path.dirname(__file__))
from lcbf_mc import OUT, stats as ST
VD = os.path.join(os.path.dirname(OUT), "verification", "stata_v2"); os.makedirs(VD, exist_ok=True)
ref = {}
for case in ("Harare", "Regensburg", "Xian"):
    d = os.path.join(OUT, case.lower(), "optimisation_v2"); cd = os.path.join(VD, case.lower()); os.makedirs(cd, exist_ok=True); ref[case] = {}
    fn = os.path.join(d, "b1_results.json")
    if os.path.exists(fn):
        B = json.load(open(fn)); rows = []
        for a in ("NSGA-II", "GA", "DE", "PSO", "SA", "Random"):
            for q in B["UA"]["runs"][a]:
                rows.append(dict(alg=a, seed=q["seed"], wlc=q["final_WLC"] if q.get("final_WLC") is not None else q["phys"]["WLC"]))
        pd.DataFrame(rows).to_csv(os.path.join(cd, "b1_runs.csv"), index=False)
        ref[case]["b1"] = dict(kruskal_p=B["kruskal_p"], holm={a: B["UA"]["summary"][a].get("holm_p") for a in B["UA"]["summary"]}, raw_p={a: B["UA"]["summary"][a].get("p") for a in B["UA"]["summary"]})
    fn = os.path.join(d, "b4_results.json")
    if os.path.exists(fn):
        B = json.load(open(fn)); rows = []
        for r in B["runs"]:
            for order in ("surrogate", "physics"):
                for a, q in r[order].items(): rows.append(dict(seed=r["seed"], order=order, alpha=float(a), l1=q["L1"], ec=q["ec"], wlc=q["WLC"]))
        pd.DataFrame(rows).to_csv(os.path.join(cd, "b4_runs.csv"), index=False)
        ref[case]["b4"] = {k: dict(p=v["p_L1"], holm=v["holm_p_L1"]) for k, v in B["tests"].items()}
# calibration series (monthly) with the Python goodness of fit
R = json.load(open(os.path.join(OUT, "regensburg", "calibration", "bayes_results.json"))); rows = []
for key in ("calibration_2017", "validation_2018"):
    for o in ("heat", "cool"):
        q = R[key][o]
        for i in range(12): rows.append(dict(set=key, out=o, month=i + 1, meas=q["meas"][i], sim=q["sim_mean"][i]))
        ref.setdefault("Regensburg", {})[f"{key}_{o}"] = {k: q["gof"][k] for k in ("NMBE", "CVRMSE", "R2")}
pd.DataFrame(rows).to_csv(os.path.join(VD, "regensburg", "calib_monthly.csv"), index=False)
X = json.load(open(os.path.join(OUT, "xian", "calibration", "bayes_results.json"))); rows = []
for i in range(12): rows.append(dict(month=i + 1, meas=X["measured"][i], cal=X["calibrated"]["sim_mean"][i], loo=X["loo_cv"]["sim_mean"][i]))
pd.DataFrame(rows).to_csv(os.path.join(VD, "xian", "calib_monthly.csv"), index=False)
ref.setdefault("Xian", {}).update(calibrated={k: X["calibrated"]["gof"][k] for k in ("NMBE", "CVRMSE", "R2")}, loo={k: X["loo_cv"]["gof"][k] for k in ("NMBE", "CVRMSE", "R2")})
json.dump(ref, open(os.path.join(VD, "python_reference.json"), "w"), indent=1, default=float); print("exported", VD)
