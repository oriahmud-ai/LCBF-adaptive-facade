"""Computational efficiency and scalability of the LCBF loop (from logged timings + a timed surrogate call).
Output: outputs/efficiency_v4.json"""
import os, sys, json, time, pickle, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from lcbf_mc import OUT
import optimise_v3 as O
import __main__; __main__.RS = O.RS
R = {}
for case in ("harare", "regensburg", "xian"):
    lr = json.load(open(os.path.join(OUT, case, "correction_v2", "learn_results.json")))["timing"]
    dm = json.load(open(os.path.join(OUT, case, "optimisation_v3", "dataset_meta.json")))
    S = pickle.load(open(os.path.join(OUT, case, "optimisation_v3", "surrogates.pkl"), "rb"))
    import pandas as pd
    X = pd.read_csv(os.path.join(OUT, case, "optimisation_v3", "dataset_1200.csv"))
    t = {}
    names = S["names"]; V = X[list(names)].values[:200]; Vb = np.repeat(V, 25, axis=0)
    O.CASE = case.capitalize() if case != "xian" else "Xian"
    for name, m in S["models"].items():
        try:
            t0 = time.perf_counter(); m.predict(Vb); t[name] = (time.perf_counter() - t0) / len(Vb)
        except Exception as e: t[name] = f"not timed: {type(e).__name__}: {e}"[:120]
    b1_evals = 30 * 6 * 1e4
    R[case] = dict(t_eplus_s=lr["t_eplus_mean"], t_corrected_rc_s=lr["t_fast_mean"], t_dataset_per_design_s=dm.get("t_per_eval_s"),
                   speedup_rc_vs_eplus=lr["t_eplus_mean"] / lr["t_fast_mean"], surrogate_s_per_design=t,
                   b1_surrogate_evaluations=b1_evals, b1_equivalent_eplus_days=b1_evals * lr["t_eplus_mean"] / 86400)
    print(case, {k: v for k, v in R[case].items() if k != "surrogate_s_per_design"}, list(t.items())[:3])
ifc = json.load(open(os.path.join(OUT, "ifc_interop_v3", "report.json")))
R["ifc_models"] = [dict(model=r["model"], entities=r["entities"], bytes=r["bytes"], t_import_s=r["import_summary"]["t_import_s"]) for r in ifc]
json.dump(R, open(os.path.join(OUT, "efficiency_v4.json"), "w"), indent=1, default=float)
