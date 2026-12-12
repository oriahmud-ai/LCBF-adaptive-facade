"""Inputs for the MATLAB v3 verification: Eq. (10) hourly records, conformal margins, FORM parameters."""
import os, sys, json, pickle, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from lcbf_mc import OUT, structure as S
from case_setup import setup
VD = os.path.join(os.path.dirname(OUT), "verification", "matlab_v3")
for case in ("Harare", "Regensburg", "Xian"):
    d = os.path.join(OUT, case.lower(), "optimisation_v3"); cd = os.path.join(VD, case.lower()); os.makedirs(cd, exist_ok=True)
    # FORM (louvre load case) with the designed section
    b, _, _ = setup(case); dd = S.design(case, b["storey_h"], b["floors"], "louvre"); sec, c = dd["section"], dd["checks"]; wk = S.WIND[case]["wk"]
    sr = json.load(open(os.path.join(OUT, "structure_v3", "struct_results.json")))["cases"][case]["louvre"]
    json.dump(dict(label=f"{case} louvre {sec['name']}", W=sec["W"], mw=c["m_unit"], mg=c["m_dead"], mu_fy=S.F_O * 1.10, cov_fy=0.06, mu_theta=1.0, cov_theta=0.10,
                   mu_w=wk / (1 - 0.45 * 0.25), cov_w=0.25, beta_python=sr["FORM"]["beta"], beta_mc_python=sr["MC"]["beta"]), open(os.path.join(cd, "form.json"), "w"), indent=1)
    # Eq. (10): hourly records of the NSGA-II B4 incumbent
    fz = os.path.join(d, "control_records.npz"); fj = os.path.join(d, "control_records.json")
    if os.path.exists(fz):
        Z = np.load(fz); J = json.load(open(fj))["designs"]["NSGA-II"]; a = "NSGA-II"
        facs = sorted({k.split("__")[2] for k in Z.files if k.startswith(f"{a}__tint__")})
        sys.argv = [sys.argv[0], case]
        import importlib, optimise_v3 as O; importlib.reload(O)
        from lcbf_mc import evaluate as EV, model as M_
        _, rs = EV.evaluate(O.ctx(), M_.vec_to_x(O.ctx().b, np.array(J["v"], float)), return_sim=True)
        areas = {f: v["area_m2"] for f, v in rs["actuator_facades"].items()}   # window area per facade
        rows = []
        for f in facs:
            A = areas[f]; rows.append(np.r_[A, 1, 1, Z[f"{a}__tint__{f}"], Z[f"{a}__louv__{f}"].astype(float)])
        np.savetxt(os.path.join(cd, "eq10_record.csv"), np.array(rows), delimiter=",", fmt="%.6g")
        ph = J["phys"]; json.dump({k: ph[k] for k in ("L1", "L2", "L1_agg", "L2_agg", "ec_changes", "louvre_moves")}, open(os.path.join(cd, "eq10_ref.json"), "w"))
    # conformal margins of the constrained outputs
    fs = os.path.join(d, "surrogates.pkl")
    if os.path.exists(fs):
        sys.argv = [sys.argv[0], case]
        import importlib, optimise_v3 as O; importlib.reload(O)
        df, names, _ = O.load_data(); X = df[names].values; tr, sel, cal, te = O.partition(); import __main__; __main__.RS = O.RS; su = pickle.load(open(fs, "rb"))
        rows = []; ref = {}
        for j, o in enumerate(("fglare", "overheat_h", "LCC", "WLC"), 1):
            m = su["models"][o]
            for s_, idx in ((1, cal), (2, te)):
                for i, yh in zip(idx, m.predict(X[idx])): rows.append([s_, df[o].values[i], yh, j])
            sr2 = json.load(open(os.path.join(d, "surrogate_results.json"))); ref[o] = dict(margin=sr2["margins90"][o], coverage=sr2["one_sided_coverage_test"][o])
        np.savetxt(os.path.join(cd, "conformal.csv"), np.array(rows), delimiter=",", fmt="%.10g"); json.dump(ref, open(os.path.join(cd, "conformal_ref.json"), "w"))
print("exported", VD)
