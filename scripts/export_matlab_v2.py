"""Identical inputs for the independent MATLAB re-implementation (v2 data, three cases).
Writes verification/matlab_v2/<case>/{frame.json, rc_zone.json, rc_zone_hourly.csv, dataset_600.csv, surrogate_split.csv, design_vars.json}
and a python_reference.json with the Python values that MATLAB must reproduce.
Usage: python3 export_matlab_v2.py CASE"""
import warnings; warnings.filterwarnings("ignore")
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
CASE = sys.argv[1]; sys.argv = [sys.argv[0], CASE]
import optimise_v2 as O
from lcbf_mc import model as M, fast, structure as S, OUT

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ED = os.path.join(ROOT, "verification", "matlab_v2", CASE.lower()); os.makedirs(ED, exist_ok=True)
c = O.ctx(); b = c.b; d = c.frames["louvre"]; H, n = b["storey_h"], b["floors"]
res = S.opensees_frame(H, n, 5, d["section"], S.WIND[CASE]["wk"], S.DEAD["louvre"])
json.dump(dict(H=H, n_storeys=n, n_posts=5, spacing=S.SPACING, E=S.E_AL, G=S.G_AL, section=d["section"], rail=S.RAIL, wk=S.WIND[CASE]["wk"],
               qd=S.DEAD["louvre"], ecc=0.10, rails_per_storey=2, opensees=res, form=d["form"], m_unit=d["checks"]["m_unit"], m_dead=d["checks"]["m_dead"],
               F_O=S.F_O), open(os.path.join(ED, "frame.json"), "w"), indent=1, default=float)
x = M.as_drawn(b); r = fast.simulate(b, x, c.cl, calib=b["calib"], sched=c.sched)
P = r["P"]; zi = P["win"][0][0]; I = r["_inputs"]
sl = lambda a: np.ascontiguousarray(a[:, zi:zi + 1]) if np.ndim(a) == 2 else np.array([a[zi]])
args = (I["te"], I["tg"], sl(I["phi_ia"]), sl(I["phi_st"]), sl(I["phi_m"]), sl(I["Htrw"]), sl(I["Htrem"]), sl(I["Htrms"]), sl(I["Htris"]),
        sl(I["Hve"]), sl(I["Hg"]), sl(I["Cm"]), np.zeros((1, 1)), sl(I["hsp"]), sl(I["csp"]))
Qh, Qc, Ta, Top = fast._rc(*args, True, np.array([20.0]))
Qh, Qc, Ta, Top = fast._rc(*args, True, Ta[-1].copy())
pd.DataFrame(dict(te=I["te"], tg=I["tg"], phi_ia=args[2][:, 0], phi_st=args[3][:, 0], phi_m=args[4][:, 0], Hve=args[9][:, 0], hsp=args[13][:, 0], csp=args[14][:, 0],
                  py_Qh=Qh[:, 0], py_Qc=Qc[:, 0], py_Ta=Ta[:, 0])).to_csv(os.path.join(ED, "rc_zone_hourly.csv"), index=False)
json.dump(dict(zone=P["zs"][zi]["name"], Htrw=float(args[5][0]), Htrem=float(args[6][0]), Htrms=float(args[7][0]), Htris=float(args[8][0]), Hg=float(args[10][0]),
               Cm=float(args[11][0]), note="two passes: pass 1 from 20 C, pass 2 from final air temperature of pass 1 (as in fast.simulate); isolated zone (no inter-zone coupling)"),
          open(os.path.join(ED, "rc_zone.json"), "w"), indent=1)
names, _ = O.names_types()
df = pd.read_csv(os.path.join(OUT, CASE.lower(), "optimisation_v2", "dataset_600.csv")); df.to_csv(os.path.join(ED, "dataset_600.csv"), index=False)
json.dump(names, open(os.path.join(ED, "design_vars.json"), "w"))
idx = np.random.default_rng(0).permutation(600); pd.DataFrame(dict(idx=idx, set=["train"] * 450 + ["test"] * 150)).to_csv(os.path.join(ED, "surrogate_split.csv"), index=False)
tr, te = O.partition(600); assert (np.sort(tr) == np.sort(idx[:450])).all(), "partition differs from optimise_v2.partition"
sr = json.load(open(os.path.join(OUT, CASE.lower(), "optimisation_v2", "surrogate_results.json")))
json.dump(dict(form_beta=d["form"]["beta"], opensees_Mmax=res["Mmax"], opensees_dmax=res["dmax"], rc_Qh_kWh=float(Qh.sum() / 1000), rc_Qc_kWh=float(Qc.sum() / 1000),
               surrogate_R2={o: {k: v["R2"] for k, v in sr["holdout"][o].items()} for o in ("WLC", "LCC", "UDI", "overheat_h", "L1")}),
          open(os.path.join(ED, "python_reference.json"), "w"), indent=1, default=float)
print("exported", ED)
