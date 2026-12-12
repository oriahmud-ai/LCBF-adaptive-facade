"""Bounding check of the EC visible-transmittance scaling used in radiance_metrics.py.
The explicit dark-state run (radiance_results.json -> ec_scaling_check) showed that scaling the clear-state daylight
coefficients by VT overestimates tinted-state illuminance by the factor kappa = scaled/explicit (1.46-1.70).
Here every tinted-state hour (state 1 and 2) is divided by kappa (assumed to hold for the intermediate state too, which
was not simulated explicitly) and the metrics are recomputed. Output: radiance/ec_bound.json
Usage: python3 radiance_ec_bound.py CASE"""
import warnings; warnings.filterwarnings("ignore")
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
CASE = sys.argv[1]; sys.argv = [sys.argv[0], CASE]
import radiance_metrics as RM
from lcbf_mc import model as M, fast
from lcbf_mc.idf import window_states
from case_setup import setup
from run_radiance import ZONES, design

res0 = json.load(open(os.path.join(RM.OD, "radiance_results.json")))
b, epw, cal = setup(CASE); out = {}
for name, v in res0.items():
    kap = v["ec_scaling_check"]["mean_ratio_scaled_over_explicit"]
    x = design(name); cl = fast.Climate(b, epw); P = fast.build(b, x, cl, cal)
    vt = np.array([s[1] for s in window_states(b, x)[:3]])
    if vt.min() > 0.5: continue
    ctxs = M.xian_schedules(cl.start_day) if b["use"] == "residential" else M.office_schedules(b, cl.start_day)
    r = fast.simulate(b, x, cl, calib=cal, sched=ctxs); occh = r["occh"]
    tint, louv = RM.control_states(b, x, cl, P, ctxs["occ"])
    zr = {}
    for zn in ZONES[CASE]:
        d = np.load(os.path.join(RM.OD, name, f"{zn}.npz"))
        facs = sorted({k.split("_")[1] for k in d.files if k.startswith("E_")}); E = 0
        for f in facs:
            t = np.asarray(tint.get(f, np.zeros(8760, int))); l = np.asarray(louv.get(f, np.zeros(8760, int)))
            ratio = (vt[t] / vt[0] / np.where(t > 0, kap, 1.0)).astype(np.float32)
            E = E + np.where(l[:, None] > 0, d[f"E_{f}_1"], d[f"E_{f}_0"]) * ratio[:, None]
        zr[zn] = RM.daylight_metrics(E, d["Edirect"], occh)
    mean = {k: float(np.mean([z[k] for z in zr.values()])) for k in ("UDI", "sDA300_50", "fglare_DGPs040")}
    out[name] = dict(kappa=kap, corrected=mean, original={k: v["mean_over_zones"][k] for k in mean})
    print(CASE, name, round(kap, 2), {k: (round(out[name]["original"][k], 3), round(mean[k], 3)) for k in mean}, flush=True)
json.dump(out, open(os.path.join(RM.OD, "ec_bound.json"), "w"), indent=1)
