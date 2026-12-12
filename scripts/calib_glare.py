"""Recalibrate the glare term of the façade controller (Eq. 9 glare override) against annual Radiance eye illuminance.
Proxy:  Ev_proxy(h) = k * vt * E_facade(h),  E_facade = POA irradiance x luminous efficacy (lm/W), DGPs = 6.22e-5 Ev + 0.184.
Radiance: eye point 1.2 m at the zone centroid facing the main window, two-phase daylight coefficients (run_radiance.py).
k is fitted (i) by least squares through the origin on occupied daylit hours and (ii) by matching the annual fraction of
occupied hours with DGPs > 0.40; (ii) is adopted because the controller acts on that threshold. Fit on D0 (clear glazing),
checked on D0_ECL (EC + louvres under control). Usage: python3 calib_glare.py CASE"""
import warnings; warnings.filterwarnings("ignore")
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from scipy.optimize import brentq
from lcbf_mc import model as M, fast, OUT
from lcbf_mc.idf import window_states
from case_setup import setup
from run_radiance import ZONES, design

CASE = sys.argv[1]; OD = os.path.join(OUT, CASE.lower(), "radiance")
b, epw, cal = setup(CASE); cl = fast.Climate(b, epw)
sched = M.xian_schedules(cl.start_day) if b["use"] == "residential" else M.office_schedules(b, cl.start_day)
occ = sched["occ"]; occh = (occ > 0) & (cl.ghi > 0)

def facade_E(x, P, zn):
    """Unshaded vertical façade illuminance (lux) seen through each window of the zone: {facade: array}."""
    i = [k for k, z in enumerate(P["zs"]) if z["name"] == zn][0]; out = {}
    for j, lab, az, Aw, wh in P["win"]:
        if j != i: continue
        beam, dif = cl.poa[az]; fb, fd = fast.hood_factors(cl, az, x.get("hood", 0.0), wh)
        out[lab] = (beam * fb + dif * fd) * cl.eff
    return out

res = {"zones": {}}
x0 = design("D0"); P0 = fast.build(b, x0, cl, cal); vt = np.array([s[1] for s in window_states(b, x0)[:3]])
pairs_r, pairs_p = [], []
for zn in ZONES[CASE]:
    d = np.load(os.path.join(OD, "D0", f"{zn}.npz"))
    facs = sorted({k.split("_")[1] for k in d.files if k.startswith("E_")})
    Ev_r = sum(d[f"E_{f}_0"][:, -1] for f in facs)
    Ef = facade_E(x0, P0, zn)
    Ep = np.max(np.array([vt[0] * Ef[f] for f in Ef]), axis=0)
    o = occh
    k_ls = float((Ev_r[o] * Ep[o]).sum() / (Ep[o] ** 2).sum())
    r = float(np.corrcoef(Ev_r[o], Ep[o])[0, 1])
    pairs_r.append(Ev_r[o]); pairs_p.append(Ep[o])
    res["zones"][zn] = dict(k_ls=k_ls, r_hourly=r, f_rad=float((6.22e-5 * Ev_r[o] + 0.184 > 0.40).mean()),
                            f_proxy_k035=float((6.22e-5 * 0.35 * Ep[o] + 0.184 > 0.40).mean()), Ev_rad_p95=float(np.quantile(Ev_r[o], 0.95)))
Er = np.concatenate(pairs_r); Ep = np.concatenate(pairs_p)
f_rad = float((6.22e-5 * Er + 0.184 > 0.40).mean())
k_ls = float((Er * Ep).sum() / (Ep ** 2).sum())
fk = lambda k: float((6.22e-5 * k * Ep + 0.184 > 0.40).mean()) - f_rad
if f_rad > 0:
    k_match = brentq(fk, 1e-4, 5.0, xtol=1e-5)
else:   # no exceedance in Radiance: smallest k that gives zero proxy exceedance
    k_match = float((0.40 - 0.184) / 6.22e-5 / max(Ep.max(), 1e-9))
res.update(k_ls=k_ls, k_match=float(k_match), k_old=0.35, f_rad=f_rad, f_proxy_old=fk(0.35) + f_rad, f_proxy_match=fk(k_match) + f_rad,
           r_hourly_all=float(np.corrcoef(Er, Ep)[0, 1]), n_hours=int(len(Er)), adopted="k_match")
# check on D0_ECL: Radiance under control vs proxy with the adopted k (states from the controller using that k)
b["glare_k"] = res["k_match"]; xe = design("D0_ECL"); Pe = fast.build(b, xe, cl, cal)
st, tint, louv = fast.controller(b, xe, cl, Pe, occ)
vte = np.array([s[1] for s in window_states(b, xe)[:3]]); chk = {}
for zn in ZONES[CASE]:
    p = os.path.join(OD, "D0_ECL", f"{zn}.npz")
    if not os.path.exists(p): continue
    d = np.load(p); facs = sorted({k.split("_")[1] for k in d.files if k.startswith("E_")})
    Ev = 0
    for f in facs:
        t = tint.get(f, np.zeros(8760, int)); l = louv.get(f, np.zeros(8760, int))
        Ev = Ev + np.where(l > 0, d[f"E_{f}_1"][:, -1], d[f"E_{f}_0"][:, -1]) * vte[t] / vte[0]
    Ef = facade_E(xe, Pe, zn)
    Epz = np.max(np.array([vte[tint[f]] * Ef[f] for f in Ef]), axis=0)
    chk[zn] = dict(f_rad=float((6.22e-5 * Ev[occh] + 0.184 > 0.40).mean()), f_proxy=float((6.22e-5 * res["k_match"] * Epz[occh] + 0.184 > 0.40).mean()))
res["check_D0_ECL"] = chk
json.dump(res, open(os.path.join(OD, "glare_calibration.json"), "w"), indent=1)
print(CASE, json.dumps({k: v for k, v in res.items() if k not in ("zones",)}, indent=0)[:900])
