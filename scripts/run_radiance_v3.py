"""Annual two-phase Radiance with EXPLICIT electrochromic states (v3).
For every facade f, louvre state l and EC tint state t (three states for EC designs, one otherwise) a separate
daylight-coefficient matrix is computed with the glazing transmissivity of that state, so no transmittance scaling is
used. Hourly illuminance is assembled from the controller states. The VT-scaled result (v2 method) is computed from the
clear-state matrices for comparison. Glare: DGPs from vertical eye illuminance (simplified) and, on sampled hours of
every occurring (tint, louvre) configuration, full DGP from evalglare on gendaylit renderings.
Usage: python3 run_radiance_v3.py CASE design [design ...]      (designs from optimisation_v3/designs.json, D0, D0_ECL)
Outputs: outputs/<case>/radiance_v3/<design>/<zone>.npz, radiance_v3_results.json"""
import warnings; warnings.filterwarnings("ignore")
import sys, os, json, time, numpy as np, multiprocessing as mp
sys.path.insert(0, os.path.dirname(__file__))
CASE = sys.argv[1]; DES = sys.argv[2:] or ["D0"]
sys.argv = [sys.argv[0], CASE]
from lcbf_mc import model as M, fast, radiance as R, OUT
from lcbf_mc.idf import window_states
from case_setup import setup
import run_radiance as RR
import radiance_metrics as RM

OD = os.path.join(OUT, CASE.lower(), "radiance_v3"); os.makedirs(OD, exist_ok=True)
ZONES = RR.ZONES[CASE]


def design(name):
    b, epw, cal = setup(CASE)
    if name == "D0": return M.as_drawn(b)
    if name == "D0_ECL": return dict(M.as_drawn(b), ec=1, louvre=1)
    d = json.load(open(os.path.join(OUT, CASE.lower(), "optimisation_v3", "designs.json")))
    return M.vec_to_x(b, d[name]["v"])


def scene_state(b, x, z, P, fac, louvre, vt):
    sc, wins = R.zone_scene(b, x, z, P, louvre, vt)
    lines = sc.split("\n"); labs = {f"win{w['k']}": w["lab"] for w in wins}; res = []
    for L in lines:
        if L.startswith("glaz_m polygon ") and labs.get(L.split()[2]) != fac: L = L.replace("glaz_m", "black_m", 1)
        res.append(L)
    return "void plastic black_m 0 0 5 0 0 0 0 0\n" + "\n".join(res), wins


def job(a):
    name, zn, fac, lv, t = a
    b, epw, cal = setup(CASE); x = design(name); z = [q for q in M.zones(b) if q["name"] == zn][0]
    cl = fast.Climate(b, epw); P = fast.build(b, x, cl, cal); vt = [s[1] for s in window_states(b, x)[:3]]
    wd = f"/tmp/r3_{CASE}_{name}_{zn}_{fac}_{lv}_{t}"; os.makedirs(wd, exist_ok=True)
    sc, wins = scene_state(b, x, z, P, fac, bool(lv), vt[t]); grid, eye, _ = R.sensors(z, wins, b["storey_h"])
    t0 = time.time(); m = R.dc_matrix(wd, sc, grid + [eye], ab=RR.AB, ad=RR.AD)
    full, _ = R.sky_matrices(wd, epw); E = R.illum(wd, m, full, len(grid) + 1).astype(np.float32)
    for f in os.listdir(wd):
        if f.endswith((".mtx", ".smx")): os.remove(os.path.join(wd, f))
    return a, E, time.time() - t0


if __name__ == "__main__":
    b, epw, cal = setup(CASE); fn = os.path.join(OD, "radiance_v3_results.json")
    res = json.load(open(fn)) if os.path.exists(fn) else {}
    for name in DES:
        t0 = time.time(); x = design(name); cl = fast.Climate(b, epw); P = fast.build(b, x, cl, cal)
        zs = {z["name"]: z for z in M.zones(b)}; nt = 3 if x.get("ec") else 1; lvs = (0, 1) if x.get("louvre") else (0,)
        jobs = [(name, zn, f, lv, t) for zn in ZONES for f in sorted({e[2] for e in zs[zn]["ext"] if M.wwr_of(b, x, e[2]) > 0}) for lv in lvs for t in range(nt)]
        with mp.Pool(4) as pool: out = pool.map(job, jobs, chunksize=1)
        E = {a: e for a, e, _ in out}
        ctxs = M.xian_schedules(cl.start_day) if b["use"] == "residential" else M.office_schedules(b, cl.start_day)
        r = fast.simulate(b, x, cl, calib=cal, sched=ctxs); occh = r["occh"]
        tint, louv = RM.control_states(b, x, cl, P, ctxs["occ"]); vt = np.array([s[1] for s in window_states(b, x)[:3]])
        zres = {}; dd = os.path.join(OD, name); os.makedirs(dd, exist_ok=True)
        for zn in ZONES:
            facs = sorted({a[2] for a in E if a[1] == zn}); Ex = 0; Es = 0
            for f in facs:
                tt = np.asarray(tint.get(f, np.zeros(8760, int))); ll = np.asarray(louv.get(f, np.zeros(8760, int)))
                if not x.get("louvre"): ll = np.zeros_like(ll)
                if not x.get("ec"): tt = np.zeros_like(tt)
                stack = np.stack([np.stack([E[(name, zn, f, lv, t)] if (name, zn, f, lv, t) in E else E[(name, zn, f, 0, t)] for t in range(nt)]) for lv in (0, 1)])
                hrs = np.arange(8760); Ex = Ex + stack[ll, tt, hrs, :]                                  # explicit state
                Es = Es + stack[ll, 0, hrs, :] * (vt[tt] / vt[0])[:, None]                             # v2 VT scaling
            np.savez_compressed(os.path.join(dd, f"{zn}.npz"), E_explicit=Ex.astype(np.float32), E_scaled=Es.astype(np.float32))
            d0 = np.load(os.path.join(OUT, CASE.lower(), "radiance", "D0", f"{zn}.npz"))  # sun-source ASE is design geometry only (separate)
            mx = RM.daylight_metrics(Ex, np.zeros_like(Ex), occh); ms = RM.daylight_metrics(Es, np.zeros_like(Es), occh)
            o = occh & (Ex[:, :-1].mean(1) > 1)
            zres[zn] = dict(explicit={k: mx[k] for k in ("UDI", "UDI_exceeded", "UDI_fell_short", "sDA300_50", "fglare_DGPs040", "DGPs_p95", "mean_workplane_lux")},
                            scaled={k: ms[k] for k in ("UDI", "sDA300_50", "fglare_DGPs040", "mean_workplane_lux")},
                            splitflux_UDI=r.get("udi_z", {}).get(zn), proxy_fglare=r.get("fglare_z", {}).get(zn),
                            scaled_over_explicit_mean_lux=float(Es[o, :-1].mean() / Ex[o, :-1].mean()) if o.any() else None,
                            hourly_rmse_lux=float(np.sqrt(((Es[o, :-1] - Ex[o, :-1]) ** 2).mean())) if o.any() else None)
        mean = {f"{m}_{k}": float(np.mean([z[m][k] for z in zres.values()])) for m in ("explicit", "scaled") for k in ("UDI", "sDA300_50", "fglare_DGPs040")}
        mean["splitflux_UDI"] = float(np.mean([z["splitflux_UDI"] for z in zres.values() if z["splitflux_UDI"] is not None]))
        mean["proxy_fglare"] = float(np.mean([z["proxy_fglare"] for z in zres.values() if z["proxy_fglare"] is not None]))
        # evalglare on sampled hours of every occurring (tint, louvre) configuration of the first zone
        # (the rendering applies one state to all windows of the zone, so only hours in which every facade of the zone
        #  is in the same (tint, louvre) state are sampled)
        zn = ZONES[0]; fz = sorted({a[2] for a in E if a[1] == zn}); f0 = fz[0]
        TT = np.array([np.asarray(tint.get(f, np.zeros(8760, int))) if x.get("ec") else np.zeros(8760, int) for f in fz])
        LL = np.array([np.asarray(louv.get(f, np.zeros(8760, int))) if x.get("louvre") else np.zeros(8760, int) for f in fz])
        same = (TT == TT[0]).all(0) & (LL == LL[0]).all(0); tt, ll = TT[0], LL[0]
        Ev = np.load(os.path.join(dd, f"{zn}.npz"))["E_explicit"][:, -1]; hrs = []
        for t in range(nt):
            for lv in (0, 1):
                cand = np.where(occh & same & (tt == t) & (ll == lv) & (Ev > 20))[0]
                if len(cand): hrs += cand[np.argsort(-Ev[cand])[:2]].tolist() + cand[np.argsort(Ev[cand])[len(cand) // 2:len(cand) // 2 + 1]].tolist()
        try:
            eg = RM.evalglare_check(b, x, epw, name, zn, {f0: tt}, {f0: ll}, sorted(set(hrs)), f"/tmp/eg3_{CASE}_{name}")
            for q in eg: q["DGPs_explicit_DC"] = float(6.22e-5 * Ev[q["hour"]] + 0.184)
        except Exception as e:
            eg = [dict(error=repr(e))]
        res[name] = dict(zones=zres, mean_over_zones=mean, evalglare=eg, n_jobs=len(jobs), seconds=time.time() - t0, ab=RR.AB, ad=RR.AD)
        print(CASE, name, {k: round(v, 3) for k, v in mean.items()}, round(time.time() - t0), "s", flush=True)
        json.dump(res, open(fn, "w"), indent=1, default=float)
