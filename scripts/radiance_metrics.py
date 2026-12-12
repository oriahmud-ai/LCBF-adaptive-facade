"""Radiance-based daylight/glare metrics under the hourly façade control, comparison with the split-flux / DGPs-proxy
model, EC-scaling verification and evalglare DGP on sampled hours.
Usage: python3 radiance_metrics.py CASE design [design ...]"""
import warnings; warnings.filterwarnings("ignore")
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from lcbf_mc import model as M, fast, radiance as R, OUT
from lcbf_mc.idf import window_states
from case_setup import setup
from run_radiance import ZONES, design, scene_for

CASE = sys.argv[1]; DES = sys.argv[2:] or ["D0"]
OD = os.path.join(OUT, CASE.lower(), "radiance")


def control_states(b, x, cl, P, occ, glare_rule=True):
    st, tint, louv = fast.controller(b, x, cl, P, occ, glare_rule=glare_rule)
    return tint, louv


def zone_E(zn, name, b, x, tint, louv, vt):
    d = np.load(os.path.join(OD, name, f"{zn}.npz"))
    facs = sorted({k.split("_")[1] for k in d.files if k.startswith("E_")})
    E = 0
    for f in facs:
        t = tint.get(f, np.zeros(8760, int)); l = louv.get(f, np.zeros(8760, int))
        ratio = (vt[np.asarray(t)] / vt[0]).astype(np.float32)
        E = E + np.where(np.asarray(l)[:, None] > 0, d[f"E_{f}_1"], d[f"E_{f}_0"]) * ratio[:, None]
    return E, d["Edirect"]


def daylight_metrics(E, Ed, occh):
    Ew, Ev = E[:, :-1], E[:, -1]
    Eo = Ew[occh]
    udi = float(((Eo >= 100) & (Eo <= 2000)).mean())
    udi_e = float((Eo > 2000).mean()); udi_f = float((Eo < 100).mean())
    sda = float(((Eo >= 300).mean(0) >= 0.5).mean())
    ase = float(((Ed[:, :-1][occh] > 1000).sum(0) > 250).mean())
    dgps = 6.22e-5 * Ev[occh] + 0.184
    return dict(UDI=udi, UDI_exceeded=udi_e, UDI_fell_short=udi_f, sDA300_50=sda, ASE1000_250=ase,
                fglare_DGPs040=float((dgps > 0.40).mean()), DGPs_p95=float(np.quantile(dgps, 0.95)),
                mean_workplane_lux=float(Eo.mean()))


def evalglare_check(b, x, epw, name, zn, tint, louv, hours, wd):
    """Full DGP (evalglare) on fisheye renderings with gendaylit skies for sampled hours vs DGPs."""
    from lcbf_mc.weather import read_epw
    _, w, meta = read_epw(epw)
    z = [z for z in M.zones(b) if z["name"] == zn][0]
    cl = fast.Climate(b, epw); P = fast.build(b, x, cl, b["calib"])
    vt = np.array([s[1] for s in window_states(b, x)[:3]])
    out = []
    for h in hours:
        facs = {e[2] for e in z["ext"]}
        f0 = sorted(facs)[0]
        t = int(tint.get(f0, np.zeros(8760, int))[h]); l = int(louv.get(f0, np.zeros(8760, int))[h])
        sc, wins = R.zone_scene(b, x, z, P, bool(l), vt[t])
        grid, eye, (cx, cy, wmain) = R.sensors(z, wins, b["storey_h"])
        os.makedirs(wd, exist_ok=True)
        open(os.path.join(wd, "room.rad"), "w").write(sc)
        mo, dy, hr = int(w.month.iloc[h]), int(w.day.iloc[h]), float(w.hour.iloc[h]) - 0.5
        dni, dhi = float(w.dni.iloc[h]), float(w.dhi.iloc[h])
        mer = -15.0 * b["tz"]; lon = -b["lon"]
        sky = R.sh(f"gendaylit {mo} {dy} {hr} -a {b['lat']} -o {lon} -m {mer} -W {dni} {dhi}", wd).decode()
        sky += "\nskyfunc glow sky_glow 0 0 4 1 1 1 0\nsky_glow source sky 0 0 4 0 0 1 180\nskyfunc glow grnd_glow 0 0 4 1 1 1 0\ngrnd_glow source ground 0 0 4 0 0 -1 180\n"
        open(os.path.join(wd, "sky.rad"), "w").write(sky)
        R.sh("oconv sky.rad room.rad > g.oct", wd)
        vx, vy = wmain["n"]
        R.sh(f"rpict -vta -vp {cx:.3f} {cy:.3f} 1.2 -vd {vx:.4f} {vy:.4f} 0 -vu 0 0 1 -vh 180 -vv 180 -x 400 -y 400 -ab 3 -ad 1024 -as 256 -aa 0.15 -ar 128 -ps 4 -dj 0.7 g.oct > g.hdr", wd)
        txt = R.sh("evalglare -vta -vh 180 -vv 180 -d g.hdr", wd).decode().strip().splitlines()[-1]
        dgp = float(txt.split(":")[1].split()[0]) if ":" in txt else float(txt.split()[0])
        Evr = float(txt.split(":")[1].split()[1]) if ":" in txt else np.nan
        out.append(dict(hour=int(h), month=mo, day=dy, tint=t, louvre=l, DGP=dgp, Ev_evalglare=Evr, DGPs=6.22e-5 * Evr + 0.184 if Evr == Evr else None))
    return out


if __name__ == "__main__":
    b, epw, cal = setup(CASE); res = {}
    for name in DES:
        x = design(name); cl = fast.Climate(b, epw); P = fast.build(b, x, cl, cal)
        ctxs = M.xian_schedules(cl.start_day) if b["use"] == "residential" else M.office_schedules(b, cl.start_day)
        occ = ctxs["occ"]
        r = fast.simulate(b, x, cl, calib=cal, sched=ctxs)
        occh = r["occh"]
        tint, louv = control_states(b, x, cl, P, occ)
        vt = np.array([s[1] for s in window_states(b, x)[:3]])
        zres = {}
        for zn in ZONES[CASE]:
            E, Ed = zone_E(zn, name, b, x, tint, louv, vt)
            m = daylight_metrics(E, Ed, occh)
            m["splitflux_UDI"] = r.get("udi_z", {}).get(zn); m["proxy_fglare"] = r.get("fglare_z", {}).get(zn)
            Es = r.get("Eavg_z", {}).get(zn)
            if Es is not None:
                Er = E[:, :-1].mean(1)
                o = occh & (Er > 1)
                m["splitflux_vs_radiance_mean_lux_ratio"] = float(Es[o].mean() / Er[o].mean())
                m["splitflux_vs_radiance_hourly_r"] = float(np.corrcoef(Es[o], Er[o])[0, 1])
            zres[zn] = m
        # EC scaling verification: explicit dark-state run for the first zone
        zn = ZONES[CASE][0]
        z = [z for z in M.zones(b) if z["name"] == zn][0]
        sc, wins = R.zone_scene(b, x, z, P, False, vt[2])
        grid, eye, _ = R.sensors(z, wins, b["storey_h"])
        wd = f"/tmp/radver_{CASE}_{name}"; os.makedirs(wd, exist_ok=True)
        m = R.dc_matrix(wd, sc, grid + [eye], ab=5, ad=4096, tag="dark")
        full, _ = R.sky_matrices(wd, epw)
        Edark = R.illum(wd, m, full, len(grid) + 1)
        d = np.load(os.path.join(OD, name, f"{zn}.npz"))
        Esc = sum(d[k] for k in d.files if k.startswith("E_") and k.endswith("_0")) * vt[2] / vt[0]
        o = occh & (Edark[:, :-1].mean(1) > 1)
        ver = dict(zone=zn, vt=vt.tolist(), mean_ratio_scaled_over_explicit=float(Esc[o, :-1].mean() / Edark[o, :-1].mean()),
                   hourly_rmse_lux=float(np.sqrt(((Esc[o, :-1] - Edark[o, :-1]) ** 2).mean())), mean_explicit_lux=float(Edark[o, :-1].mean()))
        # evalglare on the 8 occupied hours with the highest vertical eye illuminance under control
        E0, _ = zone_E(zn, name, b, x, tint, louv, vt)
        hrs = np.argsort(-(E0[:, -1] * occh))[:8]
        try:
            eg = evalglare_check(b, x, epw, name, zn, tint, louv, sorted(hrs.tolist()), f"/tmp/eg_{CASE}_{name}")
        except Exception as e:
            eg = f"evalglare failed: {e}"
        ctrl = dict(ec_changes=int(sum(np.abs(np.diff(np.asarray(t))).sum() for t in tint.values())),
                    louvre_changes=int(sum(np.abs(np.diff(np.asarray(l))).sum() for l in louv.values())))
        res[name] = dict(zones=zres, ec_scaling_check=ver, evalglare=eg, control=ctrl,
                         building_splitflux=dict(UDI=r["udi"], fglare=r["fglare"]),
                         mean_over_zones={k: float(np.mean([zres[z][k] for z in zres if zres[z].get(k) is not None])) for k in ("UDI", "sDA300_50", "ASE1000_250", "fglare_DGPs040", "splitflux_UDI", "proxy_fglare")})
        print(name, json.dumps(res[name]["mean_over_zones"]), json.dumps(ver), eg if isinstance(eg, str) else [(e["DGP"], round(e["DGPs"] or 0, 3)) for e in eg])
    fn = os.path.join(OD, "radiance_results.json")
    old = json.load(open(fn)) if os.path.exists(fn) else {}
    old.update(res); json.dump(old, open(fn, "w"), indent=1, default=float)
