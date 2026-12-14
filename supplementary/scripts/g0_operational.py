"""G0: operational, climatic and geometric data behind the added figures (Figs 21-23, S12-S17).
All quantities come from executed runs of the unchanged LCBF model on the design-year weather (TMYx / CSWD):
  - energy end-use breakdown of the seven reported designs (EnergyPlus-corrected heating/cooling, as in the manuscript);
  - annual distribution of the façade operating states (EC tint x louvre) over occupied daylit hours;
  - 8,760-h series for the 8,760-hour heatmaps (façade irradiance, EC state, louvre state, free-running operative temperature,
    split-flux work-plane illuminance) for D0 and D0_ECL;
  - schedules, monthly climate statistics and orientation-dependent façade irradiation (Hay-Davies, as in the model);
  - building geometry, windows and the Radiance work-plane sensor grids (functions of lcbf_mc.radiance, no ray-tracing).
Outputs: results/g0_operational.json, results/g0_hourly_<case>.npz"""
import types
_pr = types.ModuleType("pyradiance"); _pr.__file__ = "/nonexistent/pyradiance/__init__.py"   # radiance.py imports it at module level;
sys_modules = __import__("sys").modules; sys_modules.setdefault("pyradiance", _pr)                # only geometry helpers are used here
from common import *
import math
from lcbf_mc import radiance as RAD
from lcbf_mc.idf import window_states

RZ = {"Regensburg": ["F2_S", "F2_E", "F2_N", "F2_W"], "Xian": ["F3_Z1", "F3_Z2", "F3_Z3", "F3_Z4"], "Harare": ["F1_N", "F1_S"]}  # run_radiance.ZONES
OUT_J = {}
for case in CASES:
    c = context(case, CS.EPW[case]); b = c.b; cl = c.cl; fd = final_designs(case)
    A = None; J = dict(energy={}, states={}, geometry={}, sched={}, climate={})
    gm = b["calib"].get("gain_mult", 1.0); em = b["calib"].get("equip_mult", 1.0)
    cop_c = b["calib"].get("cop_cool", b["calib"].get("cop", b["cool_cop"])); cop_h = b["calib"].get("cop_heat", b["calib"].get("cop", b["heat_cop"]))
    occd = (c.sched["occ"] > 0) & (cl.ghi > 0)
    hourly = {}
    for k in DESIGNS:
        x = fd[k]["x"]
        o, r = EV.evaluate(c, x, return_sim=True)
        A = r["P"]["Af"].sum()
        light = (b["lights_w_m2"] * gm * r["lts"]).sum() / 1000.0
        equip = (b["equip_w_m2"] * gm * em * r["eqp"]).sum() / 1000.0
        base = float(np.sum(b.get("nonhvac_kwh_h", np.zeros(8760)))) / A
        J["energy"][k] = dict(heat_th=o["heat_kwh_m2"], cool_th=o["cool_kwh_m2"], heat_el=o["heat_kwh_m2"] / cop_h, cool_el=o["cool_kwh_m2"] / cop_c,
                              light_el=light, equip_el=equip, base_el=base, eui=o["eui_kwh_m2"], pv=o["pv_kwh_m2"],
                              net=o["eui_kwh_m2"] - o["pv_kwh_m2"], import_y1=o["import_y1_kwh_m2"], self_consumption=o["self_consumption"],
                              WLC=o["WLC"], UDI=o["UDI"], fglare=o["fglare"], overheat_h=o["overheat_h"], cop_h=cop_h, cop_c=cop_c)
        # closure check: EUI = heating + cooling electricity + lighting + equipment + base load
        J["energy"][k]["closure_kwh_m2"] = J["energy"][k]["eui"] - (J["energy"][k]["heat_el"] + J["energy"][k]["cool_el"] + light + equip + base)
        # operating-state shares per façade (state = 3*louvre + tint) over occupied daylit hours, window-area weighted total
        st = {}; wsum = np.zeros(6); wtot = 0.0
        for f, s in r["st"].items():
            cnt = np.bincount(np.asarray(s)[occd], minlength=6)[:6].astype(float)
            Aw = sum(w[3] for w in r["P"]["win"] if w[1] == f)
            st[f] = dict(counts=cnt.tolist(), window_m2=float(Aw)); wsum += cnt * Aw; wtot += Aw
        st["_all"] = dict(counts=(wsum / max(wtot, 1e-9)).tolist(), window_m2=wtot)
        J["states"][k] = st
        if k in ("D0", "D0_ECL", "O2"):
            per = [i for i, z in enumerate(r["P"]["zs"]) if z["name"] in r.get("Eavg_z", {})]
            fac = "N" if case == "Harare" else "S"     # equator-facing façade
            az = [w[2] for w in r["P"]["win"] if w[1] == fac][0]
            beam, dif = cl.poa[az]
            zsel = [z for z in RZ[case] if z in r["Eavg_z"]]
            hourly[k] = dict(G=beam + dif, tint=np.asarray(r["tint"].get(fac, np.zeros(8760))), louv=np.asarray(r["louv"].get(fac, np.zeros(8760))),
                             Top=r["Top_fr"][:, per].mean(1), E=np.mean([r["Eavg_z"][z] for z in zsel], 0) if zsel else np.full(8760, np.nan))
            hourly[k]["occh"] = np.asarray(r["occh"]).astype(np.int8)
            hourly[k]["fac"] = fac
    J["floor_area_m2"] = float(A)
    # schedules: weekday / weekend daily profiles actually used by the model
    s = c.sched; dow_first = None
    occ = s["occ"].reshape(365, 24); lts = s["lights"].reshape(365, 24); eqp = s["equip"].reshape(365, 24)
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow = (days.index(cl.start_day) + np.arange(365)) % 7; wk = dow < 5
    J["sched"] = {n: dict(weekday=a[wk].mean(0).tolist(), weekend=a[~wk].mean(0).tolist()) for n, a in (("occupancy", occ), ("lighting", lts), ("equipment", eqp))}
    J["sched"]["start_day"] = cl.start_day
    J["sched"]["densities"] = dict(lights_w_m2=b["lights_w_m2"] * gm, equip_w_m2=b["equip_w_m2"] * gm * em)
    # monthly climate (design-year EPW)
    mo = cl.month
    J["climate"]["T_mean"] = [float(cl.te[mo == m].mean()) for m in range(1, 13)]
    J["climate"]["T_min"] = [float(cl.te[mo == m].min()) for m in range(1, 13)]
    J["climate"]["T_max"] = [float(cl.te[mo == m].max()) for m in range(1, 13)]
    J["climate"]["GHI_kwh_m2"] = [float(cl.ghi[mo == m].sum() / 1000) for m in range(1, 13)]
    P0 = fast.build(b, fd["D0"]["x"], cl, b["calib"])
    azl = {}
    for w in P0["win"]: azl.setdefault(w[1], w[2])
    for z in M.zones(b):
        for e in z["ext"]: azl.setdefault(e[2], round(e[3]))
    J["climate"]["facade_azimuth"] = azl
    J["climate"]["POA_kwh_m2"] = {lab: [float((cl.poa[az][0] + cl.poa[az][1])[mo == m].sum() / 1000) for m in range(1, 13)] for lab, az in azl.items()}
    J["climate"]["T_hourly_by_month_hour"] = [[float(cl.te[(mo == m) & (np.arange(8760) % 24 == h)].mean()) for h in range(24)] for m in range(1, 13)]
    # geometry: zones, windows (as in the Radiance scenes), sensor grids, roof PV for O2
    geo = dict(floors=b["floors"], H=b["storey_h"], north_axis=b["north_axis"], plan={k: [list(p) for p in v] for k, v in b["plan"].items()},
               radiance_zones=RZ[case], designs={})
    for k in ("D0", "O2"):
        x = fd[k]["x"]; P = fast.build(b, x, cl, b["calib"]); vt = window_states(b, x)[0][1]
        wins = []; grids = {}
        for z in M.zones(b):
            _, wz = RAD.zone_scene(b, x, z, P, louvre=False, vt=vt)
            for w in wz:
                wins.append(dict(zone=z["name"], z0=z["z0"], lab=w["lab"], c=list(w["c"]), n=list(w["n"]), w=w["w"], h=w["h"]))
            if z["name"] in RZ[case] and wz:
                g, eye, _ = RAD.sensors(z, wz, b["storey_h"])
                grids[z["name"]] = dict(pts=[[float(v) for v in s_.split()[:2]] for s_ in g], z0=z["z0"], eye=[float(v) for v in eye.split()[:3]])
        geo["designs"][k] = dict(x=x, windows=wins, grids=grids, roof_pv_frac=float(x.get("roof_pv", 0)) * b["roof_usable"], bipv=float(x.get("bipv", 0)),
                                 states=[list(s_) for s_ in window_states(b, x)])
    J["geometry"] = geo
    OUT_J[case] = J
    np.savez_compressed(f"results/g0_hourly_{case}.npz", **{f"{k}__{q}": v for k, d in hourly.items() for q, v in d.items() if q != "fac"},
                        te=cl.te, ghi=cl.ghi, fac=np.array(hourly["D0"]["fac"]))
    e = J["energy"]
    print(case, {k: round(e[k]["eui"], 2) for k in e}, "closure max", max(abs(e[k]["closure_kwh_m2"]) for k in e), flush=True)
json.dump(OUT_J, open("results/g0_operational.json", "w"), indent=1, default=float)
