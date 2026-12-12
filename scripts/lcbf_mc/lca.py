"""PV yield (PVWatts + NOCT), EN 15978 whole-life carbon over 60 years and life-cycle cost (NPV).
All factors carry evidence classes and (low, base, high) ranges propagated in the uncertainty analysis."""
import numpy as np, pandas as pd, pvlib
from . import model as M

T = 60          # study period (years), as in the original manuscript
START = 2027    # assumed retrofit/operation start year

# (low, base, high), unit, evidence class, source / note
F = {
 "al_primary":   ((14.0, 16.7, 18.0), "kgCO2e/kg", "P*", "original manuscript data table (LCBF rev7)"),
 "al_recycled":  ((1.5, 1.9, 3.0), "kgCO2e/kg", "P*", "original manuscript data table (LCBF rev7)"),
 "ec_igu":       ((20.0, 35.0, 60.0), "kgCO2e/m2", "A", "EC coating, busbars and sealant increment over a double IGU; no EC dataset in ÖKOBAUDAT OBD_2024_III (assumed)"),
 "glazing_new":  ((20.0, 40.0, 60.0), "kgCO2e/m2", "A", "Xi'an workbook 'Model Inputs' illustrative range"),
 "frame_al":     ((4.0, 6.0, 8.0), "kg Al/m2 window", "A", "assumed"),
 "ec_controller":((3.0, 5.0, 10.0), "kgCO2e/m2 window per replacement", "A", "assumed"),
 "louvre_al":    ((6.0, 8.0, 12.0), "kg Al/m2 window", "A", "assumed"),
 "hood_al":      ((4.0, 6.0, 9.0), "kg Al/m2 hood", "A", "assumed"),
 "pv_std":       ((400.0, 700.0, 1000.0), "kgCO2e/kWp", "A", "Xi'an workbook illustrative range"),
 "pv_low":       ((300.0, 400.0, 550.0), "kgCO2e/kWp", "A", "assumed low-carbon module option"),
 "pv_mount_al":  ((8.0, 12.0, 18.0), "kg Al/kWp", "A", "assumed racking mass"),
 "xps":          ((2.0, 3.5, 5.0), "kgCO2e/kg", "A", "Xi'an workbook illustrative range"),
 "eps":          ((2.5, 3.3, 4.0), "kgCO2e/kg", "A", "assumed low-carbon insulation option (EPS)"),
 "etics_extra":  ((3.0, 5.0, 8.0), "kgCO2e/m2", "A", "adhesive, mesh, render; assumed"),
 "roof_extra":   ((3.0, 5.0, 8.0), "kgCO2e/m2", "A", "new waterproofing layer; assumed"),
 "a4_frac":      ((0.02, 0.05, 0.08), "-", "A", "transport as fraction of A1-A3"),
 "waste":        ((0.03, 0.05, 0.10), "-", "A", "A5 wastage"),
 "c_frac":       ((0.01, 0.02, 0.05), "-", "A", "end of life as fraction of A1-A3"),
 "gas_ef":       ((0.18, 0.201, 0.24), "kgCO2e/kWh", "A", "natural gas combustion factor (UBA order of magnitude); not retrieved"),
}
DENS = {"xps": 35.0, "eps": 20.0}
LIFE = {"ec": 30, "controller": 15, "louvre": 30, "pv": 30, "insulation": 60, "frame": 60, "window": 30, "hood": 60}

GRID = {  # base-year factor (kgCO2e/kWh) and decarbonisation targets (A scenarios)
 "Regensburg": dict(ef0=0.380, src="UBA (27.06.2024) CO2-Emissionen pro Kilowattstunde Strom 2023: 380 g CO2/kWh, consumption mix, 2023 estimate, direct CO2 (verified 2026-12-10)", moderate=(2045, 0.15), deep=(2045, 0.0)),
 "Harare": dict(ef0=0.384, src="Ember (2026) via Our World in Data, carbon intensity of electricity generation, Zimbabwe 2024: 384.02 gCO2e/kWh (life-cycle basis; 2019-2024 range 270-429), retrieved 2026-12-11 (data/raw/grid)", moderate=(2050, 0.15), deep=(2050, 0.02)),
 "Xian": dict(ef0=0.6558, src="MEE/NBS announcement on 2022 power CO2 emission factors (signed 20.12.2024; https://www.mee.gov.cn/xxgk2018/xxgk/xxgk01/202412/t20241226_1099413.html): Shaanxi provincial average 0.6558 kg CO2/kWh (verified 2026-12-10)", moderate=(2060, 0.30), deep=(2060, 0.05)),
}
PRICE = {  # USD; A (ranges +-30 %)
 "Regensburg": dict(elec=0.25, gas=0.08, ec=650.0, win=0.0, louvre=380.0, hood=180.0, pv=1300.0, bipv=2000.0, xps=0.0, frame_kg=12.0),
 "Harare": dict(elec=0.10, gas=0.0, ec=500.0, win=120.0, louvre=250.0, hood=120.0, pv=700.0, bipv=1100.0, xps=0.0, frame_kg=8.0),  # A
 "Xian": dict(elec=0.075, gas=0.0, ec=450.0, win=150.0, louvre=220.0, hood=110.0, pv=600.0, bipv=1000.0, xps=45.0, frame_kg=8.0),
}
DISC = 0.03

def ef_path(case, scen):
    g = GRID[case]; y = START + np.arange(T)
    if scen == "static":
        return np.full(T, g["ef0"])
    yr, tgt = g[scen]
    return np.where(y >= yr, tgt, g["ef0"] + (tgt - g["ef0"]) * (y - START) / (yr - START))

def f(name, lvl=1, ov=None):
    if ov and name in ov:
        return ov[name]
    return F[name][0][lvl]

def pv_hourly(b, x, cl, P):
    roof = sum(z["area"] for z in P["zs"] if z["floor"] == b["floors"] - 1)
    tilt, gcr = (17.0, 0.8) if b["case"] == "Xian" else (20.0, 0.7)  # Xi'an tilt P; others A
    az_s = 0.0 if b.get("equator", "S") == "N" else 180.0
    kwp_roof = x["roof_pv"] * roof * b["roof_usable"] * gcr * 0.21  # 0.21 kWp/m2 module (A)
    # BIPV on the equator-facing facade (opaque part)
    EQ = b.get("equator", "S"); eq = [w for w in P["win"] if w[1] == EQ]
    opq_s = sum(a for i, az, a, U in P["opq"] if az != "roof" and abs(((az - az_s + 180) % 360) - 180) < 46)
    kwp_bipv = x["bipv"] * opq_s * 0.15  # A
    out = np.zeros(8760)
    def dc(tilt_, az_, kwp, noct):
        if kwp <= 0:
            return np.zeros(8760)
        r = pvlib.irradiance.get_total_irradiance(tilt_, az_, cl.zen, cl.azi, cl.dni, cl.ghi, cl.dhi, dni_extra=cl.dni_extra, model="haydavies")
        g = np.nan_to_num(np.asarray(r["poa_global"], float))
        tc = cl.te + (noct - 20.0) / 800.0 * g
        p = pvlib.pvsystem.pvwatts_dc(g, tc, kwp * 1000.0, -0.004) * (1 - 0.14) * 0.96 / 1000.0
        return np.clip(np.nan_to_num(p), 0, None)
    s_az = [w[2] for w in P["win"] if w[1] == EQ]
    out = dc(tilt, az_s, kwp_roof, 45.0) + dc(90.0, s_az[0] if s_az else 180.0, kwp_bipv, 50.0)
    return out, kwp_roof, kwp_bipv

def evaluate_carbon(b, x, cl, sim, Qh_corr=None, Qc_corr=None, frame=None, scen="moderate", lvl=1, ov=None,
                    pv=None, export_credit=False):
    """sim: fast-model result; Qh_corr/Qc_corr: corrected annual heating/cooling (kWh) to which hourly profiles are rescaled.
    frame: dict(mass_kg=...) from the structural design. Returns per-m2 indicators."""
    LIFE = dict(globals()["LIFE"]); LIFE.update({k[5:]: int(round(v)) for k, v in (ov or {}).items() if k.startswith("life_")})   # MC service-life draws
    P = sim["P"]; A = P["Af"].sum()
    qh = sim["Qh"].sum(1) / 1000.0; qc = sim["Qc"].sum(1) / 1000.0  # kWh per hour
    if Qh_corr is not None and qh.sum() > 0: qh = qh * Qh_corr / qh.sum()
    if Qc_corr is not None and qc.sum() > 0: qc = qc * Qc_corr / qc.sum()
    calib = b.get("calib", {}) or {}
    gm = calib.get("gain_mult", 1.0); em = calib.get("equip_mult", 1.0)
    le = (b["lights_w_m2"] * gm * sim["lts"] + b["equip_w_m2"] * gm * em * sim["eqp"]) * A / 1000.0
    cop_c = calib.get("cop_cool", calib.get("cop", b["cool_cop"])); cop_h = calib.get("cop_heat", calib.get("cop", b["heat_cop"]))
    if b.get("heating_system", "").startswith("gas"):
        pass
    le = le + b.get("nonhvac_kwh_h", np.zeros(8760))  # calibrated non-gain base load and DHW (Xi'an), kWh per hour
    if b.get("heating_system", "").startswith("gas"):
        elec = le + qc / cop_c; gas = qh / b["boiler_eff"]
    else:
        elec = le + qc / cop_c + qh / cop_h; gas = np.zeros(8760)
    if pv is None:
        pv = pv_hourly(b, x, cl, P)
    pvh, kwp_r, kwp_b = pv
    if ov and "pv_yield_mult" in ov: pvh = pvh * ov["pv_yield_mult"]   # measured PV error model (pv_uncertainty_v5.py), Monte Carlo only
    age = np.arange(T) % LIFE["pv"]
    deg = (1 - 0.007 * age)
    imp = np.array([np.maximum(elec - pvh * d, 0).sum() for d in np.unique(deg)])
    exp_ = np.array([np.maximum(pvh * d - elec, 0).sum() for d in np.unique(deg)])
    lut = {d: k for k, d in enumerate(np.unique(deg))}
    imp_y = np.array([imp[lut[d]] for d in deg]); exp_y = np.array([exp_[lut[d]] for d in deg])
    ef = ef_path(b["case"], scen)
    b6_el_y = ef * (imp_y - (exp_y if export_credit else 0)); b6_el = b6_el_y.sum()
    b6_gas = f("gas_ef", lvl, ov) * gas.sum() * T
    # ---- embodied increments of the design (ÖKOBAUDAT OBD_2024_III factors where a dataset exists) ----
    from .inventory import factor as OBF, baseline as INV, totals as INVT
    em = (ov or {}).get("emb_mult", 1.0)          # Monte Carlo multiplier on dataset factors (generic-data uncertainty)
    Awin = sum(w[3] for w in P["win"])
    al_std = OBF("al_profile")[0]; al_low = f("al_recycled", lvl, ov)
    al = al_low if x.get("m_al") else al_std
    items = []  # (name, A1-A3, service life, C3+C4 per life cycle, D per life cycle)
    def obd(name, key, qty, life, al_kg=0.0):
        a, c_, d_, _ = OBF(key)
        e = a * qty * em
        if x.get("m_al") and al_kg > 0:      # low-carbon aluminium replaces the generic aluminium share
            e -= (al_std - al_low) * al_kg
        items.append((name, e, life, c_ * qty, d_ * qty))
    def asm(name, val, life):
        items.append((name, val * em, life, f("c_frac", lvl, ov) * val, 0.0))
    new_win = bool(x.get("ec")) or bool(x.get("new_window"))
    n_drives = max(1, int(round(Awin / 6.0)))     # A: one actuator/controller per ~6 m2 of glazing
    if new_win:
        obd("new windows (aluminium frame + IGU)", "window_al", Awin, LIFE["window"], al_kg=f("frame_al", lvl, ov) * Awin)
    if x.get("ec"):
        asm("EC coating and busbars (increment over IGU)", f("ec_igu", lvl, ov) * Awin, LIFE["ec"])
        obd("EC controllers/drivers", "window_drive", n_drives, LIFE["controller"])
        obd("EC wiring", "cable3", 4.0 * n_drives * 3, LIFE["controller"] * 2)
    if x.get("louvre"):
        obd("external louvres (EPD, per m2)", "ext_blind", Awin * 1.15, LIFE["louvre"], al_kg=7.84 * Awin * 1.15)
        obd("louvre drives", "window_drive", n_drives, LIFE["controller"])
    hood_area = x.get("hood", 0) * sum((w[3] / max(w[4], 0.1)) for w in P["win"])
    if hood_area > 0:
        kg = f("hood_al", lvl, ov) * hood_area
        items.append(("hoods (Al sheet)", al * kg * em, LIFE["hood"], OBF("al_sheet")[1] * kg, OBF("al_sheet")[2] * kg))
    pvk = "pv_1200" if b["case"] != "Regensburg" else "pv_1000"
    lowpv = (f("pv_low", lvl, ov) / f("pv_std", lvl, ov)) if x.get("m_pv") else 1.0
    if kwp_r > 0:
        a, c_, d_, _ = OBF(pvk); am2 = kwp_r / 0.21
        items.append(("roof PV system (modules + BOS)", a * am2 * lowpv * em, LIFE["pv"], c_ * am2, 0.0))
        kg = f("pv_mount_al", lvl, ov) * kwp_r
        items.append(("PV racking (Al)", al * kg * em, LIFE["pv"], OBF("al_profile")[1] * kg, OBF("al_profile")[2] * kg))
        obd("PV DC/AC cabling", "cable3", 15.0 * kwp_r, 40)
    if kwp_b > 0:
        a, c_, d_, _ = OBF(pvk); am2 = kwp_b / 0.15
        items.append(("BIPV modules", 1.1 * a * am2 * 0.15 / 0.21 * lowpv * em, LIFE["pv"], c_ * am2, 0.0))
    if frame and frame.get("mass_kg", 0) > 0:
        kg = frame["mass_kg"]
        items.append(("facade support frame (Al)", al * kg * em, LIFE["frame"], OBF("al_profile")[1] * kg, OBF("al_profile")[2] * kg))
    ins = "eps" if x.get("m_ins") else "xps"
    if x.get("wall_ins", 0) > 0.005:
        aw_op = sum(a for i, az, a, U in P["opq"] if az != "roof")
        obd("wall insulation", ins, x["wall_ins"] * aw_op, LIFE["insulation"])
        obd("ETICS render 10 mm", "render_ext", 0.010 * aw_op, LIFE["insulation"])
        obd("ETICS adhesive/base coat 5 kg/m2", "tile_adhesive", 5.0 * aw_op, LIFE["insulation"])
        obd("facade paint", "paint_ext", 0.3 * aw_op, 10)
    if x.get("roof_ins", 0) > 0.005:
        ar = sum(a for i, az, a, U in P["opq"] if az == "roof")
        obd("roof insulation", ins, x["roof_ins"] * ar, LIFE["insulation"])
        obd("roof waterproofing (1 layer)", "bitumen", ar, 25)
    a13 = sum(v for _, v, _, _, _ in items)
    k45 = 1 + f("a4_frac", lvl, ov) + f("waste", lvl, ov)
    upfront = sum(v * k45 for _, v, _, _, _ in items)
    b4 = sum(v * k45 * (int(np.ceil(T / L)) - 1) for _, v, L, _, _ in items)
    c = sum(cc * int(np.ceil(T / L)) for _, _, L, cc, _ in items)
    dmod = sum(dd * int(np.ceil(T / L)) for _, _, L, _, dd in items)
    emb_y = np.zeros(T)      # year-resolved increment embodied carbon: A1-A5 at installation/replacement, C3-C4 at end of each cycle
    for _, v, L, cc, _ in items:
        for k0 in range(0, T, L):
            emb_y[k0] += v * k45; emb_y[min(k0 + L, T) - 1] += cc
    # ---- whole-building inventory (structure, envelope, finishes, services) ----
    skip = ("windows (aluminium, as built)", "windows (aluminium, single glazing, as built)", "windows (aluminium)") if new_win else ()
    base = INVT(INV(b, P, x), T=T, a4=f("a4_frac", lvl, ov), a5=f("waste", lvl, ov), skip=skip)
    base_emb = (base["upfront"] + base["B4"] + base["C"]) * em
    wlc_inc = upfront + b4 + c + b6_el + b6_gas
    wlc_wb = wlc_inc + base_emb
    wlc = wlc_wb if b.get("scope") == "whole" else wlc_inc
    # ---- life-cycle cost (NPV, USD) ----
    pr = PRICE[b["case"]]; dfac = (1 + DISC) ** -np.arange(T)
    cap = 0.0; repl = 0.0
    costs = []
    if x.get("ec"): costs.append((pr["ec"] * Awin, LIFE["ec"]))
    elif x.get("new_window"): costs.append((pr["win"] * Awin, LIFE["window"]))
    if x.get("louvre"): costs.append((pr["louvre"] * Awin, LIFE["louvre"]))
    if hood_area > 0: costs.append((pr["hood"] * hood_area, LIFE["hood"]))
    if kwp_r > 0: costs.append((pr["pv"] * kwp_r, LIFE["pv"]))
    if kwp_b > 0: costs.append((pr["bipv"] * kwp_b, LIFE["pv"]))
    if frame and frame.get("mass_kg", 0) > 0: costs.append((pr["frame_kg"] * frame["mass_kg"], LIFE["frame"]))
    if x.get("wall_ins", 0) > 0.005:
        aw_op = sum(a for i, az, a, U in P["opq"] if az != "roof")
        costs.append(((pr["xps"] + 200 * x["wall_ins"]) * aw_op * (0.95 if x.get("m_ins") else 1.0), LIFE["insulation"]))
    if x.get("roof_ins", 0) > 0.005:
        ar = sum(a for i, az, a, U in P["opq"] if az == "roof")
        costs.append(((25 + 150 * x["roof_ins"]) * ar, LIFE["insulation"]))
    for v, L in costs:
        cap += v
        for k in range(L, T, L):
            repl += v * dfac[k]
    energy = (pr["elec"] * imp_y * dfac).sum() + (pr["gas"] * gas.sum() * dfac).sum()
    lcc = cap + repl + energy
    return dict(WLC=wlc / A, upfront=upfront / A, B4=b4 / A, C=c / A, B6=(b6_el + b6_gas) / A, B6_el=b6_el / A, B6_gas=b6_gas / A,
                LCC=lcc / A, capex=cap / A, heat_kwh_m2=qh.sum() / A, cool_kwh_m2=qc.sum() / A,
                elec_kwh_m2=elec.sum() / A, gas_kwh_m2=gas.sum() / A, pv_kwh_m2=pvh.sum() / A,
                self_consumption=float(1 - exp_[0] / max(pvh.sum(), 1e-9)) if pvh.sum() > 0 else 0.0,
                import_y1_kwh_m2=imp_y[0] / A, kwp_roof=kwp_r, kwp_bipv=kwp_b, a13=a13 / A,
                items={k: v / A for k, v, _, _, _ in items}, WLC_whole=wlc_wb / A, WLC_increment=wlc_inc / A,
                base_upfront=base["upfront"] / A, base_B4=base["B4"] / A, base_C=base["C"] / A, D_increment=dmod / A, D_base=base["D"] / A,
                eui_kwh_m2=(elec.sum() + gas.sum()) / A,
                A1_A3=a13 / A, A4=a13 * f("a4_frac", lvl, ov) / A, A5=a13 * f("waste", lvl, ov) / A,
                B6_y=(b6_el_y + f("gas_ef", lvl, ov) * gas.sum()) / A,
                base_A1_A5=base["upfront"] / A, base_A1_A3=base["A1_A3"] / A, emb_y=emb_y / A)
