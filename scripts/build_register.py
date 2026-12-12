import os as _os; LCBF_ROOT = _os.environ.get("LCBF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
"""Data provenance and assumption register (xlsx). Values are read from the code that ran, so the register
cannot drift from the models. Evidence classes: P published/measured, C calculated, A assumed (with range),
R reconstructed geometry, S simulated output."""
import sys, json, os, hashlib, pandas as pd
sys.path.insert(0, LCBF_ROOT + "/scripts")
from lcbf_mc import model as M, lca, structure as S
from case_setup import setup
O = LCBF_ROOT + "/outputs"; D = LCBF_ROOT + "/data"
REG_SRC = "Singh (Mendeley Data 10.17632/x6xwvb2r9r, 10.17632/5kskbt6w2s) via Tausendpfund_Master_Input_Register.xlsx"
XI_SRC = "Cao, Chen & Yang (2026) Buildings 16(14) 2730 via Xian_Building_Complete_Model_Inputs.xlsx"
rows = []
def add(case, group, name, value, unit, cls, rng, source, note=""):
    rows.append(dict(case=case, group=group, parameter=name, value=value, unit=unit, evidence_class=cls, range_used=rng, source=source, note=note))

for case in ("Regensburg", "Xian"):
    b, epw, cal = setup(case); s = M.summary(b); src = REG_SRC if case == "Regensburg" else XI_SRC
    R = case == "Regensburg"
    if R:
        add(case, "geometry", "plan L x W", f"{b['L']} x {b['W']}", "m", "P", "-", src, "published dimensions of the one-zone-per-floor model (Length 14.7, Width 27); zone layout and window positions reconstructed (R)")
    else:
        add(case, "geometry", "plan L x W", f"{b['L']} x {b['W']}", "m", "A", "-", src, "rectangular footprint assumed (L = 24 m) with W from published floor area / 6 storeys; no drawings available")
    add(case, "geometry", "zone layout and window positions", "core-perimeter 4.5 m" if R else "4 zones per storey", "-", "R", "-", "reconstructed", "no drawings; flagged in IFC property sets")
    add(case, "geometry", "storeys x storey height", f"{b['floors']} x {b['storey_h']}", "- x m", "P", "-", src)
    add(case, "geometry", "modelled floor area", round(s["floor_area"], 1), "m2", "C", "-", "computed from reconstructed plan", f"published GFA {b['gfa_published']} m2")
    add(case, "geometry", "zoning", "core + 4 perimeter (4.5 m), 15 zones" if R else "4 quadrant zones per floor, 24 zones", "-", "R", "-", "modelling choice (ASHRAE 90.1 prototype convention)" if R else "modelling choice")
    add(case, "geometry", "orientation (north axis)", b["north_axis"], "deg", "P" if R else "A", "-", src if R else "assumed long axis E-W")
    add(case, "geometry", "window-to-wall ratio", b["wwr"]["S"], "-", "P" if R else "A", "-" if R else "0.20-0.30", src)
    for k, v in b["U"].items():
        add(case, "envelope", f"U {k}", v, "W/m2K", "A" if (not R and k == "ground") else "P", "-", src)
    add(case, "envelope", "window g / SHGC", b["g_window"], "-", "P" if R else "A", "-" if R else "0.55-0.75", src)
    add(case, "envelope", "window VT", b["vt_window"], "-", "A", "0.45-0.65" if R else "0.65-0.80", "assumed")
    add(case, "envelope", "infiltration", b["infiltration_ach"], "1/h", "P", "-", src)
    if R:
        add(case, "internal", "occupancy density", b["people_m2_per_person"], "m2/person", "P", "-", src)
        add(case, "internal", "lighting / equipment", f"{b['lights_w_m2']} / {b['equip_w_m2']}", "W/m2", "P", "-", src)
        add(case, "internal", "setback / setup", f"{b['heat_setback']} / {b['cool_setup']}", "C", "A", "-", "assumed (then calibrated setback)")
        add(case, "internal", "occupied hours", f"{b['occ_start']}:00 + {b['occ_hours']} h", "-", "P", "-", src)
    else:
        add(case, "internal", "occupant density, sensible gain", f"{b['people_m2']} p/m2, {b['people_sensible_w']} W", "-", "A", "0.02-0.05 p/m2", "assumed")
        add(case, "internal", "lighting / equipment", f"{b['lights_w_m2']} / {b['equip_w_m2']}", "W/m2", "A", "4-8 / 3-8", "assumed")
        add(case, "internal", "hourly schedules", "workbook 'Hourly Schedules'", "-", "A", "-", "workbook; labelled illustrative in source")
        add(case, "internal", "heating / cooling season", "15 Nov-15 Mar / 15 Jun-15 Sep", "-", "P", "-", src)
    add(case, "internal", "set-points heat/cool", f"{b['heat_sp']} / {b['cool_sp']}", "C", "P", "-", src)
    add(case, "plant", "heating / cooling COP", f"{b['heat_cop']} / {b['cool_cop']}", "-", "P" if R else "A", "-" if R else "2.0-4.0 (solved in calibration)", src)
    for k, v in cal.items():
        add(case, "calibration", k, round(v, 4) if isinstance(v, float) else v, "-", "C", "calibration bounds in calibration_results.json",
            "fitted to measured monthly data (2017 Regensburg / 2022 Xi'an)", "fitted value; not a measured property")
    g = lca.GRID[case]
    add(case, "carbon", "grid emission factor (2027 start)", g["ef0"], "kgCO2/kWh", "P", "decarbonisation scenarios static/moderate/deep", g["src"])
    add(case, "carbon", "grid trajectory moderate / deep", f"{g['moderate']} / {g['deep']}", "(year, kg/kWh)", "A", "-", "scenario assumption")
    for k, v in lca.PRICE[case].items():
        add(case, "cost", k, v, "currency units per unit", "A", "+/-30 %", "assumed unit cost (not market-verified)")
    w = S.WIND[case]; add(case, "structure", "characteristic wind pressure", w["wk"], "Pa", "C", "V_w 0.15-0.40, mu_theta 0.9-1.1", w["basis"])
add("all", "structure", "post spacing", S.SPACING, "m", "A", "-", "assumed")
for k, v in S.DEAD.items(): add("all", "structure", f"dead load {k}", v, "N/m2", "A", "-", "assumed")
add("all", "structure", "Al 6063-T6 f_o", S.F_O / 1e6, "MPa", "P", "-", "EN 1999-1-1 Table 3.2b")
for k, (r, u, c, src) in lca.F.items():
    add("all", "carbon factor", k, r[1], u, c, f"{r[0]}-{r[2]} (triangular in Monte Carlo)", src)
add("Harare", "all", "all Harare inputs and results", "as published", "-", "P*", "-", "original manuscript (rev7); code/data package not supplied for this revision", "not re-run")
reg = pd.DataFrame(rows)

meas = pd.DataFrame([
    dict(case="Regensburg", dataset="monthly heating/cooling electricity 2017-2018", class_="P (measured)", source=REG_SRC,
         use="calibration 2017, unseen validation 2018", caveat="converted to delivered heat/cold with published COPs (hypothesis H2) - labelled measured-equivalent"),
    dict(case="Regensburg", dataset="DWD station 04104 hourly air temp, wind, pressure, humidity, cloud 2017-18", class_="P (measured)", source="opendata.dwd.de", use="actual-year EPW", caveat="gaps filled (cloud 68/419 h, diffuse 380/54 h)"),
    dict(case="Regensburg", dataset="DWD station 05404 Weihenstephan hourly global/diffuse irradiance 2017-18", class_="P (measured)", source="opendata.dwd.de", use="actual-year EPW", caveat="77 km from site; nearest station with solar data"),
    dict(case="Regensburg", dataset="TMYx Regensburg-Oberhub 2011-2025", class_="P (derived typical year)", source="climate.onebuilding.org", use="design/optimisation year", caveat="typical, not measured year"),
    dict(case="Xian", dataset="monthly building electricity 2022", class_="P (measured)", source=XI_SRC, use="calibration (all months) and leave-one-month-out validation", caveat="simulated with CSWD typical year, not 2022 weather"),
    dict(case="Xian", dataset="CSWD Xi'an 570360 EPW", class_="P (typical year)", source="workbook 'Weather Hourly' = CSWD EPW (verified identical)", use="calibration and design", caveat="typical year"),
    dict(case="Xian", dataset="published TRNSYS monthly predictions", class_="P (published simulation)", source=XI_SRC, use="comparison only", caveat="not measured"),
    dict(case="Harare", dataset="none", class_="-", source="-", use="-", caveat="no monitored data; synthetic weather year from monthly normals (as published)"),
])
tools = pd.DataFrame([
    dict(tool="EnergyPlus", version="25.2.0 (pyenergyplus-lbnl wheel)", status="ran in cloud container", note="IdealLoads; EMS replay of EC/louvre states"),
    dict(tool="OpenSeesPy", version="3.8", status="ran in cloud container", note="3D elasticBeamColumn facade frames"),
    dict(tool="MATLAB", version="R2026a", status="ran: R2026a Update 5 on the authors' workstation, 11-Dec-2026; all checks agreed (verification/results/results_matlab_log.txt)", note="independent frame, FORM, 5R1C and surrogate re-implementation"),
    dict(tool="GNU Octave", version="container", status="ran: frame check only (superseded by MATLAB run)", note="verify_frame.m reproduced OpenSeesPy M and d to 1e-15; fmincon/LSBoost not available"),
    dict(tool="Stata", version="StataMP 18", status="do-file prepared and copied to the user's PC; not executed (workstation screen locked when due to run)", note="independent nonparametric tests and validation statistics"),
    dict(tool="IfcOpenShell", version="0.9.0", status="ran in cloud container", note="IFC4 write-back and round trip"),
    dict(tool="pymoo / scikit-learn / SALib / pvlib / numba", version="see run manifest", status="ran in cloud container", note=""),
    dict(tool="original Harare code package (rev7)", version="-", status="NOT AVAILABLE", note="Harare numbers kept as published"),
])
hashes = []
for root in (f"{D}/raw", f"{D}/derived"):
    for dp, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(dp, f)
            if os.path.getsize(p) < 3e8:
                hashes.append(dict(file=p.replace(LCBF_ROOT + "/", ""), bytes=os.path.getsize(p), sha256=hashlib.sha256(open(p, "rb").read()).hexdigest(),
                                   usable=("NO - Cloudflare challenge page, not data" if ("x6xwvb2r9r" in p or "5kskbt6w2s" in p) and not f.endswith(".json") else "yes")))
cls = pd.DataFrame([dict(code="P", meaning="published or measured value, used as given"), dict(code="P*", meaning="published in the original manuscript; not re-derived here"),
                    dict(code="C", meaning="calculated from published data or fitted in calibration (method documented)"),
                    dict(code="A", meaning="assumed engineering input; range propagated in uncertainty analysis"),
                    dict(code="R", meaning="reconstructed geometry (no drawings); conceptual"), dict(code="S", meaning="simulated output of this study")])
with pd.ExcelWriter(f"{O}/register/LCBF_provenance_assumption_register.xlsx") as w:
    cls.to_excel(w, sheet_name="evidence_classes", index=False); reg.to_excel(w, sheet_name="inputs_and_assumptions", index=False)
    meas.to_excel(w, sheet_name="measured_and_weather_data", index=False); tools.to_excel(w, sheet_name="tools_and_substitutions", index=False)
    pd.DataFrame(hashes).to_excel(w, sheet_name="file_hashes", index=False)
print(len(reg), "rows;", len(hashes), "files hashed")
