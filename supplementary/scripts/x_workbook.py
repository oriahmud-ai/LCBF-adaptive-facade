"""Additional_Analysis.xlsx: the integrated analyses of the revision with live formulas where a quantity is derived
(break-even, climate-swap changes, joint-probability ratios); other sheets tabulate result files with their source."""
from common import *
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter as CL
from openpyxl.comments import Comment

RES = "results"; J = lambda f: json.load(open(f"{RES}/{f}.json"))
R1, R2, R3, R4, R5, R5H, R6, R7, V0 = (J(x) for x in ("r1_breakeven", "r2_interactions", "r3_comfort_constrained", "r4_joint_probability",
                                                    "r5_climate_mechanisms", "r5_climate_mechanisms_hist", "r6_conservatism", "r7_radiance_daylight", "v0_reproduce_typical"))
LAB = {"Harare": "Harare", "Regensburg": "Regensburg", "Xian": "Xi'an"}
F = "Arial"; BLUE = Font(name=F, color="0000FF"); BLACK = Font(name=F); GREEN = Font(name=F, color="008000"); BOLD = Font(name=F, bold=True)
HEAD = PatternFill("solid", fgColor="DCE6F1"); KEY = PatternFill("solid", fgColor="FFFF00")
thin = Side(style="thin", color="999999")
wb = Workbook(); wb.remove(wb.active)

def sheet(name, title, note):
    ws = wb.create_sheet(name); ws["A1"] = title; ws["A1"].font = Font(name=F, bold=True, size=12)
    ws["A2"] = note; ws["A2"].font = Font(name=F, italic=True, size=9); ws["A2"].alignment = Alignment(wrap_text=False)
    return ws

def header(ws, r, cols, c0=1):
    for j, h in enumerate(cols):
        c = ws.cell(r, c0 + j, h); c.font = BOLD; c.fill = HEAD; c.alignment = Alignment(wrap_text=True, vertical="center", horizontal="center")
        c.border = Border(bottom=thin)
    ws.row_dimensions[r].height = 45

def put(ws, r, c, v, font=BLACK, fmt=None):
    cell = ws.cell(r, c, v); cell.font = font
    if fmt: cell.number_format = fmt
    return cell

def widths(ws, w):
    for i, x in enumerate(w): ws.column_dimensions[CL(i + 1)].width = x

# ------------------------------------------------------------------ README
ws = sheet("README", "Additional analyses for the revised manuscript (Sections 2.7 and 4.10)", "Built by x_workbook.py from results/*.json (Computational_Scripts.zip). Arial; blue = input copied from a result file or the archive; black = formula; green = link to another sheet.")
rows = [("Sheet", "Content", "Source"),
        ("Grid_EF", "Year-resolved grid emission factors (formulas from EF0, target and target year) and the decarbonisation weight w_t of Eq. (19)", "scripts/lcbf_mc/lca.py GRID (repository); START = 2027"),
        ("Savings_by_year", "Annual saving of imported electricity dE_t = -(B6_t(x) - B6_t(D0)) / EF0 (static pathway) per design", "outputs/<case>/wlc_v3/wlc_results.json (archived, design-year weather)"),
        ("BreakEven", "Eqs. (17)-(20): dC_e, E_min, C_max, dWLC(60) and delta* as live formulas; Python values alongside with differences", "r1_breakeven.py"),
        ("Boundary_audit", "Findings 1 and 3: incremental vs whole-building change of WLC per design and pathway", "r1_breakeven.json (_boundary)"),
        ("ClimateSwap_design", "Nine building-climate cases, design-year weather (TMYx / CSWD): 5R1C-only values and EnergyPlus-corrected values; change vs D0 as formulas", "r5_climate_mechanisms.py (LCBF_WX=typ)"),
        ("ClimateSwap_hist", "Same with the measured historical weather years (robustness check)", "r5_climate_mechanisms.py (LCBF_WX=hist)"),
        ("GP_domain", "Position of each swapped case relative to the training domain of the EnergyPlus correction", "r5_climate_mechanisms.json, gp_domain"),
        ("Mechanisms", "Own-climate mechanism runs: season-aware control, dimming, PV removal, grid swap, WWR and rotation sweeps", "r5_climate_mechanisms.json, own"),
        ("Climate_indicators", "HDD18, CDD18, GHI, vertical irradiation of the weather files", "r5 climate_indicators()"),
        ("ComfortConstrained", "Eq. (21): minimum WLC under comfort requirements and its increase", "r3_comfort_constrained.py"),
        ("Interactions", "Oriented Spearman matrices and Sobol S1/ST (Eq. 22)", "r2_interactions.py"),
        ("JointProbability", "Eq. (23): P_joint, CI, marginals, product of marginals (formula) and ratio (formula), by grid pathway", "r4_joint_probability.py"),
        ("UA_mechanism", "Finding 4: plain vs uncertainty-aware incumbents, slack and margins", "r6_conservatism.py"),
        ("Radiance_daylight", "Zone-mean Radiance UDI, UDI exceeded / fell short, sDA, illuminance (Finding 2)", "outputs/<case>/radiance_v3/radiance_v3_results.json"),
        ("Operational_energy", "End-use breakdown of the seven designs (Fig. 22): heating/cooling demand and electricity, lighting, equipment, base load, PV; EUI and net as formulas with a closure check", "g0_operational.py"),
        ("Operational_states", "Façade operating-state hours (EC tint x louvre) over occupied daylit hours (Fig. 21); shares as formulas", "g0_operational.py"),
        ("Climate_monthly", "Monthly temperature, GHI and vertical façade irradiation of the design-year files (Fig. S15)", "g0_operational.py"),
        ("Weather_QC", "QCRad DNI check of the design-year files and the Xi'an corrected-file sensitivity (Fig. S20, Table S50); changes as formulas", "r8_xian_dni_qc.py"),
        ("Reproduction", "Re-evaluation of the 21 archived final designs with the design-year weather (relative differences)", "v0_reproduce_typical.py"),
        ("", "", ""),
        ("Weather", "Harare TMYx 2011-2025 (SHA-256 f6d9a01a...), Regensburg TMYx 2011-2025 (c1a962aa...), Xi'an CSWD (bbb04112...); climate.onebuilding.org; identical to the provenance register.", ""),
        ("Scope", "WLC objective scope as in the manuscript: Harare whole building; Regensburg and Xi'an incremental. Break-even uses incremental scope throughout.", ""),
        ("Units", "kWh/m2 and kg CO2e/m2 per m2 gross floor area; 60-year study period; EF in kg CO2e/kWh.", "")]
for i, r in enumerate(rows):
    for j, v in enumerate(r):
        c = ws.cell(4 + i, 1 + j, v); c.font = BOLD if i == 0 else BLACK; c.alignment = Alignment(wrap_text=True, vertical="top")
widths(ws, [20, 95, 60])

# ------------------------------------------------------------------ Grid_EF
ws = sheet("Grid_EF", "Grid emission factor paths (kg CO2e/kWh)", "EF_t = EF0 + (EF_target - EF0) * min(1, (year - 2027) / (target year - 2027)); w_t = min(1, (year - 2027)/(moderate target year - 2027)). Inputs in rows 5-8 (blue).")
SC = ("static", "moderate", "deep")
header(ws, 4, ["Parameter"] + [f"{LAB[c]} {s}" for c in CASES for s in SC] + [f"{LAB[c]} w_t" for c in CASES])
put(ws, 5, 1, "EF0"); put(ws, 6, 1, "EF target"); put(ws, 7, 1, "Target year"); put(ws, 8, 1, "Start year")
col = {}
for i, c in enumerate(CASES):
    g = lca.GRID[c]
    for j, s in enumerate(SC):
        k = 2 + 3 * i + j; col[(c, s)] = k
        put(ws, 5, k, g["ef0"], BLUE, "0.0000"); put(ws, 6, k, g["ef0"] if s == "static" else g[s][1], BLUE, "0.0000")
        put(ws, 7, k, 2027 if s == "static" else g[s][0], BLUE, "0"); put(ws, 8, k, lca.START, BLUE, "0")
        ws.cell(5, k).comment = Comment(g["src"][:250], "LCBF")
    kw = 11 + i; col[(c, "w")] = kw; put(ws, 7, kw, g["moderate"][0], BLUE, "0"); put(ws, 8, kw, lca.START, BLUE, "0")
put(ws, 10, 1, "Year", BOLD)
Y0 = 11
for t in range(60):
    r = Y0 + t; put(ws, r, 1, lca.START + t, BLUE, "0")
    for (c, s), k in col.items():
        L = CL(k)
        if s == "w":
            ws.cell(r, k, f"=MIN(1,MAX(0,($A{r}-{L}$8)/({L}$7-{L}$8)))").number_format = "0.000"
        elif s == "static":
            ws.cell(r, k, f"={L}$5").number_format = "0.0000"
        else:
            ws.cell(r, k, f"={L}$5+({L}$6-{L}$5)*MIN(1,MAX(0,($A{r}-{L}$8)/({L}$7-{L}$8)))").number_format = "0.0000"
put(ws, Y0 + 61, 1, "Sum 60 a", BOLD)
for (c, s), k in col.items():
    ws.cell(Y0 + 61, k, f"=SUM({CL(k)}{Y0}:{CL(k)}{Y0 + 59})").number_format = "0.000"
widths(ws, [14] + [13] * 12)
EFROW0, EFROW1 = Y0, Y0 + 59

# check against library
mx = 0
for c in CASES:
    for s in ("moderate", "deep"):
        g = lca.GRID[c]; y = lca.START + np.arange(60); w = np.clip((y - lca.START) / (g[s][0] - lca.START), 0, 1)
        mx = max(mx, np.abs(g["ef0"] + (g[s][1] - g["ef0"]) * w - lca.ef_path(c, s)[:60]).max())
print("EF formula vs library max abs diff", mx)

# ------------------------------------------------------------------ Savings_by_year
ws = sheet("Savings_by_year", "Annual saving of imported electricity against D0 (kWh/m2 per year)", "dE_t = -(B6_t(x) - B6_t(D0)) / EF0 from the archived static-pathway B6 series (archived Python output; inputs in blue).")
DES = ("D0_ECL", "O1", "O2", "B1_best", "B4_a0", "B4_a0.05")
header(ws, 4, ["Year"] + [f"{LAB[c]} {k}" for c in CASES for k in DES])
scol = {}
for t in range(60): put(ws, 5 + t, 1, lca.START + t, BLUE, "0")
for i, c in enumerate(CASES):
    W = wlc_results(c)["designs"]; g = lca.GRID[c]
    for j, k in enumerate(DES):
        kk = 2 + 6 * i + j; scol[(c, k)] = kk
        S_t = -(np.array(W[k]["static"]["B6_y"]) - np.array(W["D0"]["static"]["B6_y"])) / g["ef0"]
        for t in range(60): put(ws, 5 + t, kk, float(S_t[t]), BLUE, "0.000")
widths(ws, [8] + [12] * 18)
SR0, SR1 = 5, 64

# ------------------------------------------------------------------ BreakEven
ws = sheet("BreakEven", "Carbon break-even, Eqs. (17)-(20), incremental scope, 60 years", "Black cells are formulas on Grid_EF and Savings_by_year; columns V-X repeat the Python results (blue) and Y-AA give the differences.")
hd = ["Building", "Design", "dA1-A5 (kg/m2)", "dB4 (kg/m2)", "dC3-C4 (kg/m2)", "dC_maint (kg/m2)", "dC_e (kg/m2)", "Mean saving dE (kWh/m2a)",
      "sum EF static", "sum EF moderate", "sum EF deep", "E_min static", "E_min moderate", "E_min deep", "C_max static", "C_max moderate", "C_max deep",
      "dWLC60 static", "dWLC60 moderate", "dWLC60 deep", "delta*", "Python dWLC60 moderate", "Python E_min moderate", "Python delta*", "diff dWLC60", "diff E_min", "diff delta*", "Meets break-even (moderate)?"]
header(ws, 4, hd); r = 5
for c in CASES:
    W = wlc_results(c)["designs"]; m0 = W["D0"]["moderate"]["modules"]
    for k in DES:
        m = W[k]["moderate"]["modules"]; v = R1[c]["designs"][k]
        put(ws, r, 1, LAB[c]); put(ws, r, 2, k)
        put(ws, r, 3, m["A1_A3"] + m["A4"] + m["A5"] - (m0["A1_A3"] + m0["A4"] + m0["A5"]), BLUE, "0.0")
        put(ws, r, 4, m["B4"] - m0["B4"], BLUE, "0.0"); put(ws, r, 5, m["C3_C4"] - m0["C3_C4"], BLUE, "0.0")
        put(ws, r, 6, 0, BLUE, "0.0"); ws.cell(r, 6).comment = Comment("Maintenance carbon is not covered by the inventory (no datasets); set to 0 and stated as a limitation.", "LCBF")
        ws.cell(r, 7, f"=SUM(C{r}:F{r})").number_format = "0.0"
        sc = CL(scol[(c, k)]); srng = f"Savings_by_year!{sc}${SR0}:{sc}${SR1}"
        ws.cell(r, 8, f"=AVERAGE({srng})").number_format = "0.00"
        for j, s in enumerate(SC):
            ec = CL(col[(c, s)]); erng = f"Grid_EF!{ec}${EFROW0}:{ec}${EFROW1}"
            ws.cell(r, 9 + j, f"=SUM({erng})").number_format = "0.00"
            ws.cell(r, 12 + j, f"=G{r}/{CL(9 + j)}{r}").number_format = "0.00"
            ws.cell(r, 15 + j, f"=SUMPRODUCT({srng},{erng})").number_format = "0.0"
            ws.cell(r, 18 + j, f"=G{r}-{CL(15 + j)}{r}").number_format = "+0.0;-0.0;0.0"
        wc = CL(col[(c, "w")]); wr = f"Grid_EF!{wc}${EFROW0}:{wc}${EFROW1}"; e0 = f"Grid_EF!{CL(col[(c, 'static')])}$5"
        ws.cell(r, 21, f'=IF(SUM({srng})<=0,"never",({e0}*SUM({srng})-G{r})/({e0}*SUMPRODUCT({srng},{wr})))').number_format = "0.00"
        put(ws, r, 22, v["moderate"]["dWLC_60"], BLUE, "0.0"); put(ws, r, 23, v["moderate"]["E_min_60"], BLUE, "0.00")
        ds = v["delta_star_60"]; put(ws, r, 24, ds if ds == ds else "never", BLUE, "0.00")
        ws.cell(r, 25, f"=S{r}-V{r}").number_format = "0.000"; ws.cell(r, 26, f"=M{r}-W{r}").number_format = "0.000"
        ws.cell(r, 27, f'=IF(ISNUMBER(U{r}),IF(ISNUMBER(X{r}),U{r}-X{r},"n/a"),IF(U{r}=X{r},0,"check"))').number_format = "0.000"
        ws.cell(r, 28, f'=IF(H{r}>=M{r},"yes","no")')
        r += 1
put(ws, r + 1, 1, "delta* > 1: beneficial even with full decarbonisation by the moderate target year; 0-1: stops paying back beyond delta*; negative or 'never': never pays back.")
widths(ws, [12, 11] + [11] * 26); ws.freeze_panes = "C5"

# ------------------------------------------------------------------ Boundary audit
ws = sheet("Boundary_audit", "Assessment boundary audit (Findings 1 and 3)", "Change of WLC against D0 in incremental and whole-building scope (archived WLC records; formulas give the % change).")
header(ws, 4, ["Building", "Design", "Pathway", "WLC incremental D0", "WLC incremental x", "WLC whole D0", "WLC whole x", "Change incremental (%)", "Change whole (%)"])
r = 5
for c in CASES:
    fd = final_designs(c)
    for k in ("D0_ECL", "O1", "O2", "B1_best", "B4_a0"):
        put(ws, r, 1, LAB[c]); put(ws, r, 2, k); put(ws, r, 3, "moderate")
        put(ws, r, 4, fd["D0"]["r"]["WLC_increment"], BLUE, "0.0"); put(ws, r, 5, fd[k]["r"]["WLC_increment"], BLUE, "0.0")
        put(ws, r, 6, fd["D0"]["r"]["WLC_whole"], BLUE, "0.0"); put(ws, r, 7, fd[k]["r"]["WLC_whole"], BLUE, "0.0")
        ws.cell(r, 8, f"=E{r}/D{r}-1").number_format = "+0.0%;-0.0%"; ws.cell(r, 9, f"=G{r}/F{r}-1").number_format = "+0.0%;-0.0%"
        r += 1
widths(ws, [12, 12, 11, 14, 14, 14, 14, 14, 14])

# ------------------------------------------------------------------ Climate swap
def swap_sheet(R, name, title):
    ws = sheet(name, title, "Rows: building (own construction, calibration, schedules, controller, grid) x weather. 5R1C-only = uncorrected reduced-order chain used for all nine cases; GP = EnergyPlus-corrected (valid only for own climate). Change columns are formulas.")
    Q = [("eui_kwh_m2", "EUI"), ("heat_kwh_m2", "Heating"), ("cool_kwh_m2", "Cooling"), ("pv_kwh_m2", "PV"), ("UDI", "UDI"), ("fglare", "Glare share"), ("overheat_h", "Overheating h"), ("WLC", "WLC")]
    hd = ["Building", "Weather", "Design"] + [f"{l} (5R1C)" for _, l in Q] + ["WLC (GP)", "dWLC vs D0, 5R1C (%)", "dWLC vs D0, GP (%)", "dEUI vs D0 (5R1C)", "dUDI vs D0 (5R1C)", "dOverheating vs D0 (5R1C)"]
    header(ws, 4, hd); r = 5
    for g in CASES:
        for w in CASES:
            v = R["swap"][f"{g}|{w}"]; r0 = r
            for k in ("D0", "D0_ECL", "O1", "O2", "B1_best"):
                put(ws, r, 1, LAB[g]); put(ws, r, 2, LAB[w]); put(ws, r, 3, k)
                for j, (qk, _) in enumerate(Q): put(ws, r, 4 + j, v[k]["nogp"][qk], BLUE, "0.000" if qk in ("UDI", "fglare") else "0.0")
                put(ws, r, 12, v[k]["WLC"], BLUE, "0.0")
                ws.cell(r, 13, f"=K{r}/K${r0}-1").number_format = "+0.0%;-0.0%;0.0%"
                ws.cell(r, 14, f"=L{r}/L${r0}-1").number_format = "+0.0%;-0.0%;0.0%"
                ws.cell(r, 15, f"=D{r}-D${r0}").number_format = "+0.0;-0.0;0.0"
                ws.cell(r, 16, f"=H{r}-H${r0}").number_format = "+0.000;-0.000;0.000"
                ws.cell(r, 17, f"=J{r}-J${r0}").number_format = "+0;-0;0"
                if g == w:
                    for cc in range(1, 18): ws.cell(r, cc).fill = PatternFill("solid", fgColor="F2F2F2")
                r += 1
    widths(ws, [12, 12, 10] + [11] * 14); ws.freeze_panes = "D5"
swap_sheet(R5, "ClimateSwap_design", "Nine-case climate swap, design-year weather (Fig. 19)")
swap_sheet(R5H, "ClimateSwap_hist", "Nine-case climate swap, measured historical weather years (Supplementary Fig. S11)")

ws = sheet("GP_domain", "Training domain of the EnergyPlus correction in each swapped case", "Qh, Qc: annual 5R1C heating/cooling (kWh/m2) used as GP features; nn ratio = nearest-neighbour distance to training set / 95th percentile of training NN distances.")
header(ws, 4, ["Building", "Weather", "Design", "Qh", "Qh train min", "Qh train max", "Qc", "Qc train min", "Qc train max", "In range", "NN distance", "NN95 train", "NN ratio"])
r = 5
for g in CASES:
    for w in CASES:
        for k in ("D0", "D0_ECL", "B1_best"):
            d = R5["swap"][f"{g}|{w}"][k]["gp_domain"]
            vals = [LAB[g], LAB[w], k, d["Qh"], d["Qh_train"][0], d["Qh_train"][1], d["Qc"], d["Qc_train"][0], d["Qc_train"][1], None, d["nn_dist"], d["nn95_train"]]
            for j, x in enumerate(vals):
                if x is not None: put(ws, r, 1 + j, x, BLUE if j >= 3 else BLACK, "0.0" if j >= 3 else None)
            ws.cell(r, 10, f'=IF(AND(D{r}>=E{r},D{r}<=F{r},G{r}>=H{r},G{r}<=I{r}),"yes","NO")')
            ws.cell(r, 13, f"=K{r}/L{r}").number_format = "0.0"; r += 1
widths(ws, [12, 12, 10] + [11] * 10)

# ------------------------------------------------------------------ Mechanisms
ws = sheet("Mechanisms", "Mechanism runs in each building's own design-year climate (EnergyPlus-corrected chain)", "Change vs D0 as formulas; for dimming runs the reference is D0 with dimming. WWR and rotation sweeps: D0 and D0_ECL re-simulated for each variant.")
header(ws, 4, ["Building", "Run", "Reference", "WLC run", "WLC reference", "Change (%)", "EUI run", "UDI run", "Overheating h run", "Lighting sched (kWh/m2a)", "Lighting dimmed (kWh/m2a)"])
r = 5
for g in CASES:
    o = R5["own"][g]; S0 = R5["swap"][f"{g}|{g}"]
    runs = [("D0_ECL (base)", S0["D0_ECL"], "D0", S0["D0"]), ("O2 (base)", S0["O2"], "D0", S0["D0"]), ("B1_best (base)", S0["B1_best"], "D0", S0["D0"])]
    for k in ("D0_ECL_season_aware", "O2_season_aware", "B1_best_noPV", "O1_noPV", "O2_noPV"): runs.append((k, o[k], "D0", S0["D0"]))
    for k in ("D0_ECL_dimming", "O2_dimming", "B1_best_dimming"): runs.append((k, o[k], "D0_dimming", o["D0_dimming"]))
    for gc in CASES:
        for k in ("D0_ECL", "B1_best", "O2"): runs.append((f"{k}_grid_{gc}", o[f"{k}_grid_{gc}"], f"D0_grid_{gc}", o[f"D0_grid_{gc}"]))
    for m, vv in o["sweeps"]["wwr_mult"].items(): runs.append((f"D0_ECL WWR x{m}", vv["D0_ECL"], f"D0 WWR x{m}", vv["D0"]))
    for m, vv in o["sweeps"]["north_axis"].items():
        if m != "180.0": runs.append((f"D0_ECL rotated {m} deg", vv["D0_ECL"], f"D0 rotated {m} deg", vv["D0"]))
    for lab, a, rl, b in runs:
        put(ws, r, 1, LAB[g]); put(ws, r, 2, lab); put(ws, r, 3, rl); put(ws, r, 4, a["WLC"], BLUE, "0.0"); put(ws, r, 5, b["WLC"], BLUE, "0.0")
        ws.cell(r, 6, f"=D{r}/E{r}-1").number_format = "+0.0%;-0.0%;0.0%"
        put(ws, r, 7, a["eui_kwh_m2"], BLUE, "0.0"); put(ws, r, 8, a["UDI"], BLUE, "0.000"); put(ws, r, 9, a["overheat_h"], BLUE, "0")
        if "lighting_kwh_m2_dimmed" in a: put(ws, r, 10, a["lighting_kwh_m2_sched"], BLUE, "0.0"); put(ws, r, 11, a["lighting_kwh_m2_dimmed"], BLUE, "0.0")
        r += 1
widths(ws, [12, 28, 20, 11, 12, 11, 10, 10, 12, 14, 14])

ws = sheet("Climate_indicators", "Climate indicators of the weather files", "From the EPW files (8,760 h): degree-days from daily mean temperatures, base 18 C; irradiation in kWh/m2 per year.")
header(ws, 4, ["Weather", "File", "T mean (C)", "T min (C)", "T max (C)", "HDD18", "CDD18", "CDD24", "GHI", "Vertical S", "Vertical E", "Vertical N", "Vertical W"])
r = 5
for lab, R in (("design year", R5), ("historical", R5H)):
    for c in CASES:
        cl = R["climate"][c]
        vals = [f"{LAB[c]} ({lab})", R["weather_files"][c], cl["T_mean"], cl["T_min"], cl["T_max"], cl["HDD18"], cl["CDD18"], cl["CDD24"], cl["GHI_kWh_m2"]] + [cl["vertical_kWh_m2"][o] for o in "SENW"]
        for j, x in enumerate(vals): put(ws, r, 1 + j, x, BLUE if j >= 2 else BLACK, "0.0" if j >= 2 else None)
        r += 1
widths(ws, [24, 52] + [10] * 11)

# ------------------------------------------------------------------ Comfort constrained
ws = sheet("ComfortConstrained", "Comfort-constrained carbon (Eq. 21) on 1,500 full-physics designs per building", "Minimum WLC under each requirement and its increase over the base-constraint minimum (formula).")
header(ws, 4, ["Building", "Requirement", "Level", "Feasible designs", "Min WLC", "Base min WLC", "Increase (%)", "EUI", "UDI", "Glare share", "Overheating h"])
r = 5
for c in CASES:
    d = R3[c]; base = r
    rows_ = [("base constraints of Eq. (12)", "", d["base"])]
    for sw_, lv in d["sweeps"].items():
        for lev, v in lv.items(): rows_.append((sw_, lev, v))
    for nm, lev, v in rows_:
        if not isinstance(v, dict) or v.get("WLC") is None: continue
        put(ws, r, 1, LAB[c]); put(ws, r, 2, nm); put(ws, r, 3, lev); put(ws, r, 4, v.get("n_feasible"), BLUE, "0")
        put(ws, r, 5, v["WLC"], BLUE, "0.0"); ws.cell(r, 6, f"=E${base}").number_format = "0.0"
        ws.cell(r, 7, f"=E{r}/F{r}-1").number_format = "+0.0%;-0.0%;0.0%"
        put(ws, r, 8, v.get("EUI"), BLUE, "0.0"); put(ws, r, 9, v.get("UDI"), BLUE, "0.000"); put(ws, r, 10, v.get("fglare"), BLUE, "0.000"); put(ws, r, 11, v.get("overheat_h"), BLUE, "0")
        r += 1
widths(ws, [12, 30, 8, 10, 11, 12, 11, 9, 9, 10, 12])
COMFORT_ROWS = r - 5

# ------------------------------------------------------------------ Interactions
ws = sheet("Interactions", "Oriented Spearman correlations (Eq. 22) and Sobol indices", "Positive oriented rho: both indicators improve together. Sobol from gradient-boosted surrogates (N = 2,048 base samples).")
r = 4
for c in CASES:
    d = R2[c]; labs = d["indicators"] if isinstance(d["indicators"][0], str) else [l for _, l in d["indicators"]]
    put(ws, r, 1, f"{LAB[c]}: oriented Spearman rho (n = {d['n']})", BOLD); r += 1
    header(ws, r, [""] + labs); r += 1
    for i, a in enumerate(labs):
        put(ws, r, 1, a, BOLD)
        for j in range(len(labs)):
            x = d["spearman"][i][j]
            if x is not None and x == x: put(ws, r, 2 + j, x, BLUE, "0.00")
        r += 1
    r += 1
    put(ws, r, 1, f"{LAB[c]}: Sobol indices (S1 / ST) and interaction share I_y = 1 - sum S1", BOLD); r += 1
    so = d["sobol"]; names = list(next(iter(so.values()))["S1"].keys())
    header(ws, r, ["Output", "CV R2", "I_y"] + [f"S1 {n}" for n in names] + [f"ST {n}" for n in names]); r += 1
    for y, v in so.items():
        put(ws, r, 1, v["label"]); put(ws, r, 2, v["cv_R2"], BLUE, "0.000")
        for j, n in enumerate(names):
            put(ws, r, 4 + j, v["S1"][n], BLUE, "0.000"); put(ws, r, 4 + len(names) + j, v["ST"][n], BLUE, "0.000")
        ws.cell(r, 3, f"=1-SUM({CL(4)}{r}:{CL(3 + len(names))}{r})").number_format = "0.00"
        r += 1
    r += 2
widths(ws, [26] + [11] * 30)

# ------------------------------------------------------------------ Joint probability
ws = sheet("JointProbability", "Joint probability of simultaneous improvement (Eq. 23)", "Events against D0 in the same Monte Carlo sample (N = 10,000): E = B6 lower, C = WLC lower, D = UDI >= 0.50, G = glare limit, O = overheating limit. Product and ratio are formulas.")
header(ws, 4, ["Building", "Design", "P_joint", "CI low", "CI high", "P(E)", "P(C)", "P(D)", "P(G)", "P(O)", "Product of marginals", "P_joint / product", "P_joint static grid", "P_joint moderate grid", "P_joint deep grid", "P(UDI not reduced)"])
r = 5
for c in CASES:
    for k, v in R4[c].items():
        m = v["marginals"]
        vals = [LAB[c], k, v["P_joint"], v["P_joint_CI"][0], v["P_joint_CI"][1], m["E"], m["C"], m["D"], m["G"], m["O"]]
        for j, x in enumerate(vals): put(ws, r, 1 + j, x, BLUE if j >= 2 else BLACK, "0.000" if j >= 2 else None)
        ws.cell(r, 11, f"=F{r}*G{r}*H{r}*I{r}*J{r}").number_format = "0.000"
        ws.cell(r, 12, f'=IF(K{r}>0,C{r}/K{r},"n/a")').number_format = "0.00"
        for j, s in enumerate(("0", "1", "2")): put(ws, r, 13 + j, v["P_joint_by_grid"][s], BLUE, "0.000")
        put(ws, r, 16, v["P_UDI_not_reduced"], BLUE, "0.000"); r += 1
widths(ws, [12, 12] + [11] * 14)

# ------------------------------------------------------------------ UA mechanism
ws = sheet("UA_mechanism", "Carbon penalty of uncertainty-aware constraints (Finding 4)", "Median of 30 NSGA-II incumbents (archived b1_results.json); slack < 0 means inside the limit; margin = conformal margin q (alpha = 0.10).")
header(ws, 4, ["Building", "Mode", "Median WLC", "Feasible runs", "Overheating slack (h)", "Glare slack", "LCC slack", "Median E_net (kWh/m2a)", "Median overheating (h)", "wall_ins (m)", "roof_ins (m)", "louvre", "UA penalty (%)", "Margin overheating (h)", "Margin / limit"])
r = 5
for c in CASES:
    d = R6[c]; r0 = r
    for mode in ("plain", "UA"):
        x = d[mode]; mv = x["median_v"]
        vals = [LAB[c], mode, x["WLC_median"], x["n_feasible"], x["slack_median"]["overheat_h"], x["slack_median"]["fglare"], x["slack_median"]["LCC"], x["E_net_median"], x["overheat_median"], mv.get("wall_ins"), mv.get("roof_ins"), mv.get("louvre")]
        for j, v in enumerate(vals):
            if v is not None: put(ws, r, 1 + j, v, BLUE if j >= 2 else BLACK, "0.000" if j >= 9 else "0.0" if j >= 2 else None)
        r += 1
    ws.cell(r0 + 1, 13, f"=C{r0 + 1}/C{r0}-1").number_format = "+0.00%;-0.00%"
    put(ws, r0, 14, d["margins90"]["overheat_h"], BLUE, "0"); put(ws, r0, 15, d["margin_to_constraint_scale"]["overheat_h"], BLUE, "0.0%")
widths(ws, [12, 8] + [13] * 13)

# ------------------------------------------------------------------ Radiance daylight
ws = sheet("Radiance_daylight", "Radiance daylight metrics with explicit EC states (zone means)", "UDI 100-2,000 lx; exceeded > 2,000 lx; fell short < 100 lx; sDA300/50%; glare share DGPs >= 0.40; split-flux UDI = in-loop indicator.")
header(ws, 4, ["Building", "Design", "UDI", "UDI exceeded", "UDI fell short", "Check sum", "sDA", "Glare share", "Mean work-plane lux", "Split-flux UDI", "Lux change vs D0"])
r = 5
for c in ("harare", "regensburg", "xian"):
    r0 = r
    for k, v in R7[c].items():
        vals = [c.capitalize() if c != "xian" else "Xi'an", k, v["UDI"], v["UDI_exceeded"], v["UDI_fell_short"]]
        for j, x in enumerate(vals): put(ws, r, 1 + j, x, BLUE if j >= 2 else BLACK, "0.000" if j >= 2 else None)
        ws.cell(r, 6, f"=C{r}+D{r}+E{r}").number_format = "0.000"
        put(ws, r, 7, v["sDA"], BLUE, "0.00"); put(ws, r, 8, v["fglare"], BLUE, "0.000"); put(ws, r, 9, v["lux"], BLUE, "0"); put(ws, r, 10, v["UDI_splitflux"], BLUE, "0.00")
        ws.cell(r, 11, f"=I{r}/I${r0}-1").number_format = "+0%;-0%;0%"; r += 1
widths(ws, [12, 12] + [12] * 9)


# ------------------------------------------------------------------ Operational sheets (second revision round)
G0 = J("g0_operational"); R8 = J("r8_xian_dni_qc")
ws = sheet("Operational_energy", "End-use energy of the reported designs, design-year weather (kWh/m2a)", "Heating/cooling demand EnergyPlus-corrected; electricity = demand / COP; EUI and net are formulas; closure = EUI(formula) - EUI(model) should be 0.")
cols = ["Building", "Design", "Heating demand", "Cooling demand", "COP heat", "COP cool", "Heating el.", "Cooling el.", "Lighting el.", "Equipment el.", "Base load / DHW", "EUI (formula)", "EUI (model)", "Closure", "PV", "Net = EUI - PV"]
header(ws, 4, cols); r = 5
for c in CASES:
    for k, e in G0[c]["energy"].items():
        put(ws, r, 1, LAB[c]); put(ws, r, 2, k)
        for j, q in enumerate(["heat_th", "cool_th", "cop_h", "cop_c"]): put(ws, r, 3 + j, e[q], BLUE, "0.00")
        put(ws, r, 7, f"=C{r}/E{r}", BLACK, "0.00"); put(ws, r, 8, f"=D{r}/F{r}", BLACK, "0.00")
        for j, q in enumerate(["light_el", "equip_el", "base_el"]): put(ws, r, 9 + j, e[q], BLUE, "0.00")
        put(ws, r, 12, f"=SUM(G{r}:K{r})", BLACK, "0.00"); put(ws, r, 13, e["eui"], BLUE, "0.00"); put(ws, r, 14, f"=L{r}-M{r}", BLACK, "0.000")
        put(ws, r, 15, e["pv"], BLUE, "0.00"); put(ws, r, 16, f"=L{r}-O{r}", BLACK, "0.00"); r += 1
widths(ws, [12, 12] + [11] * 14)
ws = sheet("Operational_states", "Façade operating states over occupied daylit hours (hours; shares as formulas)", "State = 3 x louvre + tint; tint 0 clear, 1 intermediate, 2 dark. 'all' = window-area-weighted mean over façades.")
cols = ["Building", "Design", "Façade", "Window (m2)"] + [f"h state {i}" for i in range(6)] + ["Total h", "Clear %", "Intermediate %", "Dark %", "Louvre deployed %"]
header(ws, 4, cols); r = 5
for c in CASES:
    for k, S in G0[c]["states"].items():
        x = final_designs(c)[k]["x"]
        if not (x.get("ec") or x.get("louvre")): continue
        for f, v in S.items():
            put(ws, r, 1, LAB[c]); put(ws, r, 2, k); put(ws, r, 3, f.strip("_")); put(ws, r, 4, v["window_m2"], BLUE, "0.0")
            for i in range(6): put(ws, r, 5 + i, v["counts"][i], BLUE, "0.0")
            put(ws, r, 11, f"=SUM(E{r}:J{r})", BLACK, "0.0")
            put(ws, r, 12, f"=IF(K{r}>0,(E{r}+H{r})/K{r},0)", BLACK, "0.0%"); put(ws, r, 13, f"=IF(K{r}>0,(F{r}+I{r})/K{r},0)", BLACK, "0.0%")
            put(ws, r, 14, f"=IF(K{r}>0,(G{r}+J{r})/K{r},0)", BLACK, "0.0%"); put(ws, r, 15, f"=IF(K{r}>0,SUM(H{r}:J{r})/K{r},0)", BLACK, "0.0%"); r += 1
widths(ws, [12, 12, 8, 10] + [9] * 11)
ws = sheet("Climate_monthly", "Monthly design-year climate (Fig. S15)", "Temperatures in deg C; irradiation in kWh/m2 per month (Hay-Davies, as in the model). Xi'an façade values computed from the file as supplied (see Weather_QC).")
cols = ["Building", "Quantity"] + list("JFMAMJJASOND") + ["Annual"]
header(ws, 4, cols); r = 5
for c in CASES:
    C_ = G0[c]["climate"]
    rows_ = [("T mean", C_["T_mean"]), ("T min", C_["T_min"]), ("T max", C_["T_max"]), ("GHI", C_["GHI_kwh_m2"])] + [(f"Façade {f} ({C_['facade_azimuth'][f]} deg)", C_["POA_kwh_m2"][f]) for f in ("N", "E", "S", "W")]
    for lab, v in rows_:
        put(ws, r, 1, LAB[c]); put(ws, r, 2, lab)
        for m in range(12): put(ws, r, 3 + m, v[m], BLUE, "0.0")
        put(ws, r, 15, f"=AVERAGE(C{r}:N{r})" if lab.startswith("T ") else f"=SUM(C{r}:N{r})", BLACK, "0.0"); r += 1
widths(ws, [12, 22] + [7] * 13)
ws = sheet("Weather_QC", "Direct-normal irradiance check (QCRad, Long and Shi 2008) and Xi'an sensitivity", "Climatological limit Sa*0.95*cos(z)^0.2 + 15 W/m2; correction (sensitivity only): Erbs decomposition of the file's GHI in failed hours. Manuscript reports values as supplied.")
q8 = R8["qc"]
info = [("Xi'an hours failing climatological limit", q8["hours_fail_climatological"]), ("Xi'an hours above extraterrestrial DNI", q8["hours_fail_physically_possible"]), ("Xi'an max DNI (W/m2)", q8["max_dni"]),
        ("Xi'an annual DNI as supplied (kWh/m2)", q8["dni_annual_kwh_m2"]), ("Xi'an annual DNI corrected (kWh/m2)", q8["dni_annual_corrected_kwh_m2"]),
        ("Harare hours failing", q8["Harare_hours_fail_climatological"]), ("Regensburg hours failing", q8["Regensburg_hours_fail_climatological"]),
        ("SHA-256 Xi'an file as supplied", q8["sha256"]), ("SHA-256 corrected copy", q8["sha256_corrected"])]
for i, (a, b) in enumerate(info): put(ws, 4 + i, 1, a); put(ws, 4 + i, 2, b, BLUE)
r = 15; header(ws, r, ["Design", "WLC supplied", "WLC corrected", "Change %", "dWLC vs D0 supplied %", "dWLC vs D0 corrected %", "EUI supplied", "EUI corrected", "Overheating supplied (h)", "Overheating corrected (h)"]); r += 1
r0 = r
for k in R8["designs"]["original"]:
    a, b = R8["designs"]["original"][k], R8["designs"]["corrected"][k]
    put(ws, r, 1, k); put(ws, r, 2, a["WLC"], BLUE, "0.0"); put(ws, r, 3, b["WLC"], BLUE, "0.0"); put(ws, r, 4, f"=100*(C{r}-B{r})/B{r}", BLACK, "0.00")
    put(ws, r, 5, f"=100*(B{r}-B${r0})/B${r0}", BLACK, "0.00"); put(ws, r, 6, f"=100*(C{r}-C${r0})/C${r0}", BLACK, "0.00")
    put(ws, r, 7, a["eui_kwh_m2"], BLUE, "0.0"); put(ws, r, 8, b["eui_kwh_m2"], BLUE, "0.0"); put(ws, r, 9, a["overheat_h"], BLUE, "0"); put(ws, r, 10, b["overheat_h"], BLUE, "0"); r += 1
r += 1; header(ws, r, ["Façade azimuth (deg)", "Irradiation supplied (kWh/m2a)", "Irradiation corrected (kWh/m2a)", "Change %"]); r += 1
for az, v in q8["facade_irradiation"].items():
    put(ws, r, 1, int(az)); put(ws, r, 2, v["original"], BLUE, "0"); put(ws, r, 3, v["corrected"], BLUE, "0"); put(ws, r, 4, f"=100*(C{r}-B{r})/B{r}", BLACK, "0.0"); r += 1
widths(ws, [40, 16, 16, 12, 14, 14, 12, 12, 14, 14])
# ------------------------------------------------------------------ Reproduction
ws = sheet("Reproduction", "Re-evaluation of archived final designs with the design-year weather", f"Maximum relative difference over all 21 designs and 12 outputs: {V0['_max_rel_diff']:.1e}.")
header(ws, 4, ["Building", "Design", "Output", "Re-evaluated", "Archived", "Difference (formula)"])
r = 5
for c in CASES:
    for k, d in V0[c].items():
        for qk, v in d.items():
            put(ws, r, 1, LAB[c]); put(ws, r, 2, k); put(ws, r, 3, qk); put(ws, r, 4, v["reeval"], BLUE, "0.0000"); put(ws, r, 5, v["archive"], BLUE, "0.0000")
            ws.cell(r, 6, f"=D{r}-E{r}").number_format = "0.0E+00"; r += 1
widths(ws, [12, 12, 16, 14, 14, 16])

for w_ in wb.worksheets:
    for row in w_.iter_rows():
        for c in row:
            if c.font is None or c.font.name != F:
                c.font = Font(name=F, bold=c.font.bold if c.font else False, italic=c.font.italic if c.font else False, color=c.font.color if c.font else None, size=c.font.size if c.font else 11)
wb.save("Additional_Analysis.xlsx"); print("saved; comfort rows", COMFORT_ROWS)
