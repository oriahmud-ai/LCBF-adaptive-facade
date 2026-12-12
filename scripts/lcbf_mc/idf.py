"""EnergyPlus 25.2 IDF generator for the semantic model (multi-zone, ideal loads).
Adaptive-facade states (EC tint x louvre) are replayed hourly by EMS 'Surface/Construction State' actuators
from Schedule:File columns produced by the same controller that runs inside the fast model."""
import math, os, numpy as np
from .model import zones, poly_area
from . import model as M

MAT = {  # name: (k W/mK, rho kg/m3, c J/kgK, absorptance) -- A (typical values, ranges in register)
    "concrete": (2.0, 2400, 900, 0.7), "mineral_wool": (0.035, 60, 1030, 0.7), "plaster": (0.7, 1400, 1000, 0.6),
    "brick": (0.70, 1800, 840, 0.7), "rc_slab": (1.74, 2400, 880, 0.7), "asphalt": (0.17, 1100, 1000, 0.9),
    "screed": (0.93, 1800, 1000, 0.7), "xps": (0.030, 35, 1450, 0.6), "gypsum": (0.25, 900, 1000, 0.5),
    "eps": (0.032, 20, 1450, 0.6), "wood": (0.13, 500, 1600, 0.5), "soil_cover": (1.0, 1800, 1000, 0.7),
}
RSI = {"wall": 0.13, "roof": 0.10, "ground": 0.17}; RSE = {"wall": 0.04, "roof": 0.04, "ground": 0.0}

def layers_for(b, kind, x):
    """Return list of (material, thickness) with a tuning layer adjusted so U matches the target."""
    U = b["U"][kind]
    if b["case"] == "Regensburg" or b.get("construction") == "insulated":   # 'insulated': imported IFC models with low declared U
        base = {"wall": [("plaster", 0.015), ("mineral_wool", None), ("concrete", 0.20), ("plaster", 0.015)],
                "roof": [("mineral_wool", None), ("concrete", 0.25)],
                "ground": [("mineral_wool", None), ("concrete", 0.20), ("screed", 0.05)]}[kind]
    elif b["case"] == "Harare":  # A: 230 mm solid brick; pitched clay-tile roof with ceiling (roof modelled as ceiling + attic resistance)
        base = {"wall": [("brick", None)],
                "roof": [("wood", 0.02), ("gypsum", None)],
                "ground": [("soil_cover", None), ("rc_slab", 0.10), ("screed", 0.03)]}[kind]
    else:
        base = {"wall": [("brick", None)],
                "roof": [("asphalt", 0.01), ("screed", None), ("rc_slab", 0.12)],
                "ground": [("soil_cover", None), ("rc_slab", 0.10), ("screed", 0.03)]}[kind]
    R_target = 1.0 / U - RSI[kind] - RSE[kind]
    R_fixed = sum(t / MAT[m][0] for m, t in base if t is not None)
    out = []
    for m, t in base:
        if t is None:
            t = max(0.005, (R_target - R_fixed) * MAT[m][0])
        out.append((m, round(t, 4)))
    # retrofit insulation (outside)
    if kind == "wall" and x.get("wall_ins", 0) > 0.005:
        out = [("eps" if x.get("m_ins") else "xps", round(x["wall_ins"], 4))] + out
    if kind == "roof" and x.get("roof_ins", 0) > 0.005:
        out = [("eps" if x.get("m_ins") else "xps", round(x["roof_ins"], 4))] + out
    return out

def u_value(layers, kind):
    return 1.0 / (RSI[kind] + RSE[kind] + sum(t / MAT[m][0] for m, t in layers))

# EC optical states (manuscript Table 2 values; A)
EC = {"vt": (0.60, 0.18, 0.01), "shgc": (0.41, 0.15, 0.09)}
LOUVRE_SF = 0.20   # A: fraction of solar gain transmitted with louvres deployed (range 0.1-0.3)
LOUVRE_VF = 0.25   # A: fraction of daylight transmitted with louvres deployed

def window_states(b, x):
    """List of (shgc, vt, U) for state index = 3*louvre + tint (tint 0..2). Non-EC windows use tint 0 only."""
    Uw = 1.8 if (b["retrofit_vars"] and x.get("new_window")) else b["U"]["window"]
    if x.get("ec"):
        Uw = min(Uw, 1.8) if b["case"] == "Xian" else Uw   # EC is a new IGU (A: U 1.8 for Xi'an)
        base = [(EC["shgc"][i], EC["vt"][i]) for i in range(3)]
    else:
        g = 0.60 if (b["retrofit_vars"] and x.get("new_window")) else b["g_window"]
        vt = 0.70 if (b["retrofit_vars"] and x.get("new_window")) else b["vt_window"]
        base = [(g, vt)] * 3
    st = []
    for louv in (0, 1):
        for g, vt in base:
            st.append((g * (LOUVRE_SF if louv else 1), vt * (LOUVRE_VF if louv else 1), Uw))
    return st

def _sched_compact(name, typ, lines):
    return f"Schedule:Compact,{name},{typ},\n  " + ",\n  ".join(lines) + ";\n"

def office_sched(b, val_on, val_off, name, typ="Fraction"):
    s, h = b["occ_start"], b["occ_hours"]
    return _sched_compact(name, typ, ["Through: 12/31", "For: Weekdays SummerDesignDay WinterDesignDay",
                                       f"Until: {s:02d}:00", str(val_off), f"Until: {s+h:02d}:00", str(val_on),
                                       "Until: 24:00", str(val_off), "For: AllOtherDays", "Until: 24:00", str(val_off)])

def hourly_sched_file(path, cols):
    np.savetxt(path, np.column_stack(cols), delimiter=",", fmt="%.4g")

def season_mask(b, season, n=8760):
    import pandas as pd
    d = pd.date_range("2001-01-01", periods=n, freq="h")
    if season is None:
        return np.ones(n, bool)
    (m1, d1), (m2, d2) = season
    md = d.month * 100 + d.day
    a, c = m1 * 100 + d1, m2 * 100 + d2
    return (md >= a) | (md <= c) if a > c else (md >= a) & (md <= c)

def write_idf(b, x, epw_path, outdir, states=None, sched=None, run_days=None, extra_outputs=True,
              calib=None):
    """states: dict facade-> int array (8760) of window state index (3*louvre+tint). sched: dict of hourly arrays
    for Xi'an occupancy/lights/equipment. calib: dict of calibration multipliers."""
    calib = calib or {}
    os.makedirs(outdir, exist_ok=True)
    zs = zones(b); H = b["storey_h"]
    o = []
    o.append("Version,25.2;\n")
    o.append(f"Building,{b['case']},{b['north_axis']},City,0.04,0.4,FullInteriorAndExterior,25,6;\n")
    o.append("Timestep,4;\nSimulationControl,No,No,No,No,Yes,No,1;\n")
    o.append("GlobalGeometryRules,UpperLeftCorner,Counterclockwise,Relative,Relative,Relative;\n")
    o.append(f"RunPeriod,annual,1,1,,12,31,,{epw_start_day(epw_path)},Yes,Yes,No,Yes,Yes;\n")
    o.append("ShadowCalculation,PolygonClipping,Periodic,20,15000;\n")
    o.append("SurfaceConvectionAlgorithm:Inside,TARP;\nSurfaceConvectionAlgorithm:Outside,DOE-2;\nHeatBalanceAlgorithm,ConductionTransferFunction;\n")
    o.append("ScheduleTypeLimits,Fraction,0,1,Continuous;\nScheduleTypeLimits,Temperature,-60,200,Continuous;\nScheduleTypeLimits,Any,,,Continuous;\nScheduleTypeLimits,Control,0,4,Discrete;\n")
    # ground temperatures (A): monthly, from EPW 2 m undisturbed series shifted toward indoor (EN ISO 13370 not applied)
    gt = ground_temps(epw_path)
    o.append("Site:GroundTemperature:BuildingSurface," + ",".join(f"{t:.1f}" for t in gt) + ";\n")
    # materials and constructions
    used = set()
    cons = {}
    for kind in ("wall", "roof", "ground"):
        ly = layers_for(b, kind, x)
        names = []
        for m, t in ly:
            mn = f"{m}_{int(round(t*1000))}mm"
            if mn not in used:
                k, rho, c, a = MAT[m]
                o.append(f"Material,{mn},MediumRough,{t},{k},{rho},{c},0.9,{a},{a};\n"); used.add(mn)
            names.append(mn)
        if kind == "ground":
            names = names[::-1][::-1]
        cons[kind] = names
        o.append(f"Construction,C_{kind}," + ",".join(names) + ";\n")
    # interior constructions
    slab_t = 0.25 if b["case"] == "Regensburg" else 0.15
    o.append(f"Material,slab_int,MediumRough,{slab_t},2.0,2400,900,0.9,0.7,0.7;\nMaterial,gyp_int,Smooth,0.0125,0.25,900,1000,0.9,0.5,0.5;\n")
    o.append("Material:AirGap,airgap_int,0.15;\n")
    o.append("Construction,C_floor_int,slab_int;\nConstruction,C_ceiling_int,slab_int;\n")
    if b["case"] in ("Xian", "Harare"):
        o.append("Material,brick_int,MediumRough,0.24,0.70,1800,840,0.9,0.7,0.7;\nConstruction,C_part,brick_int;\n")
    else:
        o.append("Construction,C_part,gyp_int,airgap_int,gyp_int;\n")
    o.append("Material,furniture,MediumSmooth,0.05,0.15,600,1600,0.9,0.5,0.5;\nConstruction,C_mass,furniture;\n")
    # window state constructions
    wst = window_states(b, x)
    for i, (g, vt, Uw) in enumerate(wst):
        o.append(f"WindowMaterial:SimpleGlazingSystem,GL{i},{Uw},{max(g,0.01):.4f},{max(vt,0.005):.4f};\nConstruction,C_win{i},GL{i};\n")
    # schedules
    if b["case"] == "Regensburg":
        o.append(office_sched(b, 1, 0, "OCC"))
        o.append(office_sched(b, 1, 0.05, "LIGHTS"))
        o.append(office_sched(b, 1, 0.10, "EQUIP"))
        hs, cs = b["heat_sp"] + calib.get("dT_heat", 0.0), b["cool_sp"] + calib.get("dT_cool", 0.0)
        o.append(office_sched(b, hs, calib.get("setback", b["heat_setback"]), "HTGSP", "Temperature"))
        o.append(office_sched(b, cs, b["cool_setup"], "CLGSP", "Temperature"))
    else:
        csvp = os.path.join(outdir, "sched.csv")
        hm, cm = season_mask(b, b["heat_season"]), season_mask(b, b["cool_season"])
        htg = np.where(hm, b["heat_sp"] + calib.get("dT_heat", 0.0), -50.0)
        clg = np.where(cm, b["cool_sp"], 100.0)
        hourly_sched_file(csvp, [sched["occ"], sched["lights"], sched["equip"], htg, clg])
        for i, nm in enumerate(["OCC", "LIGHTS", "EQUIP", "HTGSP", "CLGSP"]):
            typ = "Temperature" if "SP" in nm else "Fraction"
            o.append(f"Schedule:File,{nm},{typ},{os.path.abspath(csvp)},{i+1},0,8760,Comma,No,60;\n")
    o.append("Schedule:Constant,ALWAYS1,Any,1;\nSchedule:Constant,ACT,Any,%s;\n" % (120 if b["case"] == "Regensburg" else 110))
    o.append("ThermostatSetpoint:DualSetpoint,DUALSP,HTGSP,CLGSP;\nSchedule:Constant,CTRLTYPE,Control,4;\n")
    # window state schedules
    facades = sorted({e[2] for z in zs for e in z["ext"]})
    if states is not None:
        csvw = os.path.join(outdir, "winstate.csv")
        hourly_sched_file(csvw, [states[f] for f in facades])
        for i, f in enumerate(facades):
            o.append(f"Schedule:File,WS_{f},Any,{os.path.abspath(csvw)},{i+1},0,8760,Comma,No,60;\n")
    # zones and surfaces
    win_names = {f: [] for f in facades}
    for z in zs:
        zn = z["name"]; z0, z1 = z["z0"], z["z1"]; p = z["poly"]
        o.append(f"Zone,{zn},0,0,0,0,1,1,{H},{z['area']*H:.3f};\n")
        for i, (p1, p2, lab, az) in enumerate(z["ext"]):
            sn = f"{zn}_W{i}"
            o.append(_wall(sn, "C_wall", zn, "Outdoors", "", p1, p2, z0, z1, True))
            Lw = math.dist(p1, p2); wwr = M.wwr_of(b, x, lab)
            if wwr > 0:
                ww = Lw - 0.4; wh = min(H - 0.3, wwr * Lw * H / ww)
                sill = max(0.1, (H - wh) / 2 + 0.1) if H - wh > 0.4 else (H - wh) / 2
                wn = f"{sn}_WIN"
                o.append(_window(wn, "C_win0", sn, p1, p2, z0 + sill, z0 + sill + wh, 0.2))
                win_names[lab].append((wn, ww * wh))
                if x.get("hood", 0) > 0.01:
                    o.append(_overhang(f"{wn}_HOOD", p1, p2, z0 + sill + wh + 0.05, 0.2, x["hood"]))
        for i, (p1, p2, other) in enumerate(z["inter"]):
            sn = f"{zn}_I{i}"
            # partner surface: the other zone's edge (p2,p1) on the same floor
            other_zone = f"F{z['floor']+1}_{other}"
            j = [k for k, (q1, q2, oo) in enumerate(next(zz for zz in zs if zz['name'] == other_zone)["inter"])
                 if oo == z["key"] and abs(q1[0]-p2[0]) < 1e-6 and abs(q1[1]-p2[1]) < 1e-6][0]
            o.append(_wall(sn, "C_part", zn, "Surface", f"{other_zone}_I{j}", p1, p2, z0, z1, False))
        # floor
        if z["floor"] == 0:
            o.append(_horiz(f"{zn}_FLR", "Floor", "C_ground", zn, "Ground", "", p[::-1], z0))
        else:
            o.append(_horiz(f"{zn}_FLR", "Floor", "C_floor_int", zn, "Surface", f"F{z['floor']}_{z['key']}_CLG", p[::-1], z0))
        if z["floor"] == b["floors"] - 1:
            o.append(_horiz(f"{zn}_RF", "Roof", "C_roof", zn, "Outdoors", "", p, z1))
        else:
            o.append(_horiz(f"{zn}_CLG", "Ceiling", "C_ceiling_int", zn, "Surface", f"F{z['floor']+2}_{z['key']}_FLR", p, z1))
        if b.get("internal_mass_m2_per_zone", 0) > 0:
            o.append(f"InternalMass,{zn}_MASS,C_mass,{zn},,{b['internal_mass_m2_per_zone']*calib.get('mass_mult',1.0)};\n")
        # gains
        if b["case"] == "Regensburg":
            o.append(f"People,{zn}_PPL,{zn},OCC,Area/Person,,,{b['people_m2_per_person']},0.3,AUTOCALCULATE,ACT;\n")
        else:
            o.append(f"People,{zn}_PPL,{zn},OCC,People/Area,,{b['people_m2']},,0.3,{1-b['people_sensible_w']/110:.3f},ACT;\n")
        gm = calib.get("gain_mult", 1.0)
        o.append(f"Lights,{zn}_LTS,{zn},LIGHTS,Watts/Area,,{b['lights_w_m2']*gm},,0,0.37,0.18;\n")
        o.append(f"ElectricEquipment,{zn}_EQ,{zn},EQUIP,Watts/Area,,{b['equip_w_m2']*gm*calib.get('equip_mult',1.0)},,0,0.5,0;\n")
        ach = b["infiltration_ach"] * calib.get("inf_mult", 1.0)
        o.append(f"ZoneInfiltration:DesignFlowRate,{zn}_INF,{zn},ALWAYS1,AirChanges/Hour,,,,{ach},1,0,0,0;\n")
        # ideal loads
        vach = calib.get("vent_ach", b.get("vent_ach", 0.0))
        if vach > 1e-6:
            o.append(f"DesignSpecification:OutdoorAir,{zn}_OA,AirChanges/Hour,,,,{vach},OCC;\n")
            econ = calib.get("economizer", b.get("economizer", "DifferentialDryBulb"))
            hre = calib.get("hr_eff", b.get("hr_eff", 0.0))
            hrt = "Sensible" if hre > 0.01 else "None"
            vmax = 4.0 * z["area"] * H / 3600.0  # A: economiser/cooling air-flow limit 4 ACH
            o.append(f"ZoneHVAC:IdealLoadsAirSystem,{zn}_IL,,{zn}_SUP,,,50,13,0.0156,0.0077,NoLimit,,,LimitFlowRate,{vmax:.4f},,,,ConstantSupplyHumidityRatio,,ConstantSupplyHumidityRatio,{zn}_OA,{zn}_OAIN,None,{econ},{hrt},{hre:.3f},0;\n")
            o.append(f"OutdoorAir:NodeList,{zn}_OAIN;\n")
        else:
            o.append(f"ZoneHVAC:IdealLoadsAirSystem,{zn}_IL,,{zn}_SUP,,,50,13,0.0156,0.0077,NoLimit,,,NoLimit,,,,,ConstantSupplyHumidityRatio,,ConstantSupplyHumidityRatio;\n")
        o.append(f"ZoneHVAC:EquipmentList,{zn}_EQL,SequentialLoad,ZoneHVAC:IdealLoadsAirSystem,{zn}_IL,1,1,,;\n")
        o.append(f"ZoneHVAC:EquipmentConnections,{zn},{zn}_EQL,{zn}_SUP,,{zn}_AIR,{zn}_RET;\n")
        o.append(f"ZoneControl:Thermostat,{zn}_TSTAT,{zn},CTRLTYPE,ThermostatSetpoint:DualSetpoint,DUALSP;\n")
    # EMS replay of window states
    if states is not None and len(wst) > 1:
        for i in range(len(wst)):
            o.append(f"EnergyManagementSystem:ConstructionIndexVariable,CI{i},C_win{i};\n")
        prog_lines = []
        for f in facades:
            o.append(f"EnergyManagementSystem:Sensor,S_{f},WS_{f},Schedule Value;\n")
            for wn, _ in win_names[f]:
                o.append(f"EnergyManagementSystem:Actuator,A_{wn},{wn},Surface,Construction State;\n")
        for f in facades:
            for i in range(len(wst)):
                kw = "IF" if i == 0 else "ELSEIF"
                prog_lines.append(f"{kw} S_{f} == {i}")
                for wn, _ in win_names[f]:
                    prog_lines.append(f"SET A_{wn} = CI{i}")
            prog_lines.append("ENDIF")
        o.append("EnergyManagementSystem:Program,WINSTATE,\n  " + ",\n  ".join(prog_lines) + ";\n")
        o.append("EnergyManagementSystem:ProgramCallingManager,WINMGR,BeginTimestepBeforePredictor,WINSTATE;\n")
    # outputs
    o.append("Output:SQLite,SimpleAndTabular;\n")
    o.append("Output:Variable,*,Zone Ideal Loads Supply Air Total Heating Energy,Hourly;\n")
    o.append("Output:Variable,*,Zone Ideal Loads Supply Air Total Cooling Energy,Hourly;\n")
    o.append("Output:Variable,*,Zone Ideal Loads Zone Sensible Heating Energy,Hourly;\n")
    o.append("Output:Variable,*,Zone Ideal Loads Zone Sensible Cooling Energy,Hourly;\n")
    if extra_outputs:
        o.append("Output:Variable,*,Zone Mean Air Temperature,Hourly;\n")
        o.append("Output:Variable,*,Surface Outside Face Incident Solar Radiation Rate per Area,Hourly;\n")
    o.append("Output:Meter,InteriorLights:Electricity,Hourly;\nOutput:Meter,InteriorEquipment:Electricity,Hourly;\n")
    path = os.path.join(outdir, "in.idf")
    open(path, "w").write("".join(o))
    return path, win_names

def ground_temps(epw):
    for line in open(epw, encoding="latin1"):
        if line.startswith("GROUND TEMPERATURES"):
            p = line.strip().split(",")
            n = int(p[1]); i = 2
            depths = []
            for _ in range(n):
                d = float(p[i]); temps = [float(t) for t in p[i+4:i+16]]; depths.append((d, temps)); i += 16
            # surface ground temperature under a heated slab (A): mean of deepest series and 18 C
            deep = depths[-1][1]
            return [0.5 * t + 0.5 * 18.0 for t in deep]
    return [15.0] * 12

def _xyz(pts):
    return ",".join(f"{a:.4f},{b_:.4f},{c:.4f}" for a, b_, c in pts)

def _wall(name, cons, zone, obc, obj, p1, p2, z0, z1, sun):
    v = [(p1[0], p1[1], z1), (p1[0], p1[1], z0), (p2[0], p2[1], z0), (p2[0], p2[1], z1)]
    se = "SunExposed,WindExposed" if sun else "NoSun,NoWind"
    return f"BuildingSurface:Detailed,{name},Wall,{cons},{zone},,{obc},{obj},{se},AutoCalculate,4,{_xyz(v)};\n"

def _horiz(name, typ, cons, zone, obc, obj, poly, z):
    se = "SunExposed,WindExposed" if obc == "Outdoors" else "NoSun,NoWind"
    v = [(px, py, z) for px, py in poly]
    return f"BuildingSurface:Detailed,{name},{typ},{cons},{zone},,{obc},{obj},{se},AutoCalculate,{len(v)},{_xyz(v)};\n"

def _window(name, cons, base, p1, p2, za, zb, inset):
    L = math.dist(p1, p2); ux, uy = (p2[0]-p1[0])/L, (p2[1]-p1[1])/L
    a = (p1[0]+ux*inset, p1[1]+uy*inset); c = (p2[0]-ux*inset, p2[1]-uy*inset)
    v = [(a[0], a[1], zb), (a[0], a[1], za), (c[0], c[1], za), (c[0], c[1], zb)]
    return f"FenestrationSurface:Detailed,{name},Window,{cons},{base},,AutoCalculate,,1,4,{_xyz(v)};\n"

def _overhang(name, p1, p2, z, inset, depth):
    L = math.dist(p1, p2); ux, uy = (p2[0]-p1[0])/L, (p2[1]-p1[1])/L
    nx, ny = uy, -ux
    a = (p1[0]+ux*inset, p1[1]+uy*inset); c = (p2[0]-ux*inset, p2[1]-uy*inset)
    v = [(a[0]+nx*depth, a[1]+ny*depth, z), (a[0], a[1], z), (c[0], c[1], z), (c[0]+nx*depth, c[1]+ny*depth, z)]
    return f"Shading:Building:Detailed,{name},,4,{_xyz(v)};\n"

def epw_start_day(epw):
    for line in open(epw, encoding="latin1"):
        if line.startswith("DATA PERIODS"):
            return line.split(",")[4].strip()
    return "Sunday"
