"""Semantic building model B(x) for the multi-zone cases.

Every number carries an evidence class:
  P = published input (source paper / data record), C = calculated from published data,
  A = assumed engineering input (with range), R = reconstructed geometry (conceptual).
"""
import copy, math, numpy as np

def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]  # CCW from above

def core_perimeter(L, W, d):
    """ASHRAE-style core + 4 perimeter zones (trapezoids), plan L (x) by W (y)."""
    return {
        "S": [(0, 0), (L, 0), (L - d, d), (d, d)],
        "E": [(L, 0), (L, W), (L - d, W - d), (L - d, d)],
        "N": [(L, W), (0, W), (d, W - d), (L - d, W - d)],
        "W": [(0, W), (0, 0), (d, d), (d, W - d)],
        "C": [(d, d), (L - d, d), (L - d, W - d), (d, W - d)],
    }

def regensburg():
    L, W, H, d = 27.0, 14.7, 3.25, 4.5
    b = dict(
        case="Regensburg", name="Tausendpfund office building", country="Germany",
        lat=49.0425, lon=12.1019, tz=1.0, elev=365.4,
        north_axis=20.0,   # P (one-zone model 'Orientation 20', 10.17632/5kskbt6w2s.1); applied to core-perimeter model (A)
        floors=3, storey_h=H, plan=core_perimeter(L, W, d), L=L, W=W,
        use="office", gfa_published=1200.0,
        wwr={"S": 0.33, "E": 0.33, "N": 0.33, "W": 0.33},  # P
        U={"wall": 0.18, "roof": 0.15, "ground": 0.19, "window": 0.87},  # P
        g_window=0.35, vt_window=0.55,  # g P; VT A (0.45-0.65)
        mass="heavy",  # A: concrete structure assumed (no structural drawings)
        infiltration_ach=0.30,  # P
        internal_mass_m2_per_zone=30.0,  # P value '30'; interpreted as m2 of internal mass surface per zone (A)
        people_m2_per_person=24.0, lights_w_m2=6.0, equip_w_m2=12.5,  # P
        heat_sp=20.0, cool_sp=25.0, heat_setback=16.0, cool_setup=30.0,  # sp P; setback/setup A
        occ_start=8, occ_hours=11,  # P
        heating_system="heat pump", boiler_eff=0.95, heat_cop=2.8, cool_cop=3.6,  # COPs P; heat pump inferred from calibration (H2)
        heat_season=None, cool_season=None,
        roof_usable=0.70,  # A
        retrofit_vars=False,
    )
    return b

def xian():
    L, W, H = 24.0, 11.75, 3.0
    zones = {"Z1": _rect(0, 0, 12, 5.875), "Z2": _rect(0, 5.875, 12, 11.75),
             "Z3": _rect(12, 0, 24, 5.875), "Z4": _rect(12, 5.875, 24, 11.75)}
    # Weekday/weekend hourly fractions from workbook sheet 'Hourly Schedules' are loaded at run time
    b = dict(
        case="Xian", name="Six-storey brick-concrete residential building", country="China",
        lat=34.30, lon=108.93, tz=8.0, elev=397.5,
        north_axis=0.0,  # A (long side east-west)
        floors=6, storey_h=H, plan=zones, L=L, W=W, use="residential", gfa_published=1692.0,
        wwr={"S": 0.25, "E": 0.25, "N": 0.25, "W": 0.25},  # A uniform
        U={"wall": 1.95, "roof": 3.38, "ground": 0.60, "window": 5.70},  # wall/roof/window P, ground A
        g_window=0.65, vt_window=0.75,  # A
        mass="heavy",
        infiltration_ach=0.50,  # P (calibrated input of source paper)
        internal_mass_m2_per_zone=0.0,
        people_m2=0.035, people_sensible_w=75.0, lights_w_m2=6.0, equip_w_m2=5.0,  # A
        heat_sp=20.0, cool_sp=26.0,  # P
        heat_season=((11, 15), (3, 15)), cool_season=((6, 15), (9, 15)),  # P
        heating_system="split AC", heat_cop=3.0, cool_cop=3.0,  # A (range 2-4)
        roof_usable=0.70,
        retrofit_vars=True,
    )
    return b

def harare():
    """Single-storey three-bedroom dwelling, Harare (original case). Published: location, floor area 72.54 m2,
    figured plan 12.600 x 8.300 m (bounding), ceiling 2.600 m, 230 mm brick walls, drawn WWR north 20.3 %, east 8.5 %.
    The drawn seven-block plan is not available in this revision: the plan is reconstructed (R) as a 12.6 m long
    rectangle of the published floor area, split into a north (living) and a south (bedroom) zone."""
    L = 12.6; W = 72.54 / L; H = 2.6
    zones = {"N": _rect(0, W / 2, L, W), "S": _rect(0, 0, L, W / 2)}
    b = dict(
        case="Harare", name="Single-storey three-bedroom dwelling", country="Zimbabwe",
        lat=-17.83, lon=31.05, tz=2.0, elev=1490.0, equator="N",
        north_axis=0.0,  # A (long side east-west; drawn orientation not available)
        floors=1, storey_h=H, plan=zones, L=L, W=W, use="residential", gfa_published=72.54,
        wwr={"N": 0.203, "E": 0.085, "S": 0.10, "W": 0.05},  # N, E P (drawing); S, W A
        U={"wall": 2.10, "roof": 2.60, "ground": 0.60, "window": 5.80},  # A (230 mm brick; uninsulated tiled roof with ceiling; single glazing)
        g_window=0.75, vt_window=0.85,  # A (clear single glazing)
        mass="heavy", infiltration_ach=0.80,  # A
        internal_mass_m2_per_zone=0.0,
        people_m2=4.0 / 72.54, people_sensible_w=75.0, lights_w_m2=5.0, equip_w_m2=4.0,  # A (four occupants)
        heat_sp=18.0, cool_sp=26.0, heat_season=None, cool_season=None,  # A (year-round split AC)
        heating_system="split AC", heat_cop=3.0, cool_cop=3.0,  # A
        roof_usable=0.60,  # A (pitched roof, equator-facing slopes)
        retrofit_vars=False, wwr_vars=True,
    )
    return b

def wwr_of(b, x, lab):
    k = "wwr_" + lab.lower()
    return float(x[k]) if (x is not None and k in x) else b["wwr"][lab]

# ---------------- design vector ----------------
# name, lower, upper, type (r real, b binary), applies-to
VARS = [
    ("wwr_n", 0.05, 0.30, "r", "wwr"), ("wwr_e", 0.0, 0.15, "r", "wwr"),
    ("ec", 0, 1, "b", "all"), ("g1", 50, 300, "r", "all"), ("g2", 300, 800, "r", "all"),
    ("louvre", 0, 1, "b", "all"), ("hood", 0.0, 1.2, "r", "all"),
    ("roof_pv", 0.0, 1.0, "r", "all"), ("bipv", 0.0, 0.5, "r", "all"),
    ("wall_ins", 0.0, 0.15, "r", "retrofit"), ("roof_ins", 0.0, 0.15, "r", "retrofit"),
    ("new_window", 0, 1, "b", "retrofit"),
    ("m_al", 0, 1, "b", "all"), ("m_pv", 0, 1, "b", "all"), ("m_ins", 0, 1, "b", "retrofit"),
]

def var_spec(b):
    return [v for v in VARS if v[4] == "all" or (v[4] == "retrofit" and b["retrofit_vars"]) or (v[4] == "wwr" and b.get("wwr_vars"))]

def as_drawn(b):
    x = dict(ec=0, g1=150.0, g2=500.0, louvre=0, hood=0.0, roof_pv=0.0, bipv=0.0, m_al=0, m_pv=0)
    if b["retrofit_vars"]:
        x.update(wall_ins=0.0, roof_ins=0.0, new_window=0, m_ins=0)
    if b.get("wwr_vars"):
        x.update(wwr_n=b["wwr"]["N"], wwr_e=b["wwr"]["E"])
    return x

def vec_to_x(b, v):
    spec = var_spec(b); x = {}
    for (n, lo, hi, t, _), val in zip(spec, v):
        x[n] = int(round(float(np.clip(val, lo, hi)))) if t == "b" else float(np.clip(val, lo, hi))
    if x["g2"] < x["g1"] + 50:
        x["g2"] = x["g1"] + 50
    return x

def x_to_vec(b, x):
    return np.array([x[n] for n, *_ in var_spec(b)], float)

def bounds(b):
    s = var_spec(b)
    return np.array([v[1] for v in s], float), np.array([v[2] for v in s], float)

# ---------------- derived geometry ----------------
def poly_area(p):
    a = 0.0
    for i in range(len(p)):
        x1, y1 = p[i]; x2, y2 = p[(i + 1) % len(p)]
        a += x1 * y2 - x2 * y1
    return a / 2.0

def edge_key(p1, p2):
    return (round(p1[0], 4), round(p1[1], 4), round(p2[0], 4), round(p2[1], 4))

def facade_of_edge(p1, p2, north_axis):
    """Orientation label (S/E/N/W) and true azimuth (deg from north, clockwise) of the outward normal."""
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    nx, ny = dy, -dx  # right-hand normal = outward for CCW polygon
    az_rel = math.degrees(math.atan2(nx, ny)) % 360  # building coords: +y = building north
    az = (az_rel + north_axis) % 360
    lab = ["N", "E", "S", "W"][int(((az_rel + 45) % 360) // 90)]
    return lab, az

def zones(b):
    """List of zone dicts with exterior wall edges, interzone edges."""
    owner = {}
    for zn, p in b["plan"].items():
        for i in range(len(p)):
            owner[edge_key(p[i], p[(i + 1) % len(p)])] = zn
    out = []
    for f in range(b["floors"]):
        for zn, p in b["plan"].items():
            ext, inter = [], []
            for i in range(len(p)):
                p1, p2 = p[i], p[(i + 1) % len(p)]
                rev = edge_key(p2, p1)
                if rev in owner:
                    inter.append((p1, p2, owner[rev]))
                else:
                    lab, az = facade_of_edge(p1, p2, b["north_axis"])
                    ext.append((p1, p2, lab, az))
            A = poly_area(p)
            out.append(dict(name=f"F{f+1}_{zn}", floor=f, key=zn, poly=p, area=A,
                            z0=f * b["storey_h"], z1=(f + 1) * b["storey_h"], ext=ext, inter=inter))
    return out

def summary(b):
    zs = zones(b)
    H = b["storey_h"]
    A_floor = sum(z["area"] for z in zs)
    walls = {}; wins = {}
    for z in zs:
        for p1, p2, lab, az in z["ext"]:
            l = math.dist(p1, p2)
            walls[lab] = walls.get(lab, 0) + l * H
            wins[lab] = wins.get(lab, 0) + l * H * b["wwr"][lab]
    roof = sum(z["area"] for z in zs if z["floor"] == b["floors"] - 1)
    return dict(n_zones=len(zs), floor_area=A_floor, gross_wall=walls, window=wins, roof=roof,
                volume=A_floor * H)

# ---------------- schedules ----------------
def xian_schedules(start_day="Sunday", n=8760):
    """Hourly occupancy/lighting/equipment fractions from workbook sheet 'Hourly Schedules' (A: assumed
    profile based on published narrative, not observations)."""
    import openpyxl, os
    from . import DATA
    wb = openpyxl.load_workbook(os.path.join(DATA, "raw", "inputs", "685dbba8-Xian_Building_Complete_Model_Inputs.xlsx"), read_only=True, data_only=True)
    prof = {"Weekday": np.zeros((24, 3)), "Weekend": np.zeros((24, 3))}
    for r in wb["Hourly Schedules"].iter_rows(min_row=4, values_only=True):
        if r and r[1] in prof and isinstance(r[2], (int, float)):
            prof[r[1]][int(r[2])] = [r[3], r[4], r[5]]
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    d0 = days.index(start_day)
    dow = (d0 + np.arange(n) // 24) % 7
    hr = np.arange(n) % 24
    arr = np.where((dow >= 5)[:, None], prof["Weekend"][hr], prof["Weekday"][hr])
    return dict(occ=arr[:, 0], lights=arr[:, 1], equip=arr[:, 2], profiles=prof)

def office_schedules(b, start_day="Sunday", n=8760):
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    d0 = days.index(start_day); dow = (d0 + np.arange(n) // 24) % 7; hr = np.arange(n) % 24
    on = (dow < 5) & (hr >= b["occ_start"]) & (hr < b["occ_start"] + b["occ_hours"])
    return dict(occ=on.astype(float), lights=np.where(on, 1.0, 0.05), equip=np.where(on, 1.0, 0.10))
