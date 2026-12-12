"""IFC interoperability test on independently authored IFC models (v3).

For each external model in data/raw/ifc_external:
  1. schema validation (ifcopenshell.validate: attribute types, inverse cardinalities) before any change;
  2. import: storeys, spaces, external walls, curtain walls, windows, true north -> per-orientation gross wall and
     glazing areas, storey height, floor area (all from tessellated geometry in metres);
  3. missing-property detection (thermal, solar-optical, structural, material, quantity and occupancy properties);
     every missing value is replaced by the host-case default and labelled A (assumed) in the report;
  4. mapping into an LCBF semantic model b(x) (rectangular two-zone abstraction; the information lost in this step
     is quantified against the IFC quantities);
  5. automated generation and execution of the analysis inputs: reduced-order model, EnergyPlus IDF + run,
     Radiance zone scene + one rtrace point-in-time check, OpenSeesPy facade frame, EN 15978 carbon;
  6. a short design optimisation (pymoo DE on the physics model, no surrogate) of the imported building;
  7. write-back of the result into IFC4 (LCBF property sets, IfcShadingDevice, IfcSolarDevice); IFC2X3 inputs are
     first migrated to IFC4 with ifcpatch 'Migrate' and the migration loss is reported separately;
  8. round-trip: GUID preservation, entity counts, property and quantity values, element geometry (volume, area),
     re-import of the written file through the same importer, and validation of the written file.
The host climate, grid and default (non-geometric) parameters are those of the Xi'an case (residential schedules);
this is a demonstration of the data path, not a calibrated model of the external buildings.
Run: python3 ifc_interop_v3.py   -> outputs/ifc_interop_v3/{report.json, missing_properties.csv, roundtrip.csv, *.ifc}
"""
import os, sys, json, time, math, hashlib, logging, collections, shutil, subprocess
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import ifcopenshell, ifcopenshell.geom, ifcopenshell.validate, ifcopenshell.api, ifcopenshell.guid
import ifcopenshell.util.element as UE, ifcopenshell.util.placement as UP, ifcopenshell.util.unit as UU
from lcbf_mc import model as M, evaluate as EV, fast, idf, eplus, radiance as RAD, structure as S, OUT, DATA
from case_setup import setup, xian_nonhvac

SRC = os.path.join(DATA, "raw/ifc_external")
OD = os.path.join(OUT, "ifc_interop_v3"); os.makedirs(OD, exist_ok=True)
MODELS = ["Ifc4_SampleHouse.ifc", "Ifc4_Revit_ARC.ifc", "Ifc2x3_Duplex_Architecture.ifc"]
GS = ifcopenshell.geom.settings(); GS.set("use-world-coords", True)

# ---------------------------------------------------------------- helpers
def validate(f):
    log = logging.getLogger("v" + str(id(f))); h = ifcopenshell.validate.json_logger(); t0 = time.perf_counter()
    ifcopenshell.validate.validate(f, h, express_rules=False)
    msgs = [m.get("message", str(m)) if isinstance(m, dict) else str(m) for m in h.statements]
    kinds = collections.Counter(m.split(":")[0][:60] for m in msgs)
    return dict(n_issues=len(msgs), kinds=dict(kinds.most_common(8)), t_s=round(time.perf_counter() - t0, 2))

def shape(el):
    try:
        s = ifcopenshell.geom.create_shape(GS, el)
    except Exception:
        return None
    v = np.array(s.geometry.verts).reshape(-1, 3); fc = np.array(s.geometry.faces).reshape(-1, 3)
    return v, fc

def mesh_props(v, fc):
    a, b_, c = v[fc[:, 0]], v[fc[:, 1]], v[fc[:, 2]]
    cr = np.cross(b_ - a, c - a); area = 0.5 * np.linalg.norm(cr, axis=1).sum()
    vol = abs(np.einsum("ij,ij->i", a, np.cross(b_, c)).sum() / 6.0)
    up = 0.5 * cr[:, 2].clip(0).sum()
    return area, vol, up

def true_north_deg(f):
    """Clockwise angle (deg) from project +y to true north, from IfcGeometricRepresentationContext.TrueNorth."""
    for c in f.by_type("IfcGeometricRepresentationContext"):
        if c.is_a() == "IfcGeometricRepresentationContext" and c.TrueNorth is not None:
            x, y = c.TrueNorth.DirectionRatios[:2]
            return float((math.degrees(math.atan2(x, y))) % 360), True
    return 0.0, False

def label(az):
    return ["N", "E", "S", "W"][int(((az + 45) % 360) // 90)]

def prop(el, pset, name):
    return UE.get_psets(el).get(pset, {}).get(name)

def min_area_rect(xy):
    from scipy.spatial import ConvexHull
    h = xy[ConvexHull(xy).vertices]; best = None
    for i in range(len(h)):
        e = h[(i + 1) % len(h)] - h[i]; th = math.atan2(e[1], e[0]); R = np.array([[math.cos(th), math.sin(th)], [-math.sin(th), math.cos(th)]])
        r = h @ R.T; d = r.max(0) - r.min(0); A = d[0] * d[1]
        if best is None or A < best[0]:
            best = (A, max(d), min(d), th if d[0] >= d[1] else th + math.pi / 2)   # r3: angle of the LONG edge
    return best

# ---------------------------------------------------------------- import
REQ = {  # LCBF-required properties, by element class; (pset, property, use)
    "IfcWall": [("Pset_WallCommon", "IsExternal", "envelope classification"), ("Pset_WallCommon", "ThermalTransmittance", "U-value"),
                ("Pset_WallCommon", "LoadBearing", "structural role"), ("Qto_WallBaseQuantities", "NetSideArea", "quantity take-off"),
                ("_material", "", "material / EPD mapping")],
    "IfcWindow": [("Pset_WindowCommon", "ThermalTransmittance", "U-value"), ("Pset_WindowCommon", "IsExternal", "envelope classification"),
                  ("Pset_DoorWindowGlazingType", "SolarHeatGainTransmittance", "g-value"), ("Pset_DoorWindowGlazingType", "VisibleLightTransmittance", "VT"),
                  ("_attr", "OverallWidth", "glazing area"), ("_attr", "OverallHeight", "glazing area"), ("_material", "", "material / EPD mapping")],
    "IfcSlab": [("Pset_SlabCommon", "ThermalTransmittance", "U-value"), ("Pset_SlabCommon", "IsExternal", "envelope classification"),
                ("Qto_SlabBaseQuantities", "NetArea", "quantity take-off"), ("_material", "", "material / EPD mapping")],
    "IfcRoof": [("Pset_RoofCommon", "ThermalTransmittance", "U-value"), ("_material", "", "material / EPD mapping")],
    "IfcSpace": [("Qto_SpaceBaseQuantities", "NetFloorArea", "floor area"), ("Pset_SpaceOccupancyRequirements", "OccupancyNumber", "internal gains"),
                 ("Pset_SpaceThermalRequirements", "SpaceTemperatureMin", "heating set-point")],
}

def has(el, pset, name):
    if pset == "_attr":
        return getattr(el, name, None) is not None
    if pset == "_material":
        return UE.get_material(el) is not None
    v = prop(el, pset, name)
    return v is not None and v != ""

def missing_report(f, tag):
    rows = []
    for cls, reqs in REQ.items():
        els = [e for e in f.by_type(cls)]
        for pset, name, use in reqs:
            n_ok = sum(has(e, pset, name) for e in els)
            rows.append(dict(model=tag, ifc_class=cls, pset=pset, property=name or "(association)", used_for=use,
                             n_elements=len(els), n_present=n_ok, n_missing=len(els) - n_ok))
    return rows

def host_wall(win):
    for r in getattr(win, "FillsVoids", []) or []:
        op = r.RelatingOpeningElement
        for v in getattr(op, "VoidsElements", []) or []:
            return v.RelatingBuildingElement
    return None

def shape_any(el):
    """Geometry of an element, or of its decomposition parts (curtain walls)."""
    s = shape(el)
    if s is not None and len(s[0]):
        return s, []
    parts = [p for p in UE.get_decomposition(el)]
    V, F, n0, plates = [], [], 0, []
    for p in parts:
        sp = shape(p)
        if sp is None or not len(sp[0]): continue
        V.append(sp[0]); F.append(sp[1] + n0); n0 += len(sp[0])
        if p.is_a("IfcPlate"): plates.append(sp)
    if not V: return None, []
    return (np.vstack(V), np.vstack(F)), plates

def habitable_storeys(f, scale):
    """Storeys that hold habitable spaces (height >= 2.1 m) or, without spaces, windows/doors; clustered within 1.5 m."""
    st = sorted(f.by_type("IfcBuildingStorey"), key=lambda s: s.Elevation or 0.0)
    elev = {s.id(): (s.Elevation or 0.0) * scale for s in st}
    spaces = [s for s in f.by_type("IfcSpace")]
    cnt = collections.Counter(); sp_ok = []
    for s in spaces:
        g = shape(s)
        if g is None: continue
        if g[0][:, 2].max() - g[0][:, 2].min() >= 2.1:
            c = UE.get_aggregate(s) or UE.get_container(s)
            if c is not None and c.is_a("IfcBuildingStorey"): cnt[c.id()] += 1; sp_ok.append((s, c.id()))
    if not cnt:
        for e in [*f.by_type("IfcWindow"), *f.by_type("IfcDoor")]:
            c = UE.get_container(e)
            if c is not None and c.is_a("IfcBuildingStorey") and elev[c.id()] > -1.0: cnt[c.id()] += 1
    # a storey is habitable if it holds >= 25 % of the largest per-storey count (drops roof volumes and skylight-only levels)
    hab = {i for i, n in cnt.items() if n >= 0.25 * max(cnt.values())}
    sp_ok = [s for s, i in sp_ok if i in hab]
    he = sorted(elev[i] for i in hab)
    clusters = []
    for e in he:
        if not clusters or e - clusters[-1][-1] > 1.5: clusters.append([e])
        else: clusters[-1].append(e)
    z_bot = clusters[0][0]
    above = sorted(v for v in elev.values() if v > clusters[-1][-1] + 1.5)
    z_top = above[0] if above else clusters[-1][-1] + 3.0
    return dict(n=len(clusters), z_bot=z_bot, z_top=z_top, elev=[c[0] for c in clusters], spaces=sp_ok,
                names=[s.Name for s in st if s.id() in hab])

def import_ifc(f, tag):
    t0 = time.perf_counter(); tn, tn_found = true_north_deg(f); scale = UU.calculate_unit_scale(f)
    hs = habitable_storeys(f, scale); zb, zt = hs["z_bot"], hs["z_top"]
    walls = [w for w in f.by_type("IfcWall")]          # includes IfcWallStandardCase
    geo = {}
    for w in walls + [*f.by_type("IfcWindow"), *f.by_type("IfcSlab")] + hs["spaces"]:
        s = shape(w)
        if s is not None and len(s[0]): geo[w.GlobalId] = s
    cw_geo = {}
    for cw in f.by_type("IfcCurtainWall"):
        s, plates = shape_any(cw)
        if s is not None: cw_geo[cw.GlobalId] = (s, plates)
    def clip_h(v):
        return max(0.0, min(v[:, 2].max(), zt) - max(v[:, 2].min(), zb))
    from scipy.spatial import ConvexHull
    cand = [w for w in walls if w.GlobalId in geo and clip_h(geo[w.GlobalId][0]) >= 0.5]
    xy_all = np.vstack([geo[w.GlobalId][0][:, :2] for w in cand])
    hull = xy_all[ConvexHull(xy_all).vertices]; cen = hull.mean(0)
    def dist_to_hull(p):
        d = []
        for i in range(len(hull)):
            a, b_ = hull[i], hull[(i + 1) % len(hull)]; t = np.clip(np.dot(p - a, b_ - a) / max(np.dot(b_ - a, b_ - a), 1e-12), 0, 1)
            d.append(np.linalg.norm(p - (a + t * (b_ - a))))
        return min(d)
    ext, method = [], collections.Counter()
    for w in cand:
        v = geo[w.GlobalId][0]; ie = prop(w, "Pset_WallCommon", "IsExternal")
        if ie is not None:
            isext = bool(ie); method["Pset_WallCommon.IsExternal"] += 1
        else:
            isext = dist_to_hull(v[:, :2].mean(0)) < 1.0; method["geometric (hull distance < 1 m)"] += 1
        if isext: ext.append(w)
    def axis_info(v):
        xy = v[:, :2] - v[:, :2].mean(0); u, s_, vt = np.linalg.svd(xy, full_matrices=False); d = vt[0]
        n = np.array([d[1], -d[0]])
        if np.dot(v[:, :2].mean(0) - cen, n) < 0: n = -n
        az_rel = math.degrees(math.atan2(n[0], n[1])) % 360; az = (az_rel + tn) % 360
        proj = xy @ d; L = proj.max() - proj.min()
        return L, clip_h(v), az, d
    wall_area = collections.defaultdict(float); win_area = collections.defaultdict(float); wall_rec = {}; heights = []
    for w in ext:
        L, H, az, d = axis_info(geo[w.GlobalId][0]); lab = label(az)
        wall_area[lab] += L * H; heights.append(H); wall_rec[w.GlobalId] = (lab, az, d)
    for g, (s, plates) in cw_geo.items():
        L, H, az, d = axis_info(s[0]); lab = label(az)
        if H <= 0: continue
        wall_area[lab] += L * H
        win_area[lab] += min(L * H, sum((lambda q: (q.max() - q.min()))(p[0][:, :2] @ d) * clip_h(p[0]) for p in plates)) if plates else L * H
    n_host = n_near = 0; win_list = []
    for wn in f.by_type("IfcWindow"):
        if wn.GlobalId not in geo: continue
        v = geo[wn.GlobalId][0]; hw = host_wall(wn)
        if hw is not None and hw.GlobalId in wall_rec:
            lab, az, d = wall_rec[hw.GlobalId]; n_host += 1
        else:
            c = v[:, :2].mean(0)
            k = min(wall_rec, key=lambda g: np.linalg.norm(geo[g][0][:, :2].mean(0) - c)) if wall_rec else None
            if k is None: continue
            lab, az, d = wall_rec[k]; n_near += 1
        xy = v[:, :2] @ d; A = (xy.max() - xy.min()) * (v[:, 2].max() - v[:, 2].min())
        A_attr = wn.OverallWidth * wn.OverallHeight * scale * scale if (getattr(wn, "OverallWidth", None) and getattr(wn, "OverallHeight", None)) else None
        win_area[lab] += A; win_list.append(dict(guid=wn.GlobalId, orient=lab, area_geom=A, area_attr=A_attr))
    xy_ext = np.vstack([geo[w.GlobalId][0][:, :2] for w in ext])
    Arect_min, _, _, th_min = min_area_rect(xy_ext)
    # r3: rectangle axes follow the length x height weighted dominant direction of the external walls (circular mean of
    # 4*angle), not the minimum-area rectangle, which can be skewed by wings and projections (Revit model: 5 deg vs 37 deg)
    _ang = []; _wt = []
    for w in ext:
        v = geo[w.GlobalId][0]; q = v[:, :2] - v[:, :2].mean(0); _, _, vt_ = np.linalg.svd(q, full_matrices=False); d_ = vt_[0]
        _ang.append(math.atan2(d_[1], d_[0])); _wt.append(np.ptp(q @ d_) * clip_h(v))
    _ang = np.array(_ang); _wt = np.array(_wt)
    dom = math.atan2((_wt * np.sin(4 * _ang)).sum(), (_wt * np.cos(4 * _ang)).sum()) / 4
    e1 = np.array([math.cos(dom), math.sin(dom)]); e2 = np.array([-math.sin(dom), math.cos(dom)])
    d1, d2 = np.ptp(xy_ext @ e1), np.ptp(xy_ext @ e2); Arect = d1 * d2
    Lr, Wr = max(d1, d2), min(d1, d2); th = dom if d1 >= d2 else dom + math.pi / 2
    hull_ext = xy_ext[ConvexHull(xy_ext).vertices]; A_hull = abs(M.poly_area([tuple(p) for p in hull_ext]))
    from matplotlib.path import Path as MPath
    hp = MPath(hull_ext)
    if hs["spaces"]:
        A_fl = sum(mesh_props(*geo[s.GlobalId])[2] for s in hs["spaces"]); fl_src = "IfcSpace geometry (habitable spaces)"
    else:
        A_fl = 0.0
        for s in f.by_type("IfcSlab"):
            if s.PredefinedType != "FLOOR" or s.GlobalId not in geo: continue
            v = geo[s.GlobalId][0]
            if not (zb - 1.0 <= v[:, 2].max() <= zt - 1.0) or not hp.contains_point(v[:, :2].mean(0)): continue
            A_fl += mesh_props(*geo[s.GlobalId])[2]
        A_fl = min(A_fl, hs["n"] * A_hull); fl_src = "IfcSlab FLOOR geometry inside the envelope hull (no IfcSpace)"
    res = dict(model=tag, schema=f.schema, unit_scale=scale, true_north_deg=tn, true_north_present=tn_found, habitable_storeys=hs["names"],
               z_bot=zb, z_top=zt, n_walls=len(walls), n_ext_walls=len(ext), ext_method=dict(method), n_curtain=len(f.by_type("IfcCurtainWall")),
               n_curtain_geom=len(cw_geo), n_windows=len(f.by_type("IfcWindow")), n_windows_geom=len(win_list), window_host_found=n_host,
               window_nearest_wall=n_near, n_spaces=len(f.by_type("IfcSpace")), n_habitable_spaces=len(hs["spaces"]),
               floor_area=float(A_fl), floor_area_source=fl_src, n_floors=hs["n"], envelope_height=zt - zb,
               storey_height=(zt - zb) / hs["n"], rect_L=Lr, rect_W=Wr, rect_area=Arect, hull_area=A_hull, rect_theta_deg=math.degrees(th), minrect_theta_deg=math.degrees(th_min), minrect_area=Arect_min,
               wall_area=dict(wall_area), win_area=dict(win_area), wins=win_list, t_import_s=time.perf_counter() - t0)
    res["wwr"] = {k: (win_area.get(k, 0) / wall_area[k] if wall_area.get(k) else 0.0) for k in "NESW"}
    return res

def U_from_ifc(f):
    """Area-unweighted mean of declared ThermalTransmittance (W/m2K) where present."""
    out = {}
    for cls, ps, key in (("IfcWall", "Pset_WallCommon", "wall"), ("IfcWindow", "Pset_WindowCommon", "window"),
                         ("IfcRoof", "Pset_RoofCommon", "roof"), ("IfcSlab", "Pset_SlabCommon", "ground")):
        vals = [prop(e, ps, "ThermalTransmittance") for e in f.by_type(cls)]
        vals = [float(v) for v in vals if isinstance(v, (int, float)) and v > 0]
        lo, hi = PLAUS[key]; ok = [v for v in vals if lo <= v <= hi]
        out[key] = dict(n_declared=len(vals), n_plausible=len(ok), median=float(np.median(ok)) if ok else None,
                        declared_range=[min(vals), max(vals)] if vals else None)
    return out

PLAUS = {"wall": (0.08, 3.5), "window": (0.5, 7.0), "roof": (0.08, 4.0), "ground": (0.08, 4.0)}  # W/m2K physical plausibility

def to_b(imp, Ufile):
    """Map the imported quantities into the LCBF semantic model (host: Xi'an defaults)."""
    b, epw, cal = setup("Xian")
    prov = {}
    n = imp["n_floors"]; H = imp["storey_height"]
    Af_floor = (imp["floor_area"] / n) if imp["floor_area"] > 0 else imp["hull_area"]
    L = imp["rect_L"]; W = Af_floor / L
    b.update(case="Xian", name=imp["model"], floors=n, storey_h=H, L=L, W=W, gfa_published=Af_floor * n,
             plan={"N": M._rect(0, W / 2, L, W), "S": M._rect(0, 0, L, W / 2)},
             # r3 fix: the model rectangle has its long side along +x; rotate it to the long-edge direction of the IFC
             # envelope (rect_theta_deg, CCW in plan) so that each facade keeps its true azimuth (before r3 the long side
             # was always placed east-west, which swapped the E/W and N/S facades of buildings whose long side runs N-S)
             north_axis=0.0)
    # r3 fix (orientation): rectangle axes follow the minimum-area rectangle of the IFC envelope (angle mod 90); which
    # pair of facades is long is chosen as the one that best matches the IFC wall area per true orientation.
    _a0 = imp["rect_theta_deg"] % 90.0; _best = None
    for _na in ((imp["true_north_deg"] - _a0) % 360, (imp["true_north_deg"] - _a0 - 90.0) % 360):
        _tl = {k: label(({"N": 0, "E": 90, "S": 180, "W": 270}[k] + _na) % 360) for k in "NESW"}
        _mw = {}
        for k in "NESW": _mw[_tl[k]] = _mw.get(_tl[k], 0.0) + (L if k in "NS" else W) * n * H
        _err = sum(abs(_mw.get(k, 0.0) - imp["wall_area"].get(k, 0.0)) for k in "NESW")
        if _best is None or _err < _best[0]: _best = (_err, _na)
    b["north_axis"] = _best[1]
    prov.update(north_axis_rule="C (IFC TrueNorth minus long-edge angle of the minimum-area rectangle)", floors="P (IFC habitable storeys)", storey_h="R (IFC storey elevations)", L="R (IFC min-area rectangle)",
                W="R (IFC floor area / L)", north_axis="P (IFC TrueNorth)" if imp["true_north_present"] else "A (IFC TrueNorth absent -> 0)")
    # window-area-preserving mapping: WWR of the rectangle facade chosen so that the glazed area per orientation equals
    # the IFC glazed area (the IFC WWR itself is kept in the report); opaque-area loss is reported separately
    # facade labels of the LCBF model are building-relative (model.facade_of_edge); solar calculations use the true
    # azimuth. Each relative facade is mapped to the true orientation it faces after rotation by north_axis.
    Lw = {"N": L * n, "S": L * n, "E": W * n, "W": W * n}
    true_of = {k: label(({"N": 0, "E": 90, "S": 180, "W": 270}[k] + b["north_axis"]) % 360) for k in "NESW"}
    b["facade_true_label"] = true_of
    w = {}
    for k in "NESW":
        w[k] = float(np.clip(imp["win_area"].get(true_of[k], 0.0) / (Lw[k] * H), 0.0, 0.9)); prov["wwr_" + k] = f"C (IFC glazed area facing {true_of[k]} / rectangle facade area)"
    b["wwr"] = w
    for k in ("wall", "roof", "ground", "window"):
        u = Ufile.get(k, {})
        if u.get("median") is not None:
            b["U"][k] = u["median"]; prov["U_" + k] = f"P (IFC ThermalTransmittance, median of {u['n_plausible']} plausible of {u['n_declared']} declared)"
        elif u.get("n_declared"):
            prov["U_" + k] = f"A (IFC values {u['declared_range']} outside plausible range -> host default {b['U'][k]})"
        else:
            prov["U_" + k] = f"A (missing in IFC -> host default {b['U'][k]})"
    for k in ("g_window", "vt_window", "infiltration_ach", "equip_w_m2", "lights_w_m2", "people_m2", "heat_cop", "cool_cop"):
        prov[k] = "A (missing in IFC -> host default)"
    if any(b["U"][k] < 1.0 for k in ("wall", "roof", "ground")):
        b["construction"] = "insulated"; prov["construction"] = "R (insulated concrete layer set; tuning layer matched to the declared U)"
    th = b.get("calib_theta")
    if th: b["nonhvac_kwh_h"] = xian_nonhvac(b, epw, th["base_w_m2"], th["dhw_l_per_m2_day"])
    return b, epw, cal, prov

# ---------------------------------------------------------------- analysis inputs
def analyse(b, epw, cal, tag, wd):
    tm = {}; t0 = time.perf_counter(); ctx = EV.Context(b, epw, cal); tm["context_s"] = time.perf_counter() - t0
    x0 = M.as_drawn(b)
    t0 = time.perf_counter(); r0, sim0 = EV.evaluate(ctx, x0, use_gp=False, return_sim=True); tm["fast_eval_s"] = time.perf_counter() - t0
    A = sim0["P"]["Af"].sum()
    # EnergyPlus
    d = os.path.join(wd, "eplus_D0"); shutil.rmtree(d, ignore_errors=True)
    t0 = time.perf_counter()
    p, _ = idf.write_idf(b, x0, epw, d, states=sim0["st"], sched=ctx.sched, calib=cal, extra_outputs=False); tm["idf_write_s"] = time.perf_counter() - t0
    t0 = time.perf_counter(); ts = 4
    try:
        err = eplus.run(p, epw, d)
    except RuntimeError as e:   # surface heat-balance instability of small, heavily glazed zones at 4 steps/h: retry at 20 steps/h
        first_error = str(e)[:300]; ts = 20
        txt = open(p).read().replace("Timestep,4;", "Timestep,20;"); open(p, "w").write(txt); err = eplus.run(p, epw, d)
    tm["eplus_run_s"] = time.perf_counter() - t0
    h = eplus.hourly(d, "Zone Ideal Loads Supply Air Total Heating Energy").sum(axis=1).values / 3.6e6
    c = eplus.hourly(d, "Zone Ideal Loads Supply Air Total Cooling Energy").sum(axis=1).values / 3.6e6
    ep = dict(heat_kwh_m2=h.sum() / A, cool_kwh_m2=c.sum() / A, rc_heat_kwh_m2=sim0["Qh"].sum() / 1000 / A,
              rc_cool_kwh_m2=sim0["Qc"].sum() / 1000 / A, warnings=eplus.warnings(err), n_surfaces=open(p).read().count("BuildingSurface:Detailed,"),
              n_windows=open(p).read().count("FenestrationSurface:Detailed,"), timestep_per_h=ts,
              first_attempt_error=first_error if ts == 20 else None)
    # Radiance: zone scene of the first zone + one rtrace grid at 21 March 12:00 (CIE clear sky with sun)
    t0 = time.perf_counter(); z = M.zones(b)[0]; rd = os.path.join(wd, "radiance"); os.makedirs(rd, exist_ok=True)
    sc = RAD.zone_scene(b, x0, z, sim0["P"], louvre=False, vt=b["vt_window"])
    scene = sc[0] if isinstance(sc, tuple) else sc
    open(os.path.join(rd, "zone.rad"), "w").write(scene if isinstance(scene, str) else "".join(scene))
    sky = subprocess.run(["gensky", "3", "21", "12", "+s", "-a", str(b["lat"]), "-o", str(-b["lon"]), "-m", str(-15 * b["tz"])], capture_output=True, text=True).stdout
    sky += "\nskyfunc glow sky_glow 0 0 4 .9 .9 1.15 0\nsky_glow source sky 0 0 4 0 0 1 180\nskyfunc glow grnd_glow 0 0 4 1.4 .9 .6 0\ngrnd_glow source ground 0 0 4 0 0 -1 180\n"
    open(os.path.join(rd, "sky.rad"), "w").write(sky)
    oc = subprocess.run(f"oconv sky.rad zone.rad > scene.oct", shell=True, cwd=rd, capture_output=True, text=True)
    poly = z["poly"]; xs = np.linspace(min(p[0] for p in poly) + 0.5, max(p[0] for p in poly) - 0.5, 6)
    ys = np.linspace(min(p[1] for p in poly) + 0.5, max(p[1] for p in poly) - 0.5, 3)
    pts = "\n".join(f"{x_} {y_} 0.8 0 0 1" for x_ in xs for y_ in ys)
    rt = subprocess.run("rtrace -I -h -ab 2 -ad 1024 -aa 0.2 -ar 64 scene.oct | rcalc -e '$1=179*(.265*$1+.670*$2+.065*$3)'", shell=True, cwd=rd,
                        input=pts, capture_output=True, text=True)
    lux = np.array([float(v) for v in rt.stdout.split()]) if rt.returncode == 0 and rt.stdout.strip() else np.array([])
    rad = dict(oconv_ok=oc.returncode == 0, n_points=int(lux.size), lux_median=float(np.median(lux)) if lux.size else None,
               lux_min=float(lux.min()) if lux.size else None, lux_max=float(lux.max()) if lux.size else None,
               scene_bytes=os.path.getsize(os.path.join(rd, "zone.rad")))
    tm["radiance_s"] = time.perf_counter() - t0
    # OpenSeesPy facade frame (Xi'an wind) for the imported storey height / storey count
    t0 = time.perf_counter(); fr = S.design("Xian", b["storey_h"], b["floors"], "louvre")
    st = dict(section=fr["section"]["name"], util_uls=fr["checks"]["util_uls"], util_sls=fr["checks"]["util_sls"], beta=fr["form"]["beta"])
    tm["structure_s"] = time.perf_counter() - t0
    return ctx, x0, r0, ep, rad, st, tm

def optimise(ctx, r0, seed=1, pop=30, gens=40):
    from pymoo.algorithms.soo.nonconvex.de import DE
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.optimize import minimize
    b = ctx.b; lo, hi = M.bounds(b); lim = dict(fglare=max(0.05, r0["fglare"]), overheat_h=r0["overheat_h"], LCC=1.3 * r0["LCC"])
    class P(ElementwiseProblem):
        def __init__(s): super().__init__(n_var=len(lo), n_obj=1, n_ieq_constr=3, xl=lo, xu=hi)
        def _evaluate(s, v, out, *a, **k):
            r = EV.evaluate(ctx, M.vec_to_x(b, v), use_gp=False)
            out["F"] = [r["WLC"]]; out["G"] = [r["fglare"] - lim["fglare"], r["overheat_h"] - lim["overheat_h"], r["LCC"] - lim["LCC"]]
    from scipy.stats import qmc
    X0 = lo + qmc.LatinHypercube(d=len(lo), seed=seed).random(pop) * (hi - lo); X0[0] = M.x_to_vec(b, M.as_drawn(b))   # as-built design seeds the population (feasible by construction)
    t0 = time.perf_counter(); res = minimize(P(), DE(pop_size=pop, sampling=X0), ("n_gen", gens), seed=seed, verbose=False)
    t = time.perf_counter() - t0
    if res.X is None:
        return None, None, t, pop * gens
    x = M.vec_to_x(b, res.X); r = EV.evaluate(ctx, x, use_gp=False)
    return x, r, t, pop * gens

# ---------------------------------------------------------------- write-back + round-trip
def pset_dump(f):
    out = {}
    for el in f.by_type("IfcObjectDefinition"):
        for pn, props in UE.get_psets(el).items():
            for k, v in props.items():
                if k != "id": out[(el.GlobalId, pn, k)] = v
    return out

def writeback(f, b, x, r, imp):
    """Add LCBF information to the (IFC4) model in place; returns list of new GUIDs."""
    new = []
    def ps(el, name, props):
        p = ifcopenshell.api.run("pset.add_pset", f, product=el, name=name); ifcopenshell.api.run("pset.edit_pset", f, pset=p, properties=props)
    bld = f.by_type("IfcBuilding")[0]
    rec = {"DesignVector": json.dumps([float(v) for v in M.x_to_vec(b, x)]), "VariableNames": "|".join(n for n, *_ in M.var_spec(b)),
           "HostClimate": "Xian CSWD", "Scope": "incremental retrofit"}
    for k in ("WLC", "LCC", "upfront", "B6", "UDI", "overheat_h", "fglare", "L1", "L2"):
        rec[k] = float(r[k])
    ps(bld, "LCBF_DesignOptimisation", rec)
    st = idf.window_states(b, x); orient = {w["guid"]: w["orient"] for w in imp["wins"]}
    stor = f.by_type("IfcBuildingStorey")
    # r3: body geometry for the written-back shading devices (before r3 they were semantic only). A horizontal fin of
    # depth max(hood, 0.3 m if louvres) and 0.05 m thickness at the window head, projecting outward; world coordinates,
    # converted to project length units. Outward = away from the centroid of the wall geometry.
    import ifcopenshell.util.representation as UR, ifcopenshell.util.unit as UU2
    scale = UU2.calculate_unit_scale(f)
    body = UR.get_context(f, "Model", "Body", "MODEL_VIEW") or UR.get_context(f, "Model", "Body")
    if body is None:
        mdl = UR.get_context(f, "Model") or ifcopenshell.api.run("context.add_context", f, context_type="Model")
        body = ifcopenshell.api.run("context.add_context", f, context_type="Model", context_identifier="Body", target_view="MODEL_VIEW", parent=mdl)
    _wv = [shape(w) for w in f.by_type("IfcWall")]; _wv = np.vstack([s_[0] for s_ in _wv if s_ is not None and len(s_[0])])
    cen_xy = (_wv[:, :2].min(0) + _wv[:, :2].max(0)) / 2
    def fin_mesh(wn, depth):
        if depth <= 0: return None
        s_ = shape(wn)
        if s_ is None or not len(s_[0]): return None
        v = s_[0]; c = v[:, :2].mean(0); q = v[:, :2] - c; _, _, vt = np.linalg.svd(q, full_matrices=False); d = vt[0]; n = np.array([d[1], -d[0]])
        if np.dot(c - cen_xy, n) < 0: n = -n
        t = q @ d; a0, a1 = c + d * t.min(), c + d * t.max(); face = np.dot(v[:, :2] - c, n).max(); z = v[:, 2].max()
        p0, p1 = a0 + n * face, a1 + n * face; p2, p3 = p1 + n * depth, p0 + n * depth
        base = [(*p0, z), (*p1, z), (*p2, z), (*p3, z)]; top = [(px, py, pz + 0.05) for px, py, pz in base]
        V = [tuple(float(u) for u in pnt) for pnt in base + top]   # metres; add_mesh_representation converts SI to project units
        F = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        return V, F
    for wn in f.by_type("IfcWindow"):
        if wn.GlobalId not in orient: continue
        ps(wn, "LCBF_AdaptiveFacade", {"StateCount": 3 if x.get("ec") else 1, "Orientation": orient[wn.GlobalId],
           "Tvis_clear": float(st[0][1]), "Tvis_dark": float(st[2][1]), "SHGC_clear": float(st[0][0]), "SHGC_dark": float(st[2][0]),
           "Threshold_low": float(x["g1"]), "Threshold_high": float(x["g2"])})
        if x.get("louvre") or x.get("hood", 0) > 0:
            cont = UE.get_container(wn) or stor[0]
            sd = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcShadingDevice", name=f"LCBF shading {wn.Name or wn.GlobalId}")
            ifcopenshell.api.run("spatial.assign_container", f, products=[sd], relating_structure=cont)
            ps(sd, "LCBF_AdaptiveShading", {"Louvre": bool(x.get("louvre")), "HoodDepth": float(x.get("hood", 0.0)), "HostWindow": wn.GlobalId})
            mf = fin_mesh(wn, max(float(x.get("hood", 0.0)), 0.3 if x.get("louvre") else 0.0))
            if mf is not None:
                rep = ifcopenshell.api.run("geometry.add_mesh_representation", f, context=body, vertices=[mf[0]], faces=[mf[1]])
                ifcopenshell.api.run("geometry.assign_representation", f, product=sd, representation=rep)
                ifcopenshell.api.run("geometry.edit_object_placement", f, product=sd, matrix=np.eye(4), is_si=False)
            new.append(sd.GlobalId)
    if r.get("kwp_roof", 0) > 0 or r.get("kwp_bipv", 0) > 0:
        pv = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcSolarDevice", name="LCBF PV array")
        ifcopenshell.api.run("spatial.assign_container", f, products=[pv], relating_structure=stor[-1])
        ps(pv, "LCBF_PV", {"PeakPowerRoof_kWp": float(r["kwp_roof"]), "PeakPowerBIPV_kWp": float(r["kwp_bipv"])})
        new.append(pv.GlobalId)
    return new

def geom_table(f, classes=("IfcWall", "IfcWindow", "IfcSlab", "IfcCurtainWall", "IfcDoor", "IfcRoof")):
    out = {}
    for c in classes:
        for e in f.by_type(c):
            s = shape(e)
            if s is not None and len(s[0]):
                a, v, _ = mesh_props(*s); out[e.GlobalId] = (a, v)
    return out

def roundtrip(orig_path, out_path, b, x, r, imp, Uf, tag):
    f0 = ifcopenshell.open(orig_path); f1 = ifcopenshell.open(out_path)
    g0 = {e.GlobalId for e in f0.by_type("IfcRoot")}; g1 = {e.GlobalId for e in f1.by_type("IfcRoot")}
    c0 = collections.Counter(e.is_a() for e in f0.by_type("IfcRoot")); c1 = collections.Counter(e.is_a() for e in f1.by_type("IfcRoot"))
    p0 = pset_dump(f0); p1 = pset_dump(f1)
    changed = [k for k, v in p0.items() if p1.get(k, "__missing__") != v and not (isinstance(v, float) and isinstance(p1.get(k), float) and abs(v - p1[k]) <= 1e-9 * max(1, abs(v)))]
    G0 = geom_table(f0); G1 = geom_table(f1)
    common = [g for g in G0 if g in G1]
    da = [abs(G1[g][0] - G0[g][0]) / max(G0[g][0], 1e-9) for g in common]; dv = [abs(G1[g][1] - G0[g][1]) / max(G0[g][1], 1e-9) for g in common]
    # LCBF values read back
    bld = f1.by_type("IfcBuilding")[0]; rec = UE.get_psets(bld)["LCBF_DesignOptimisation"]
    vec_err = int(np.sum(np.array(json.loads(rec["DesignVector"])) != M.x_to_vec(b, x)))
    res_err = max(abs(rec[k] - float(r[k])) / max(abs(float(r[k])), 1e-12) for k in ("WLC", "LCC", "upfront", "B6", "UDI", "overheat_h", "fglare", "L1", "L2"))
    # re-import through the same importer
    imp2 = import_ifc(f1, tag + "_reimport"); Uf2 = U_from_ifc(f1)
    keys = ["rect_L", "rect_W", "floor_area", "envelope_height", "n_floors"]
    reimp = {k: abs(imp2[k] - imp[k]) for k in keys}
    reimp.update({f"wwr_{k}": abs(imp2["wwr"][k] - imp["wwr"][k]) for k in "NESW"})
    return dict(guids_orig=len(g0), guids_preserved=len(g0 & g1), guids_lost=len(g0 - g1), guids_added=len(g1 - g0),
                classes_changed={k: (c0[k], c1.get(k, 0)) for k in c0 if c1.get(k, 0) != c0[k]},
                props_orig=len(p0), props_changed_or_lost=len(changed), props_changed_examples=[list(map(str, k)) for k in changed[:5]],
                geom_elements=len(G0), geom_common=len(common), geom_max_rel_area=float(max(da)) if da else None,
                geom_max_rel_vol=float(max(dv)) if dv else None, lcbf_vector_errors=vec_err, lcbf_result_max_rel_err=float(res_err),
                reimport_abs_diff={k: float(v) for k, v in reimp.items()}, U_reimport_equal=(Uf == Uf2))

# ---------------------------------------------------------------- main
def main():
    report = []; miss = []; rt_rows = []
    for fn in MODELS:
        tag = fn.replace(".ifc", ""); src = os.path.join(SRC, fn); wd = os.path.join(OD, tag); os.makedirs(wd, exist_ok=True)
        rec = dict(model=tag, sha256=hashlib.sha256(open(src, "rb").read()).hexdigest(), bytes=os.path.getsize(src)); tm = {}
        t0 = time.perf_counter(); f = ifcopenshell.open(src); tm["parse_s"] = time.perf_counter() - t0
        hdr = f.header.file_name; rec["authoring_tool"] = f"{hdr.originating_system} | {hdr.preprocessor_version}"
        rec["schema"] = f.schema; rec["entities"] = len(list(f))
        rec["validation_input"] = validate(f)
        mr = missing_report(f, tag); miss += mr
        imp = import_ifc(f, tag); tm["import_s"] = imp["t_import_s"]; Uf = U_from_ifc(f)
        b, epw, cal, prov = to_b(imp, Uf)
        # information loss of the rectangular abstraction (IFC quantities vs LCBF model quantities)
        sm = M.summary(b); _tl = b.get("facade_true_label", {k: k for k in "NESW"})
        sm["gross_wall"] = {_tl[k]: v for k, v in sm["gross_wall"].items()}; sm["window"] = {_tl[k]: v for k, v in sm["window"].items()}
        loss = dict(floor_area_rel=abs(sm["floor_area"] - imp["floor_area"]) / max(imp["floor_area"], 1e-9) if imp["floor_area"] else None,
                    wall_area_rel={k: (sm["gross_wall"].get(k, 0) - imp["wall_area"].get(k, 0)) / imp["wall_area"][k] for k in imp["wall_area"]},
                    window_area_rel={k: (sm["window"].get(k, 0) - imp["win_area"].get(k, 0)) / imp["win_area"][k] for k in imp["win_area"] if imp["win_area"][k] > 0},
                    total_wall_rel=(sum(sm["gross_wall"].values()) - sum(imp["wall_area"].values())) / sum(imp["wall_area"].values()),
                    total_window_rel=(sum(sm["window"].values()) - sum(imp["win_area"].values())) / max(sum(imp["win_area"].values()), 1e-9),
                    rect_vs_hull_area=imp["rect_area"] / imp["hull_area"])
        ctx, x0, r0, ep, rad, st, tma = analyse(b, epw, cal, tag, wd); tm.update(tma)
        xo, ro, t_opt, nev = optimise(ctx, r0); tm["optimise_s"] = t_opt
        # IFC4 write-back (IFC2X3 -> migrate first)
        mig = None
        if f.schema != "IFC4":
            import ifcpatch
            t0 = time.perf_counter()
            f4 = ifcpatch.execute({"input": src, "file": f, "recipe": "Migrate", "arguments": ["IFC4"]})
            mp = os.path.join(wd, tag + "_migrated_IFC4.ifc"); f4.write(mp); tm["migrate_s"] = time.perf_counter() - t0
            mig = roundtrip_light(src, mp); base_path = mp
        else:
            base_path = src
        fw = ifcopenshell.open(base_path)
        xw, rw = (xo, ro) if xo is not None else (x0, r0)
        t0 = time.perf_counter(); new = writeback(fw, b, xw, rw, imp_on(fw, imp)); outp = os.path.join(wd, tag + "_LCBF_IFC4.ifc"); fw.write(outp); tm["writeback_s"] = time.perf_counter() - t0
        t0 = time.perf_counter(); rtd = roundtrip(base_path, outp, b, xw, rw, imp, Uf, tag); tm["roundtrip_s"] = time.perf_counter() - t0
        rec["validation_output"] = validate(ifcopenshell.open(outp))
        rec.update(import_summary={k: v for k, v in imp.items() if k != "wins"}, U_declared=Uf, provenance=prov, abstraction_loss=loss,
                   b_dict=dict(L=b["L"], W=b["W"], floors=b["floors"], storey_h=b["storey_h"], wwr=b["wwr"], north_axis=b["north_axis"], gfa=b["gfa_published"]),
                   D0={k: float(r0[k]) for k in ("WLC", "LCC", "upfront", "B6", "UDI", "overheat_h", "fglare")}, eplus_D0=ep, radiance_D0=rad, structure=st,
                   optimum=None if xo is None else dict(x=xo, r={k: float(ro[k]) for k in ("WLC", "LCC", "upfront", "B6", "UDI", "overheat_h", "fglare", "L1")}),
                   optimiser=dict(algorithm="DE (pymoo)", evaluations=nev, seed=1, surrogate=False),
                   migration=mig, n_new_elements=len(new), roundtrip=rtd, timing_s={k: round(v, 3) for k, v in tm.items()})
        report.append(rec)
        rt_rows.append(dict(model=tag, schema_in=f.schema, **{k: v for k, v in rtd.items() if not isinstance(v, (dict, list))}))
        print(tag, json.dumps({k: rec[k] for k in ("validation_input", "validation_output", "timing_s")}, default=str)[:900], flush=True)
        json.dump(report, open(os.path.join(OD, "report.json"), "w"), indent=1, default=str)
    pd.DataFrame(miss).to_csv(os.path.join(OD, "missing_properties.csv"), index=False)
    pd.DataFrame(rt_rows).to_csv(os.path.join(OD, "roundtrip.csv"), index=False)

def imp_on(fw, imp):
    """Windows are matched by GUID; returns the import record (GUIDs are preserved by the migration)."""
    return imp

def roundtrip_light(src, mp):
    f0 = ifcopenshell.open(src); f1 = ifcopenshell.open(mp)
    g0 = {e.GlobalId for e in f0.by_type("IfcRoot")}; g1 = {e.GlobalId for e in f1.by_type("IfcRoot")}
    p0 = pset_dump(f0); p1 = pset_dump(f1)
    lost = [k for k in p0 if k not in p1]; changed = [k for k in p0 if k in p1 and p1[k] != p0[k]]
    G0 = geom_table(f0); G1 = geom_table(f1); common = [g for g in G0 if g in G1]
    dv = [abs(G1[g][1] - G0[g][1]) / max(G0[g][1], 1e-9) for g in common]
    c0 = collections.Counter(e.is_a() for e in f0.by_type("IfcRoot")); c1 = collections.Counter(e.is_a() for e in f1.by_type("IfcRoot"))
    return dict(guids_orig=len(g0), guids_preserved=len(g0 & g1), props_orig=len(p0), props_lost=len(lost), props_changed=len(changed),
                props_lost_examples=[list(map(str, k)) for k in lost[:5]], geom_elements=len(G0), geom_common=len(common),
                geom_max_rel_vol=float(max(dv)) if dv else None, class_renames={k: (c0[k], c1.get(k, 0)) for k in c0 if c1.get(k, 0) != c0[k]})

if __name__ == "__main__":
    main()
