"""Task 3: refined IFC4 models of the three buildings (as drawn and optimised designs), quantity take-off from the
IFC geometry itself, validation against the published quantities and the simulation model, and Radiance renderings
of the IFC geometry. Every element carries LCBF_Provenance (P published, C calculated, R reconstructed, A assumed).
Usage: python3 build_ifc_v2.py CASE [design ...]   (designs from outputs/<case>/optimisation_v3/designs.json; default D0)"""
import warnings; warnings.filterwarnings("ignore")
import sys, os, json, math, subprocess, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import ifcopenshell, ifcopenshell.api as api, ifcopenshell.geom, ifcopenshell.util.shape as ushape, ifcopenshell.util.element as UE
from lcbf_mc import model as M, fast, OUT, radiance as R
from lcbf_mc.idf import window_states, layers_for, u_value
from case_setup import setup

CASE = sys.argv[1]; DES = sys.argv[2:] or ["D0"]
OD = os.path.join(OUT, CASE.lower(), "bim_v3"); os.makedirs(OD, exist_ok=True)
run = api.run

PROV = {  # evidence class and source of each geometric/semantic group
    "Regensburg": dict(footprint=("R", "27.0 x 14.7 m core-perimeter plan reconstructed to the published 1200 m2 over 3 storeys (no drawings released)"),
                       storey=("A", "storey height 3.25 m assumed"), wwr=("P", "WWR 0.33 per facade, one-zone EnergyPlus model of the data record"),
                       envelope=("P", "U-values of the data record; layer build-up assumed to meet them"), orientation=("P*", "'Orientation 20' of the one-zone model applied to the plan")),
    "Xian": dict(footprint=("R", "24.0 x 11.75 m four-zone plan reconstructed to the published 1692 m2 over 6 storeys"),
                 storey=("A", "storey height 3.0 m assumed"), wwr=("A", "uniform WWR 0.25 assumed"),
                 envelope=("P", "wall/roof/window U-values of the source study; layers assumed"), orientation=("A", "long side east-west assumed")),
    "Harare": dict(footprint=("R", "12.6 m x 5.757 m rectangle of the published 72.54 m2 (drawn seven-block plan unavailable)"),
                   storey=("P", "ceiling height 2.600 m from the drawing"), wwr=("P/A", "north 20.3 % and east 8.5 % drawn; south and west assumed"),
                   envelope=("A", "230 mm brick, clay-tile roof with ceiling; U-values assumed"), orientation=("A", "long side east-west assumed")),
}


def mat_set(f, b, kind, x, cache):
    lay = layers_for(b, kind, x); key = (kind, tuple(lay))
    if key in cache: return cache[key], lay
    ms = run("material.add_material_set", f, name=f"{kind}:{'/'.join(m for m, _ in lay)}", set_type="IfcMaterialLayerSet")
    for m, t in lay:
        mat = cache.get(("mat", m)) or run("material.add_material", f, name=m); cache[("mat", m)] = mat
        layer = run("material.add_layer", f, layer_set=ms, material=mat); layer.LayerThickness = float(t)
    cache[key] = ms; return ms, lay


def place(f, el, origin, ang=0.0, tilt=0.0):
    m = np.eye(4); ca, sa = math.cos(ang), math.sin(ang); ct, st = math.cos(tilt), math.sin(tilt)
    Rz = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]]); Rx = np.array([[1, 0, 0], [0, ct, -st], [0, st, ct]])
    m[:3, :3] = Rz @ Rx; m[:3, 3] = origin; run("geometry.edit_object_placement", f, product=el, matrix=m)


def box(f, body, el, L, H, T):
    rep = run("geometry.add_wall_representation", f, context=body, length=float(L), height=float(H), thickness=float(T))
    run("geometry.assign_representation", f, product=el, representation=rep)


def pset(f, el, name, props):
    ps = run("pset.add_pset", f, product=el, name=name); run("pset.edit_pset", f, pset=ps, properties=props)


def qto(f, el, name, props):
    q = run("pset.add_qto", f, product=el, name=name); run("pset.edit_qto", f, qto=q, properties=props)


def prov(f, el, b, group):
    c, s = PROV[b["case"]][group]; pset(f, el, "LCBF_Provenance", {"EvidenceClass": c, "Source": s})


def write(b, x, path, results=None):
    f = run("project.create_file", version="IFC4")
    proj = run("root.create_entity", f, ifc_class="IfcProject", name=f"LCBF {b['case']}"); run("unit.assign_unit", f)
    ctx = run("context.add_context", f, context_type="Model")
    body = run("context.add_context", f, context_type="Model", context_identifier="Body", target_view="MODEL_VIEW", parent=ctx)
    site = run("root.create_entity", f, ifc_class="IfcSite", name=b["name"]); bld = run("root.create_entity", f, ifc_class="IfcBuilding", name=b["name"])

    run("aggregate.assign_object", f, products=[site], relating_object=proj); run("aggregate.assign_object", f, products=[bld], relating_object=site)
    pset(f, bld, "LCBF_Site", {"Latitude": float(b["lat"]), "Longitude": float(b["lon"]), "Elevation": float(b["elev"]), "TrueNorthRotation_deg": float(b["north_axis"]),
                               "GFA_published_m2": float(b["gfa_published"])})
    H = b["storey_h"]; zs = M.zones(b); st = window_states(b, x); cache = {}
    storeys = []
    for k in range(b["floors"] + 1):
        s = run("root.create_entity", f, ifc_class="IfcBuildingStorey", name=f"Level {k+1}" if k < b["floors"] else "Roof"); s.Elevation = k * H
        run("aggregate.assign_object", f, products=[s], relating_object=bld); storeys.append(s)
    wall_ms, wl = mat_set(f, b, "wall", x, cache); T = sum(t for _, t in wl)
    roof_ms, rl = mat_set(f, b, "roof", x, cache); Tr = sum(t for _, t in rl)
    gr_ms, gl = mat_set(f, b, "ground", x, cache); Tg = sum(t for _, t in gl)
    n = dict(wall=0, window=0, slab=0, shading=0, pv=0, space=0)
    # slabs: ground floor, intermediate floors and roof, one per zone polygon
    for z in zs:
        sp = run("root.create_entity", f, ifc_class="IfcSpace", name=z["name"]); run("aggregate.assign_object", f, products=[sp], relating_object=storeys[z["floor"]])
        rep = run("geometry.add_slab_representation", f, context=body, depth=float(H - 0.0), polyline=[tuple(map(float, p)) for p in z["poly"]])
        run("geometry.assign_representation", f, product=sp, representation=rep); place(f, sp, [0, 0, z["z0"]])
        qto(f, sp, "Qto_SpaceBaseQuantities", {"NetFloorArea": float(z["area"]), "Height": float(H)}); prov(f, sp, b, "footprint"); n["space"] += 1
        kinds = [("ground", gr_ms, Tg, z["z0"], "FLOOR")] if z["floor"] == 0 else [("floor", None, 0.20, z["z0"], "FLOOR")]
        if z["floor"] == b["floors"] - 1: kinds.append(("roof", roof_ms, Tr, z["z1"], "ROOF"))
        for kind, ms, t, z0, pt in kinds:
            sl = run("root.create_entity", f, ifc_class="IfcSlab", name=f"{z['name']}_{kind}", predefined_type=pt if pt != "FLOOR" else "FLOOR")
            rep = run("geometry.add_slab_representation", f, context=body, depth=float(t), polyline=[tuple(map(float, p)) for p in z["poly"]])
            run("geometry.assign_representation", f, product=sl, representation=rep); place(f, sl, [0, 0, z0 - (t if kind != "roof" else 0)])
            run("spatial.assign_container", f, products=[sl], relating_structure=storeys[min(z["floor"] + (kind == "roof"), b["floors"])])
            if ms is not None: run("material.assign_material", f, products=[sl], material=ms)
            qto(f, sl, "Qto_SlabBaseQuantities", {"GrossArea": float(z["area"]), "Width": float(t)}); prov(f, sl, b, "footprint"); n["slab"] += 1
        for i, (p1, p2, lab, az) in enumerate(z["ext"]):
            L = math.dist(p1, p2); ang = math.atan2(p2[1] - p1[1], p2[0] - p1[0]); ux, uy = math.cos(ang), math.sin(ang); nx, ny = uy, -ux
            w = run("root.create_entity", f, ifc_class="IfcWall", name=f"{z['name']}_W{i}", predefined_type="SOLIDWALL")
            # wall body lies outside the zone polygon (thickness towards the outward normal)
            place(f, w, [p1[0] + nx * T - ux * T, p1[1] + ny * T - uy * T, z["z0"]], ang); box(f, body, w, L + T, H, T)   # extended by T at the start: closes the corner
            run("spatial.assign_container", f, products=[w], relating_structure=storeys[z["floor"]]); run("material.assign_material", f, products=[w], material=wall_ms)
            wwr = M.wwr_of(b, x, lab); Aw = wwr * L * H
            ww = L - 0.4; wh = min(H - 0.3, Aw / ww) if Aw > 0 else 0; sill = min(0.9, H - 0.3 - wh); top = sill + wh
            pset(f, w, "Pset_WallCommon", {"IsExternal": True, "ThermalTransmittance": float(u_value(wl, "wall")), "LoadBearing": True})
            qto(f, w, "Qto_WallBaseQuantities", {"Length": float(L), "Height": float(H), "Width": float(T), "GrossSideArea": float((L + T) * H), "NetSideArea": float((L + T) * H - ww * wh if Aw > 0 else (L + T) * H)})
            prov(f, w, b, "envelope"); n["wall"] += 1
            if Aw <= 0: continue
            op = run("root.create_entity", f, ifc_class="IfcOpeningElement", name=f"{z['name']}_W{i}_OPN")
            place(f, op, [p1[0] + ux * 0.2 + nx * (T + 0.05), p1[1] + uy * 0.2 + ny * (T + 0.05), z["z0"] + sill], ang); box(f, body, op, ww, wh, T + 0.1)
            run("feature.add_feature", f, feature=op, element=w)
            win = run("root.create_entity", f, ifc_class="IfcWindow", name=f"{z['name']}_W{i}_WIN"); win.OverallWidth = float(ww); win.OverallHeight = float(wh)
            place(f, win, [p1[0] + ux * 0.2 + nx * (T * 0.5 + 0.03), p1[1] + uy * 0.2 + ny * (T * 0.5 + 0.03), z["z0"] + sill], ang); box(f, body, win, ww, wh, 0.06)
            run("feature.add_filling", f, opening=op, element=win); run("spatial.assign_container", f, products=[win], relating_structure=storeys[z["floor"]])
            qto(f, win, "Qto_WindowBaseQuantities", {"Width": float(ww), "Height": float(wh), "Area": float(ww * wh)})
            pset(f, win, "LCBF_AdaptiveFacade", {"Orientation": lab, "Azimuth": float(az), "StateCount": 3 if x.get("ec") else 1, "Tvis_clear": float(st[0][1]),
                 "Tvis_dark": float(st[2][1]), "SHGC_clear": float(st[0][0]), "SHGC_dark": float(st[2][0]), "UValue": float(st[0][2]),
                 "Threshold_low": float(x["g1"]), "Threshold_high": float(x["g2"]), "GlareRule_k": float(b.get("glare_k", 0.35))})
            prov(f, win, b, "wwr"); n["window"] += 1
            hd = x.get("hood", 0.0)
            if hd > 0.01:
                sd = run("root.create_entity", f, ifc_class="IfcShadingDevice", name=f"{z['name']}_W{i}_HOOD", predefined_type="SHUTTER")
                place(f, sd, [p1[0] + ux * 0.2 + nx * (T + hd), p1[1] + uy * 0.2 + ny * (T + hd), z["z0"] + top + 0.05], ang); box(f, body, sd, ww, 0.05, hd)
                run("spatial.assign_container", f, products=[sd], relating_structure=storeys[z["floor"]]); pset(f, sd, "LCBF_Provenance", {"EvidenceClass": "C", "Source": "design variable 'hood'"}); n["shading"] += 1
            if x.get("louvre"):
                for k_ in range(int(wh / 0.07)):
                    sl = run("root.create_entity", f, ifc_class="IfcShadingDevice", name=f"{z['name']}_W{i}_L{k_}", predefined_type="LOUVER")
                    place(f, sl, [p1[0] + ux * 0.2 + nx * (T + 0.18), p1[1] + uy * 0.2 + ny * (T + 0.18), z["z0"] + sill + 0.035 + k_ * 0.07], ang, tilt=math.radians(45))
                    box(f, body, sl, ww, 0.002, 0.08); run("spatial.assign_container", f, products=[sl], relating_structure=storeys[z["floor"]]); n["shading"] += 1
    # PV: rows of modules on the roof (tilted, equator-facing) sized from the design variable
    if x.get("roof_pv", 0) > 0.01:
        roof = sum(z["area"] for z in zs if z["floor"] == b["floors"] - 1); gcr = 0.8 if b["case"] == "Xian" else 0.7; tilt = 17.0 if b["case"] == "Xian" else 20.0
        Amod = x["roof_pv"] * roof * b["roof_usable"] * gcr
        # roof footprint from the top-floor zone polygons (not b["L"], b["W"], which may describe the whole site/plan envelope)
        P = np.array([p for z in zs if z["floor"] == b["floors"] - 1 for p in z["poly"]], float)
        X0, Y0, X1, Y1 = P[:, 0].min(), P[:, 1].min(), P[:, 0].max(), P[:, 1].max(); edge = 0.3
        rowlen = (X1 - X0) - 2 * edge; dep = 2.0; nrow = max(1, int(round(Amod / (rowlen * dep))))
        pitch = dep * math.cos(math.radians(tilt)) / gcr; eqN = b.get("equator", "S") == "N"; zr = b["floors"] * H + Tr + 0.05
        sg = ifcopenshell.geom.settings(); sg.set("use-world-coords", True)
        for r_ in range(nrow):
            pv = run("root.create_entity", f, ifc_class="IfcSolarDevice", name=f"PV row {r_+1}", predefined_type="SOLARPANEL")
            box(f, body, pv, rowlen, 0.04, dep); tl = math.radians(-tilt if not eqN else tilt)
            place(f, pv, [0.0, 0.0, 0.0], 0.0, tilt=tl)
            v = np.array(ifcopenshell.geom.create_shape(sg, pv).geometry.verts).reshape(-1, 3); lo, hi = v.min(0), v.max(0)
            # rows start at the pole-side edge so the equator-facing slope is unobstructed; each row is moved to lie inside the roof outline
            ytarget_lo = (Y1 - edge - r_ * pitch - (hi[1] - lo[1])) if eqN else (Y0 + edge + r_ * pitch)
            if ytarget_lo < Y0 + edge - 1e-6 or ytarget_lo + (hi[1] - lo[1]) > Y1 - edge + 1e-6: run("root.remove_product", f, product=pv); break
            place(f, pv, [X0 + edge - lo[0], ytarget_lo - lo[1], zr - lo[2]], 0.0, tilt=tl)
            run("spatial.assign_container", f, products=[pv], relating_structure=storeys[-1]); n["pv"] += 1
        pset(f, bld, "LCBF_PV", {"ModuleArea_m2": float(Amod), "Tilt": tilt, "Rows": n["pv"], "ModelledRowArea_m2": float(n["pv"] * rowlen * dep), "Note": "rows are an indicative layout; energy model uses ModuleArea_m2"})
    if results:
        pset(f, bld, "LCBF_DesignOptimisation", {k: float(v) for k, v in results.items() if isinstance(v, (int, float))} | {"DesignVector": json.dumps([float(v) for v in M.x_to_vec(b, x)])})
    f.write(path); return f, n


def takeoff(path, b, x):
    """Quantities computed from the IFC geometry (independent of the Qto property sets) and compared with the model."""
    f = ifcopenshell.open(path); s = ifcopenshell.geom.settings(); s.set("use-world-coords", True)
    q = dict(slab_floor_area=0.0, roof_area=0.0, window_area=0.0, wall_volume=0.0, wall_net_area_ext=0.0)
    for el in f.by_type("IfcSlab"):
        sh = ifcopenshell.geom.create_shape(s, el); a = ushape.get_footprint_area(sh.geometry)
        if el.PredefinedType == "ROOF": q["roof_area"] += a
        else: q["slab_floor_area"] += a
    for el in f.by_type("IfcWindow"):
        q["window_area"] += el.OverallWidth * el.OverallHeight
    for el in f.by_type("IfcWall"):
        sh = ifcopenshell.geom.create_shape(s, el); q["wall_volume"] += ushape.get_volume(sh.geometry)
    P = fast.build(b, x, fast.Climate(b, setup(b["case"])[1]), b["calib"]); summ = M.summary(b)
    model_win = sum(w[3] for w in P["win"]); gross_wall = sum(summ["gross_wall"].values()); T = sum(t for _, t in layers_for(b, "wall", x))
    nwall = sum(len(z["ext"]) for z in M.zones(b))
    q["wall_volume_expected_gross_minus_openings"] = (gross_wall + nwall * T * b["storey_h"] - q["window_area"]) * T
    cmp = dict(GFA_ifc=q["slab_floor_area"], GFA_published=b["gfa_published"], GFA_dev_pct=(q["slab_floor_area"] / b["gfa_published"] - 1) * 100,
               window_area_ifc=q["window_area"], window_area_model=model_win, window_dev_pct=(q["window_area"] / model_win - 1) * 100 if model_win else 0.0,
               roof_area_ifc=q["roof_area"], roof_area_model=summ["roof"], wall_volume_ifc=q["wall_volume"], wall_volume_expected=q["wall_volume_expected_gross_minus_openings"],
               wall_volume_dev_pct=(q["wall_volume"] / q["wall_volume_expected_gross_minus_openings"] - 1) * 100, entities=len(list(f)),
               counts={c: len(f.by_type(c)) for c in ("IfcWall", "IfcWindow", "IfcOpeningElement", "IfcSlab", "IfcSpace", "IfcShadingDevice", "IfcSolarDevice", "IfcMaterialLayerSet")})
    return cmp


# ------------------------------------------------------------------ Radiance rendering of the IFC geometry
MATS = {"IfcWall": "void plastic wall_m 0 0 5 .78 .76 .72 0 0", "IfcSlab": "void plastic slab_m 0 0 5 .55 .55 .55 0 0",
        "IfcSlabROOF": {"Harare": "void plastic roof_m 0 0 5 .55 .27 .18 0 .05", "Regensburg": "void plastic roof_m 0 0 5 .35 .35 .37 0 0", "Xian": "void plastic roof_m 0 0 5 .42 .42 .42 0 0"},
        "IfcShadingDevice": "void metal shade_m 0 0 5 .62 .64 .66 .6 .05", "IfcSolarDevice": "void plastic pv_m 0 0 5 .03 .05 .12 .04 .02",
        "IfcSpace": None, "IfcOpeningElement": None}


def render(path, png, b, x, view=None, size=1600):
    f = ifcopenshell.open(path); s = ifcopenshell.geom.settings(); s.set("use-world-coords", True)
    vt = window_states(b, x)[0][1]; tn = R.tn_from_T(vt)
    tint = (0.55, 0.62, 0.72) if x.get("ec") else (1, 1, 1)
    lines = [MATS["IfcWall"], MATS["IfcSlab"], MATS["IfcSlabROOF"][b["case"]], MATS["IfcShadingDevice"], MATS["IfcSolarDevice"],
             f"void glass glass_m 0 0 3 {tn*tint[0]:.3f} {tn*tint[1]:.3f} {tn*tint[2]:.3f}", "void plastic ground_m 0 0 5 .32 .36 .28 0 0"]
    mid = {"IfcWall": "wall_m", "IfcSlab": "slab_m", "IfcShadingDevice": "shade_m", "IfcSolarDevice": "pv_m", "IfcWindow": "glass_m"}
    k = 0; P_all = []
    it = ifcopenshell.geom.iterator(s, f, 1)
    if it.initialize():
        while True:
            sh = it.get(); el = f.by_id(sh.id); cls = el.is_a()
            m = "roof_m" if (cls == "IfcSlab" and el.PredefinedType == "ROOF") else mid.get(cls)
            if m:
                V = np.array(sh.geometry.verts).reshape(-1, 3); Fc = np.array(sh.geometry.faces).reshape(-1, 3); P_all.append(V)
                for tri in Fc:
                    p = V[tri]; lines.append(f"{m} polygon t{k}\n0\n0\n9 " + " ".join(f"{c:.4f}" for c in p.ravel())); k += 1
            if not it.next(): break
    A = np.vstack(P_all); lo, hi = A.min(0), A.max(0); c = (lo + hi) / 2; span = np.linalg.norm(hi - lo)
    g = 4 * span; lines.append(f"ground_m polygon grnd\n0\n0\n12 {c[0]-g} {c[1]-g} 0 {c[0]+g} {c[1]-g} 0 {c[0]+g} {c[1]+g} 0 {c[0]-g} {c[1]+g} 0")
    wd = f"/tmp/render_{b['case']}"; os.makedirs(wd, exist_ok=True); open(os.path.join(wd, "bld.rad"), "w").write("\n".join(lines) + "\n")
    lat = b["lat"]; mer = -15 * b["tz"]; lon = -b["lon"]
    day = "12 21" if lat < 0 else "6 21"
    sky = R.sh(f"gensky {day.split()[0]} {day.split()[1]} 10.5 +s -a {lat} -o {lon} -m {mer}", wd).decode()
    sky += "\nskyfunc glow sky_glow 0 0 4 .9 .95 1.1 0\nsky_glow source sky 0 0 4 0 0 1 180\nskyfunc glow grnd_glow 0 0 4 1 .9 .8 0\ngrnd_glow source ground 0 0 4 0 0 -1 180\n"
    open(os.path.join(wd, "sky.rad"), "w").write(sky)
    R.sh("oconv sky.rad bld.rad > s.oct", wd)
    # oblique view from the equator-facing / east corner
    eq = -1 if b.get("equator", "S") == "S" else 1
    d = 1.2 * span; vp = c + np.array([0.75 * d, eq * 1.05 * d, 0.55 * d + (hi[2] - lo[2]) * 0.3]); vd = c - vp + np.array([0, 0, -0.05 * (hi[2] - lo[2])])
    R.sh(f"rpict -vtv -vp {vp[0]:.2f} {vp[1]:.2f} {vp[2]:.2f} -vd {vd[0]:.3f} {vd[1]:.3f} {vd[2]:.3f} -vu 0 0 1 -vh 44 -vv 32 -x {size*2} -y {int(size*1.4)} "
         f"-ab 2 -ad 1024 -as 256 -aa 0.15 -ar 256 -ps 2 -pj 0.8 -dj 0.5 s.oct > raw.hdr", wd)
    R.sh("pfilt -x /2 -y /2 raw.hdr > f.hdr", wd); R.sh("pcond -h f.hdr img.hdr", wd); R.sh("ra_tiff img.hdr img.tif", wd)
    from PIL import Image
    Image.open(os.path.join(wd, "img.tif")).convert("RGB").save(png, dpi=(600, 600)); return png


if __name__ == "__main__":
    b, epw, cal = setup(CASE); res = {}
    for name in DES:
        if name == "D0": x = M.as_drawn(b); rr = None
        elif name == "D0_ECL": x = dict(M.as_drawn(b), ec=1, louvre=1); rr = None
        else:
            d = json.load(open(os.path.join(OUT, CASE.lower(), "optimisation_v3", "designs.json"))); x = M.vec_to_x(b, np.array(d[name]["v"])); rr = d[name].get("r")
        p = os.path.join(OD, f"{CASE}_{name}.ifc"); f, n = write(b, x, p, rr)
        tk = takeoff(p, b, x); png = render(p, os.path.join(OD, f"{CASE}_{name}_render.png"), b, x)
        res[name] = dict(ifc=os.path.relpath(p, OUT), counts=n, takeoff=tk, render=os.path.relpath(png, OUT), x=x, provenance=PROV[CASE])
        print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in tk.items()}))
    fn = os.path.join(OD, "bim_v3_results.json"); old = json.load(open(fn)) if os.path.exists(fn) else {}; old.update(res)
    json.dump(old, open(fn, "w"), indent=1, default=float)
