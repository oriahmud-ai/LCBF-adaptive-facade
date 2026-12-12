"""IFC4 writer/reader of the semantic model with the six LCBF property sets, and the round-trip error of Eq. (1)."""
import math, json, numpy as np, ifcopenshell, ifcopenshell.api, ifcopenshell.util.element as UE
from . import model as M
from .idf import window_states, layers_for, u_value, EC

def _pset(f, el, name, props):
    ps = ifcopenshell.api.run("pset.add_pset", f, product=el, name=name)
    ifcopenshell.api.run("pset.edit_pset", f, pset=ps, properties=props)

def write(b, x, results, path, frames=None):
    f = ifcopenshell.api.run("project.create_file", version="IFC4")
    proj = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcProject", name=f"LCBF {b['case']}")
    ifcopenshell.api.run("unit.assign_unit", f)
    ctx = ifcopenshell.api.run("context.add_context", f, context_type="Model")
    body = ifcopenshell.api.run("context.add_context", f, context_type="Model", context_identifier="Body", target_view="MODEL_VIEW", parent=ctx)
    site = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcSite", name=b["name"])
    bld = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcBuilding", name=b["name"])
    ifcopenshell.api.run("aggregate.assign_object", f, products=[site], relating_object=proj)
    ifcopenshell.api.run("aggregate.assign_object", f, products=[bld], relating_object=site)
    zs = M.zones(b); H = b["storey_h"]
    storeys = []
    for k in range(b["floors"]):
        s = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcBuildingStorey", name=f"Level {k+1}")
        s.Elevation = k * H
        ifcopenshell.api.run("aggregate.assign_object", f, products=[s], relating_object=bld); storeys.append(s)
    st = window_states(b, x)
    n_win = 0; n_wall = 0
    for z in zs:
        sp = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcSpace", name=z["name"])
        ifcopenshell.api.run("aggregate.assign_object", f, products=[sp], relating_object=storeys[z["floor"]])
        _pset(f, sp, "Pset_SpaceCommon", {"Reference": z["name"], "IsExternal": False})
        for i, (p1, p2, lab, az) in enumerate(z["ext"]):
            L = math.dist(p1, p2)
            w = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcWall", name=f"{z['name']}_W{i}")
            m = np.eye(4); ang = math.atan2(p2[1] - p1[1], p2[0] - p1[0])
            m[0, 0], m[0, 1], m[1, 0], m[1, 1] = math.cos(ang), -math.sin(ang), math.sin(ang), math.cos(ang)
            m[:3, 3] = [p1[0], p1[1], z["z0"]]
            ifcopenshell.api.run("geometry.edit_object_placement", f, product=w, matrix=m)
            rep = ifcopenshell.api.run("geometry.add_wall_representation", f, context=body, length=L, height=H, thickness=0.3)
            ifcopenshell.api.run("geometry.assign_representation", f, product=w, representation=rep)
            ifcopenshell.api.run("spatial.assign_container", f, products=[w], relating_structure=storeys[z["floor"]])
            _pset(f, w, "LCBF_LowCarbonMaterial", {"MaterialId": "|".join(m_ for m_, t in layers_for(b, "wall", x)),
                  "UValue": round(u_value(layers_for(b, "wall", x), "wall"), 6), "InsulationOption": "EPS" if x.get("m_ins") else "XPS"})
            n_wall += 1
            if M.wwr_of(b, x, lab) > 0:
                win = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcWindow", name=f"{z['name']}_W{i}_WIN")
                ifcopenshell.api.run("spatial.assign_container", f, products=[win], relating_structure=storeys[z["floor"]])
                props = {"StateCount": 3 if x.get("ec") else 1, "Orientation": lab, "Azimuth": float(round(az, 6)),
                         "Tvis_clear": float(st[0][1]), "Tvis_mid": float(st[1][1]), "Tvis_dark": float(st[2][1]),
                         "SHGC_clear": float(st[0][0]), "SHGC_mid": float(st[1][0]), "SHGC_dark": float(st[2][0]),
                         "UValue": float(st[0][2]), "ControlVariable": "IncidentIrradiance",
                         "Threshold_low": float(x["g1"]), "Threshold_high": float(x["g2"]), "GlareOverrideDGP": 0.40,
                         "ServiceLife_Glazing": 30, "ServiceLife_Controller": 15}
                _pset(f, win, "LCBF_AdaptiveFacade", props); n_win += 1
                if x.get("louvre") or x.get("hood", 0) > 0:
                    sd = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcShadingDevice", name=f"{z['name']}_W{i}_SHD")
                    ifcopenshell.api.run("spatial.assign_container", f, products=[sd], relating_structure=storeys[z["floor"]])
                    _pset(f, sd, "LCBF_AdaptiveShading", {"Louvre": bool(x.get("louvre")), "Actuation": "Automated" if x.get("louvre") else "Fixed",
                          "DeploymentThreshold": float(x["g2"]), "ShadingFactor": 0.20, "HoodDepth": float(x.get("hood", 0.0)),
                          "Material": "Al recycled" if x.get("m_al") else "Al primary"})
    if results.get("kwp_roof", 0) > 0 or results.get("kwp_bipv", 0) > 0:
        pv = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcSolarDevice", name="PV array")
        ifcopenshell.api.run("spatial.assign_container", f, products=[pv], relating_structure=storeys[-1])
        _pset(f, pv, "LCBF_PV", {"PeakPowerRoof_kWp": float(results["kwp_roof"]), "PeakPowerBIPV_kWp": float(results["kwp_bipv"]),
              "Tilt": 17.0 if b["case"] == "Xian" else 20.0, "Azimuth": 180.0, "LowCarbonModule": bool(x.get("m_pv"))})
    if frames and results.get("frame_kg", 0) > 0:
        mem = ifcopenshell.api.run("root.create_entity", f, ifc_class="IfcMember", name="Facade support post")
        ifcopenshell.api.run("spatial.assign_container", f, products=[mem], relating_structure=storeys[0])
        d = frames["louvre"] if x.get("louvre") else frames["bipv"]
        _pset(f, mem, "LCBF_StructuralDesign", {"Section": d["section"]["name"], "Span": float(H), "UtilisationULS": float(round(d["checks"]["util_uls"], 9)),
              "UtilisationSLS": float(round(d["checks"]["util_sls"], 9)), "ReliabilityIndex": float(round(d["form"]["beta"], 9)),
              "AnalysisModel": "OpenSeesPy 3.8 elasticBeamColumn 3D", "FrameMass_kg": float(results["frame_kg"])})
    vec = M.x_to_vec(b, x)
    rec = {"DesignVector": json.dumps([float(v) for v in vec]), "VariableNames": "|".join(n for n, *_ in M.var_spec(b))}
    for k in ("WLC", "LCC", "upfront", "B6", "UDI", "overheat_h", "fglare", "L1", "L2", "pv_kwh_m2", "heat_kwh_m2", "cool_kwh_m2", "eui_kwh_m2"):
        if k in results: rec[k] = float(results[k])
    _pset(f, bld, "LCBF_DesignOptimisation", rec)
    f.write(path)
    return dict(entities=len(list(f)), windows=n_win, walls=n_wall)

def read(path):
    f = ifcopenshell.open(path)
    out = {}
    for el in f.by_type("IfcProduct"):
        for pn, props in UE.get_psets(el).items():
            if pn.startswith("LCBF_"):
                for k, v in props.items():
                    if k != "id":
                        out[(el.Name, pn, k)] = v
    return out, len(list(f))

def roundtrip(b, x, results, path, frames=None):
    """Eq. (1): number of exchanged fields that do not survive write+parse (tau = 0 for design, 1e-12|v| for results)."""
    import time
    t0 = time.perf_counter(); info = write(b, x, results, path, frames); tw = time.perf_counter() - t0
    t0 = time.perf_counter(); fields, n = read(path); tr = time.perf_counter() - t0
    bld = [v for k, v in fields.items() if k[1] == "LCBF_DesignOptimisation"]
    rec = {k[2]: v for k, v in fields.items() if k[1] == "LCBF_DesignOptimisation"}
    vec_back = np.array(json.loads(rec["DesignVector"])); vec = M.x_to_vec(b, x)
    errs = int(np.sum(vec_back != vec))
    n_res = 0
    for k, v in results.items():
        if k in rec:
            n_res += 1
            if abs(rec[k] - float(v)) > 1e-12 * abs(float(v)): errs += 1
    x_back = M.vec_to_x(b, vec_back)
    out = {f"write_{k}": v for k, v in info.items()}
    out.update(entities=n, n_fields=len(fields), n_design=len(vec), n_results=n_res, roundtrip_errors=errs,
               t_write_s=tw, t_read_s=tr, x_recovered=x_back)
    return out
