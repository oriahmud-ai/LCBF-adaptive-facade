"""Expanded EN 15978 material and services inventory with ÖKOBAUDAT (OBD_2024_III) GWP-total factors.

Two scopes are kept apart:
  whole building  = existing (or, for Harare, new-build) construction, finishes and building services
                    + design increments + operational energy of all end uses;
  retrofit/increment = design increments + operational energy (the objective of the two multi-storey cases).
Each line carries: component, dataset key, quantity, unit, service life (a), evidence class of the quantity.
Factors: A1-A3 and C3+C4 per declared unit from the dataset; module D is reported separately (not in totals).
A4 and A5 are not declared in most generic datasets: A4 = 5 % of A1-A3 and A5 waste = 5 % (assumed, as before).
"""
import json, math, os, numpy as np
from . import DATA
from .idf import layers_for

_OBD = None
def obd():
    global _OBD
    if _OBD is None:
        _OBD = json.load(open(os.path.join(DATA, "raw", "oekobaudat", "oekobaudat_selected.json")))
    return _OBD

def factor(key):
    """(A1-A3, C3+C4, D) per declared unit, declared unit."""
    d = obd()[key]; g = d["gwp_total"]; a = d["declared_amount"] or 1.0
    a13 = g.get("A1-A3", 0.0) / a
    c = (g.get("C3", 0.0) + g.get("C4", 0.0)) / a
    dd = sum(v for k, v in g.items() if k.startswith("D")) / a
    return a13, c, dd, d["declared_unit"]

def dens(key):
    mp = obd()[key]["material_properties"]
    v = mp.get("gross density") or mp.get("density")
    return float(v[0]) if v else None

# service lives (a) — assumed (A), BNB 'Nutzungsdauern von Bauteilen' order of magnitude
LIFE = dict(structure=60, brick=60, mortar=60, render=40, plaster=50, paint=10, screed=50, tile=30, insulation=40,
            bitumen=25, roof_tile=50, timber=60, window=30, igu=30, ec=30, controller=15, blind=25, hood=40,
            pv=30, cable=40, heat_pump=20, split=15, radiator=40, frame=60)


def _layer_t(b, kind, x, mat):
    return sum(t for m, t in layers_for(b, kind, x) if m == mat)


def baseline(b, P, x):
    """Inventory of the building itself (structure, envelope, finishes, services). Returns list of lines."""
    A = float(P["Af"].sum()); nfl = b["floors"]; H = b["storey_h"]
    foot = A / nfl
    per = 2 * (b["L"] + b["W"])
    Awin = sum(w[3] for w in P["win"]); Awall = sum(a for i, az, a, U in P["opq"] if az != "roof")
    Aroof = sum(a for i, az, a, U in P["opq"] if az == "roof")
    L = []
    def add(comp, key, q, life, ev, unit_q=None):
        L.append(dict(component=comp, key=key, qty=float(q), life=life, evidence=ev))
    if b["case"] == "Regensburg":
        tw = 0.20; mw = _layer_t(b, "wall", x, "mineral_wool"); mr = _layer_t(b, "roof", x, "mineral_wool"); mg = _layer_t(b, "ground", x, "mineral_wool")
        add("external wall concrete", "concrete_c2530", Awall * tw, LIFE["structure"], "A (U-value P; layer build-up assumed)")
        add("slabs (ground, floors, roof) concrete", "concrete_c2530", foot * (0.20 + 0.25 * (nfl - 1) + 0.25), LIFE["structure"], "A")
        add("columns/cores concrete (5 % of slabs)", "concrete_c2530", 0.05 * foot * (0.20 + 0.25 * nfl), LIFE["structure"], "A")
        add("foundations concrete", "concrete_c2025", 0.08 * foot, LIFE["structure"], "A")
        vc = Awall * tw + foot * (0.20 + 0.25 * nfl) * 1.05
        add("reinforcing steel (90 kg/m3)", "rebar", 90 * vc + 30 * 0.08 * foot, LIFE["structure"], "A")
        add("facade insulation (mineral wool)", "mw_facade", Awall * mw, LIFE["insulation"], "C (from published U)")
        add("roof insulation (mineral wool)", "mw_roof", Aroof * mr, LIFE["insulation"], "C (from published U)")
        add("ground insulation (XPS)", "xps", foot * mg, LIFE["insulation"], "C (from published U)")
        add("external render 20 mm", "render_ext", Awall * 0.02, LIFE["render"], "A")
        add("internal plaster 15 mm", "plaster_int", Awall * 0.015, LIFE["plaster"], "A")
        add("roof waterproofing (2 layers)", "bitumen", 2 * Aroof, LIFE["bitumen"], "A")
        add("screed 50 mm", "screed", A * 0.05 * dens("screed"), LIFE["screed"], "A")
        add("paint (interior walls and ceilings, 0.3 kg/m2)", "paint_int", 0.3 * (A + Awall), LIFE["paint"], "A")
        add("windows (aluminium, as built)", "window_al", Awin, LIFE["window"], "A (frame material not documented)")
        kw_h = 45.0 * A / 1000.0  # A: 45 W/m2 design heat load
        add("air-water heat pump (per 10 kW)", "heat_pump_aw10", kw_h / 10.0, LIFE["heat_pump"], "A (H2 inference)")
        add("radiators (0.6 kg/m2)", "radiator", 0.6 * A, LIFE["radiator"], "A")
        add("cooling DX units (per kW, 30 W/m2)", "split_ac_per_kw", 0.030 * A, LIFE["split"], "A")
        add("electrical cables (12 m/m2)", "cable3", 12 * A, LIFE["cable"], "A")
    elif b["case"] == "Xian":
        add("external brick walls 240 mm", "brick_solid", Awall * 0.24, LIFE["brick"], "P (brick-concrete) / A thickness")
        add("masonry mortar (0.23 m3 per m3 brickwork)", "mortar", Awall * 0.24 * 0.23 * dens("mortar"), LIFE["mortar"], "A")
        add("internal brick walls 120 mm (0.5 m/m2)", "brick_solid", 0.5 * A * H * 0.12, LIFE["brick"], "A")
        add("ring beams and constructional columns", "concrete_c2530", 0.03 * Awall + 0.01 * A, LIFE["structure"], "A")
        add("floor and roof slabs 120 mm", "concrete_c2530", 0.12 * foot * nfl, LIFE["structure"], "A")
        add("strip foundations", "concrete_c2025", 0.10 * foot, LIFE["structure"], "A")
        add("reinforcing steel", "rebar", 80 * (0.12 * foot * nfl + 0.03 * Awall + 0.01 * A) + 30 * 0.10 * foot, LIFE["structure"], "A")
        add("external render 20 mm", "render_ext", Awall * 0.02, LIFE["render"], "A")
        add("internal plaster 15 mm", "plaster_int", (Awall + 2 * 0.5 * A * H) * 0.015, LIFE["plaster"], "A")
        add("screed 30 mm", "screed", A * 0.03 * dens("screed"), LIFE["screed"], "A")
        add("ceramic floor tiles", "ceramic_tile", A, LIFE["tile"], "A")
        add("tile adhesive 4 kg/m2", "tile_adhesive", 4 * A, LIFE["tile"], "A")
        add("roof screed 40 mm", "screed", foot * 0.04 * dens("screed"), LIFE["screed"], "A")
        add("roof waterproofing (1 layer)", "bitumen", Aroof, LIFE["bitumen"], "A")
        add("paint (0.3 kg/m2)", "paint_int", 0.3 * (A + Awall), LIFE["paint"], "A")
        add("windows (aluminium, single glazing, as built)", "window_al", Awin, LIFE["window"], "A (proxy dataset)")
        add("split air conditioners (per kW, 60 W/m2)", "split_ac_per_kw", 0.060 * A, LIFE["split"], "A")
        add("electrical cables (10 m/m2)", "cable3", 10 * A, LIFE["cable"], "A")
    else:  # Harare: new-build dwelling, whole-building scope is the objective
        Lint = 2.0 * b["L"] + 2.0 * b["W"]  # A: internal wall length
        add("external brick walls 230 mm", "brick_solid", Awall * 0.23, LIFE["brick"], "P (230 mm brick) / R area")
        add("internal brick walls 115 mm", "brick_solid", Lint * H * 0.115, LIFE["brick"], "A")
        vb = Awall * 0.23 + Lint * H * 0.115
        add("masonry mortar (0.23 m3 per m3)", "mortar", vb * 0.23 * dens("mortar"), LIFE["mortar"], "A")
        add("strip footings 600 x 250 mm", "concrete_c2025", (per + Lint) * 0.6 * 0.25, LIFE["structure"], "A")
        add("floor slab 100 mm on grade", "concrete_c2025", A * 0.10, LIFE["structure"], "A")
        add("reinforcement (mesh 3 kg/m2 + footings 30 kg/m3)", "rebar", 3 * A + 30 * (per + Lint) * 0.15, LIFE["structure"], "A")
        add("screed 30 mm", "screed", A * 0.03 * dens("screed"), LIFE["screed"], "A")
        add("ceramic floor tiles", "ceramic_tile", A, LIFE["tile"], "A")
        add("tile adhesive 4 kg/m2", "tile_adhesive", 4 * A, LIFE["tile"], "A")
        add("internal plaster 15 mm (both faces of internal walls)", "plaster_int", (Awall + 2 * Lint * H) * 0.015, LIFE["plaster"], "A")
        add("external render 20 mm", "render_ext", Awall * 0.02, LIFE["render"], "A")
        add("roof timber (trusses, battens; 0.025 m3/m2)", "timber", 0.025 * Aroof * 1.15, LIFE["timber"], "A")
        add("clay roof tiles (pitch factor 1.15)", "roof_tile_clay", 1.15 * Aroof, LIFE["roof_tile"], "A")
        add("ceiling board (gypsum, 12.5 mm)", "plaster_int", 0.0125 * Aroof, LIFE["plaster"], "A (gypsum plaster dataset as proxy)")
        add("paint (0.3 kg/m2)", "paint_int", 0.3 * (A + Awall + 2 * Lint * H), LIFE["paint"], "A")
        add("windows (aluminium)", "window_al", Awin, LIFE["window"], "A (proxy dataset)")
        add("split air conditioners (per kW, 60 W/m2)", "split_ac_per_kw", 0.060 * A, LIFE["split"], "A")
        add("electrical cables (10 m/m2)", "cable3", 10 * A, LIFE["cable"], "A")
    return L


def totals(lines, T=60, a4=0.05, a5=0.05, skip=()):
    """Embodied totals of an inventory over T years: upfront A1-A5, B4 replacements, C3-C4, D (separate)."""
    up = b4 = c = d = a13 = 0.0; rows = []
    for l in lines:
        if l["key"] in skip or l["component"] in skip:
            continue
        f13, fc, fd, unit = factor(l["key"])
        e13 = f13 * l["qty"]; n = int(math.ceil(T / l["life"]))
        u = e13 * (1 + a4 + a5)
        rows.append(dict(l, unit=unit, A1_A3=e13, A1_A5=u, B4=u * (n - 1), C=fc * l["qty"] * n, D=fd * l["qty"] * n))
        a13 += e13; up += u; b4 += u * (n - 1); c += fc * l["qty"] * n; d += fd * l["qty"] * n
    return dict(A1_A3=a13, upfront=up, B4=b4, C=c, D=d, rows=rows)
