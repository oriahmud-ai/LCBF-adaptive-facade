import os as _os; LCBF_ROOT = _os.environ.get("LCBF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
"""Anchorage check of the facade support posts (EN 1992-4:2018 design method; a design CALCULATION, not a test).

Demands: maximum ULS anchor reactions from the OpenSeesPy frames (outputs/structure_v3/struct_results.json).
Anchor assumed (no product chosen in the study, stated in the manuscript): one torque-controlled expansion anchor
M10, steel 8.8, effective embedment h_ef = 60 mm, in the slab edge of cracked concrete C20/25, edge distance
c = 100 mm (mid-depth of a 200 mm slab), shear acting towards the edge. Pull-out and splitting resistances are
product-specific (ETA) and are reported as 'not checked'.
Regensburg (concrete structure assumed) and Xi'an (ring beams of the brick-concrete building) use EN 1992-4.
Harare (230 mm solid brick, no concrete edge beam documented): EN 1992-4 does not apply; the required characteristic
resistance from job-site tests (EOTA TR 053) is reported instead, with gamma_M = 2.5 for anchors in masonry.
"""
import json, os, math
OUT = LCBF_ROOT + "/outputs"; OD = os.path.join(OUT, "structure_v3")
S = json.load(open(os.path.join(OD, "struct_results.json")))
c, fck = 100.0, 20.0; fuk, fyk = 800.0, 640.0
gMs_N = max(1.4, 1.2 * fuk / fyk); gMs_V = 1.25; gMc = 1.5
AS = {8: 36.6, 10: 58.0, 12: 84.3, 16: 157.0}


def resist(d, hef, n, s):
    """Design resistances of a group of n (1 or 2) anchors in a row parallel to the edge, spacing s (EN 1992-4)."""
    As = AS[d]; ccr = 1.5 * hef; scr = 2 * ccr; s = min(s, scr) if n == 2 else 0.0
    NRk_s = n * As * fuk / 1e3
    N0 = 7.7 * math.sqrt(fck) * hef ** 1.5 / 1e3; A0 = scr ** 2; Ac = (min(c, ccr) + ccr) * (scr + s)
    psi_s = min(1.0, 0.7 + 0.3 * c / ccr); NRk_c = N0 * Ac / A0 * psi_s
    VRk_s = n * 0.5 * As * fuk / 1e3; VRk_cp = (1.0 if hef < 60 else 2.0) * NRk_c
    lf = min(hef, 12 * d); a = 0.1 * (lf / c) ** 0.5; b = 0.1 * (d / c) ** 0.2
    V0 = 1.7 * d ** a * lf ** b * math.sqrt(fck) * c ** 1.5 / 1e3; AcV = (3 * c + min(s, 3 * c)) * 1.5 * c; A0V = 4.5 * c ** 2
    VRk_c = V0 * AcV / A0V
    return dict(NRd_s=NRk_s / gMs_N, NRd_c=NRk_c / gMc, VRd_s=VRk_s / gMs_V, VRd_cp=VRk_cp / gMc, VRd_c=VRk_c / gMc)


def check(R, NEd, VEd):
    bN = dict(steel=NEd / R["NRd_s"], cone=NEd / R["NRd_c"]); bV = dict(steel=VEd / R["VRd_s"], pryout=VEd / R["VRd_cp"], edge=VEd / R["VRd_c"])
    inter_s = bN["steel"] ** 2 + bV["steel"] ** 2; inter_c = bN["cone"] ** 1.5 + max(bV["pryout"], bV["edge"]) ** 1.5
    return dict(utilisation_N=bN, utilisation_V=bV, interaction_steel=inter_s, interaction_concrete=inter_c,
                governing=max(list(bN.values()) + list(bV.values()) + [inter_s, inter_c]))


CANDS = [(d, h, n, s) for n, s in ((1, 0.0), (2, 150.0)) for d in (10, 12, 16) for h in (60, 80, 100)]   # automated selection order: fewest anchors, smallest size
out = dict(note=__doc__, assumption="cracked C20/25, edge distance 100 mm, shear towards the edge; selection = first candidate with governing utilisation <= 1",
           candidates=[dict(d=d, hef=h, n=n, s=s) for d, h, n, s in CANDS], cases={})
for case, v in S["cases"].items():
    NEd = max(x.get("anchor_out_of_plane_kN") or 0 for e in v.values() for x in e["combinations"].values())
    VEd = max(x.get("anchor_vertical_kN") or 0 for e in v.values() for x in e["combinations"].values())
    if case == "Harare":
        out["cases"][case] = dict(NEd=NEd, VEd=VEd, method="EOTA TR 053 job-site tests required (masonry)", required_NRk_kN=2.5 * NEd, required_VRk_kN=2.5 * VEd)
        continue
    base = check(resist(10, 60, 1, 0), NEd, VEd); sel = None
    for d, h, n, s in CANDS:
        r = check(resist(d, h, n, s), NEd, VEd)
        if r["governing"] <= 1.0: sel = dict(d=d, hef=h, n=n, s=s, **r); break
    out["cases"][case] = dict(NEd=NEd, VEd=VEd, default_M10_hef60_single=base, selected=sel, pull_out="not checked (product ETA)", splitting="not checked (product ETA)")
json.dump(out, open(os.path.join(OD, "anchor_v4.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "note"}, indent=1))
