"""R0: rebuild data/raw/oekobaudat/oekobaudat_selected.json (not redistributed) from the archived provenance register
(sheet 'oekobaudat_datasets' of outputs/register/LCBF_master_provenance.xlsx), which lists the same OBD_2024_III datasets."""
import os, json, re, openpyxl
from common import REPO
wb = openpyxl.load_workbook(os.path.join(REPO, "outputs/register/LCBF_master_provenance.xlsx"), read_only=True)
rows = list(wb["oekobaudat_datasets"].iter_rows(values_only=True)); h = rows[0]
out = {}
# gross densities recovered exactly from the archived base inventory by r0b_densities.py (kg/m3)
DENS = {"screed": 2400.0, "mortar": 1500.0}
for r in rows[1:]:
    d = dict(zip(h, r))
    if not d["key"]: continue
    amt = float(re.match(r"([0-9.]+)", d["declared_unit"]).group(1)); unit = d["declared_unit"].split()[-1]
    g = {"A1-A3": d["A1_A3"] or 0.0}
    if d["C3"] is not None: g["C3"] = d["C3"]
    if d["C4"] is not None: g["C4"] = d["C4"]
    if d["D"] is not None: g["D"] = d["D"]
    out[d["key"]] = dict(uuid=d["uuid"], version=d["version"], name=d["name"], use=d["use"], declared_amount=amt,
                         declared_unit=unit, gwp_total=g, material_properties=({"gross density": [DENS[d["key"]]]} if d["key"] in DENS else {}), datastock="OBD_2024_III", url=d["url"])
os.makedirs(os.path.join(REPO, "data/raw/oekobaudat"), exist_ok=True)
json.dump(out, open(os.path.join(REPO, "data/raw/oekobaudat/oekobaudat_selected.json"), "w"), indent=1)
print(len(out), "datasets written")
