"""Fetch selected ÖKOBAUDAT (release OBD_2024_III) datasets and extract GWP-total per EN 15804 module."""
import json, glob, os, sys, urllib.request, time
D = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "oekobaudat")
SEL = {  # key: (uuid prefix, use)
 "brick_solid": ("1401638f", "solid clay brick (Vormauerziegel), Harare/Xi'an load-bearing walls"),
 "brick_hollow": ("30514538", "Mauerziegel ungefuellt"),
 "mortar": ("cc74810a", "masonry mortar"),
 "plaster_int": ("7e0c008a", "interior gypsum plaster"),
 "render_ext": ("dca9f05c", "lime-cement render"),
 "concrete_c2025": ("d5d98d4b", "concrete C20/25"),
 "concrete_c2530": ("8347f9a7", "concrete C25/30"),
 "concrete_recycled": ("3e15eb88", "recycled-aggregate concrete C30/37 (low-carbon option proxy)"),
 "rebar": ("f6861618", "reinforcing steel"),
 "screed": ("86d919ee", "cement screed"),
 "tile_adhesive": ("8a115164", "tile adhesive"),
 "ceramic_tile": ("98a6e52b", "ceramic tiles"),
 "paint_int": ("b0b25f5c", "interior dispersion paint"),
 "paint_ext": ("8c5e949d", "facade dispersion paint"),
 "timber": ("6b363ddc", "structural timber KVH"),
 "roof_tile_clay": ("592ffe6e", "clay roof tile"),
 "roof_tile_concrete": ("ee6d9736", "concrete roof tile"),
 "bitumen": ("25db4367", "bitumen membrane PYE-PV 200 S5"),
 "mw_facade": ("50d421e2", "mineral wool facade"),
 "mw_roof": ("60311c13", "mineral wool flat roof"),
 "eps": ("bd7ae84e", "EPS 15 kg/m3"),
 "xps": ("c4ddfdbc", "XPS"),
 "igu2": ("d7bf4202", "double-glazed IGU"),
 "float": ("e94dbfcc", "float glass"),
 "al_profile": ("3feca796", "aluminium profile"),
 "al_sheet": ("143a4df2", "aluminium sheet"),
 "window_al": ("d37635ad", "aluminium window (VFF)"),
 "pv_1000": ("09c650e7", "PV system, 1000 kWh/m2a"),
 "pv_1200": ("0c15bd96", "PV system, 1200 kWh/m2a"),
 "cable3": ("d917dbf2", "cable 3-core"),
 "heat_pump_aw10": ("b5b68b14", "air-water heat pump 10 kW"),
 "split_ac_per_kw": ("d6a6a07b", "direct-expansion air conditioner per kW"),
 "radiator": ("9b6db56a", "radiator"),
 "ext_blind": ("650a4800", "external venetian blind (louvre proxy)"),
 "window_drive": ("282f6f8e", "electric window drive (actuator/controller proxy)"),
 "steel_sheet_galv": ("717f4a1c", "galvanised steel sheet"),
}
idx = {}
for fn in glob.glob(os.path.join(D, "s_*.json")):
    for x in json.load(open(fn))["data"]:
        idx[x["uuid"]] = x
out = {}
for k, (pre, use) in SEL.items():
    u = [v for v in idx if v.startswith(pre)][0]
    url = f"https://oekobaudat.de/OEKOBAU.DAT/resource/processes/{u}?format=json&view=extended"
    fp = os.path.join(D, f"p_{u}.json")
    if not os.path.exists(fp):
        for i in range(3):
            try:
                urllib.request.urlretrieve(url, fp); break
            except Exception as e:
                time.sleep(3)
    d = json.load(open(fp))
    gwp = {}
    for r in d.get("LCIAResults", {}).get("LCIAResult", []):
        nm = r["referenceToLCIAMethodDataSet"]["shortDescription"][0]["value"]
        if "GWP-total" in nm or nm.startswith("Globales Erwärmungspotenzial total") or nm.startswith("Global Warming Potential total") or nm.strip() == "Climate change":
            for a in r.get("other", {}).get("anies", []):
                if "module" in a and "value" in a:
                    sc = a.get("scenario")
                    key = a["module"] + (f"[{sc}]" if sc else "")
                    try: gwp.setdefault(key, float(a["value"]))
                    except: pass
    if "A1-A3" not in gwp and all(m in gwp for m in ("A1", "A2", "A3")):
        gwp["A1-A3"] = gwp["A1"] + gwp["A2"] + gwp["A3"]
    ex = [e for e in d["exchanges"]["exchange"] if e.get("referenceFlow")][0]
    fp_ = [p for p in ex.get("flowProperties", []) if p.get("referenceFlowProperty")]
    unit = fp_[0]["referenceUnit"] if fp_ else "?"
    amt = ex.get("meanAmount", 1.0)
    mp = {m["name"]: (m.get("value"), m.get("unit")) for m in ex.get("materialProperties", [])}
    name = d["processInformation"]["dataSetInformation"]["name"]["baseName"][0]["value"]
    out[k] = dict(uuid=u, version=d.get("version"), name=name, use=use, declared_amount=amt, declared_unit=unit,
                  material_properties=mp, gwp_total=gwp, geo=idx[u]["geo"], ref_year=idx[u]["refYear"], subtype=idx[u].get("subType"),
                  url=f"https://oekobaudat.de/OEKOBAU.DAT/datasetdetail/process.xhtml?uuid={u}&version={d.get('version')}", datastock="OBD_2024_III")
    print(k, amt, unit, {m: v for m, v in gwp.items() if m in ("A1-A3", "C3", "C4", "D")}, mp.get("gross density") or mp.get("grammage") or "")
out["_qa_rejected"] = dict(uuid="68dc03ba-e55a-4738-9601-67732f3580e0", name="EMERUS ultra low-carbon Aluminium profile", reason="GWP-total A1-A3 = 16469 per kg and GWP-fossil 17564 > total: inconsistent entry; not used. Low-carbon aluminium option keeps the original-study recycled factor (P*).")
json.dump(out, open(os.path.join(D, "oekobaudat_selected.json"), "w"), indent=1, ensure_ascii=False)
