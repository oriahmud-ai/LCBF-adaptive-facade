"""Master Excel workbook with provenance (gap-resolution round).

Every input and every reported output is one row with its provenance class:
  M measured | P published (P* = value of the original study) | C calculated from P/M | R reconstructed geometry |
  A assumed (range propagated in the Monte Carlo analysis) | S simulated (model output)
Sheets are generated from the code (provenance tags in lcbf_mc/model.py and lca.py), the ÖKOBAUDAT extraction and the
result files; nothing is typed in by hand except the class legend.
"""
import os, re, json, glob, hashlib, sys, inspect
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from lcbf_mc import model as M, lca, OUT, DATA

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(OUT, "register", "LCBF_master_provenance.xlsx")
CASES = {"Harare": "harare", "Regensburg": "regensburg", "Xian": "xian"}


def J(*p):
    fn = os.path.join(OUT, *p); return json.load(open(fn)) if os.path.exists(fn) else None


def legend():
    return pd.DataFrame([("M", "measured (metered energy, station weather)"), ("P", "published value, used as given"),
                         ("P*", "value of the original (Harare) study"), ("C", "calculated from P or M data"),
                         ("R", "reconstructed geometry (no drawings available)"), ("A", "assumed; low/base/high range propagated in the Monte Carlo analysis"),
                         ("S", "simulated output of the LCBF models")], columns=["class", "meaning"])


def model_inputs():
    """Case parameters with the provenance tags written beside them in lcbf_mc/model.py."""
    rows = []
    src = inspect.getsource(M)
    for case, fn in (("Regensburg", "regensburg"), ("Xian", "xian"), ("Harare", "harare")):
        body = re.search(rf"def {fn}\(\):(.*?)(?=\ndef )", src, flags=re.S).group(1)
        b = getattr(M, fn)()
        for line in body.split("\n"):
            m = re.match(r"\s*(.*?),?\s*#\s*([APCRM]\*?)\b[:\s]*(.*)$", line)
            if not m: continue
            keys = re.findall(r"(\w+)\s*=", m.group(1))
            for k in keys:
                if k in b:
                    v = b[k]; rows.append(dict(case=case, parameter=k, value=json.dumps(v, default=str) if not np.isscalar(v) else v, class_=m.group(2), note=m.group(3).strip(), source="lcbf_mc/model.py"))
    return pd.DataFrame(rows).rename(columns={"class_": "class"})


def lca_factors():
    rows = [dict(parameter=k, low=v[0][0], base=v[0][1], high=v[0][2], unit=v[1], **{"class": v[2]}, source=v[3]) for k, v in lca.F.items()]
    for case, g in lca.GRID.items():
        rows.append(dict(parameter=f"grid factor {case}", low=None, base=g["ef0"], high=None, unit="kgCO2e/kWh", **{"class": "P"}, source=g["src"]))
        rows.append(dict(parameter=f"decarbonisation {case} (moderate, deep)", low=None, base=json.dumps([g["moderate"], g["deep"]]), high=None, unit="(year, kgCO2e/kWh)", **{"class": "A"}, source="scenario assumption"))
    for k, v in lca.LIFE.items():
        rows.append(dict(parameter=f"service life {k}", low=None, base=v, high=None, unit="a", **{"class": "A"}, source="lcbf_mc/lca.py LIFE"))
    return pd.DataFrame(rows)


def oekobaudat():
    d = json.load(open(os.path.join(DATA, "raw", "oekobaudat", "oekobaudat_selected.json"))); rows = []
    for k, v in d.items():
        if not isinstance(v, dict) or "gwp_total" not in v: continue
        g = v["gwp_total"]
        rows.append(dict(key=k, name=v["name"], use=v.get("use"), uuid=v["uuid"], version=v.get("version"), declared_unit=f'{v.get("declared_amount")} {v.get("declared_unit")}',
                         A1_A3=g.get("A1-A3"), C3=g.get("C3"), C4=g.get("C4"), D=sum(q for m, q in g.items() if m.startswith("D")), ref_year=v.get("ref_year"),
                         subtype=v.get("subtype"), url=v.get("url"), **{"class": "P"}))
    return pd.DataFrame(rows)


def calibration():
    rows = []
    r = J("regensburg", "calibration", "bayes_results.json")
    if r:
        for k, q in r["posterior"].items(): rows.append(dict(case="Regensburg", item=f"posterior {k}", mean=q["mean"], sd=q["sd"], q025=q["q025"], q975=q["q975"], **{"class": "C"}))
        for per in ("calibration_2017", "validation_2018"):
            for e in ("heat", "cool"):
                g = r[per][e]["gof"]; rows.append(dict(case="Regensburg", item=f"{per} {e}", NMBE=g["NMBE"], CVRMSE=g["CVRMSE"], RMSE=g["RMSE"], MAE=g["MAE"], R2=g["R2"], coverage95=r[per][e]["coverage95"], **{"class": "S vs M"}))
    x = J("xian", "calibration", "bayes_results.json")
    if x:
        for k, q in x["posterior"].items(): rows.append(dict(case="Xian", item=f"posterior {k}", mean=q["mean"], sd=q["sd"], q025=q["q025"], q975=q["q975"], **{"class": "C"}))
        for per in ("calibrated", "loo_cv"):
            g = x[per].get("gof", {}); rows.append(dict(case="Xian", item=per, NMBE=g.get("NMBE"), CVRMSE=g.get("CVRMSE"), RMSE=g.get("RMSE"), MAE=g.get("MAE"), R2=g.get("R2"), coverage95=x[per].get("coverage95"), **{"class": "S vs M"}))
    return pd.DataFrame(rows)


def measured():
    rows = []
    sys.argv = sys.argv[:1]
    from calibrate_regensburg import MEAS
    for c in MEAS.columns:
        for m, v in MEAS[c].items(): rows.append(dict(case="Regensburg", series=c, month=m, kWh=v, **{"class": "M"}, source="Singh, Mendeley Data 10.17632/x6xwvb2r9r and 10.17632/5kskbt6w2s, via author-compiled input register"))
    from calibrate_xian import MEAS as MX
    for m, v in enumerate(MX, 1): rows.append(dict(case="Xian", series="electricity_2022", month=m, kWh=v, **{"class": "M"}, source="Cao, Chen, Yang (2026) Buildings 16(14) 2730"))
    return pd.DataFrame(rows)


def weather():
    rows = []
    for f in sorted(glob.glob(os.path.join(DATA, "derived", "weather", "*.epw")) + glob.glob(os.path.join(DATA, "raw", "*", "*.epw")) + glob.glob(os.path.join(DATA, "raw", "*", "*", "*.epw"))):
        h = hashlib.sha256(open(f, "rb").read()).hexdigest()
        cls = "M (station) + C (gap filling)" if "ISD" in f or "DWD" in f else "P (typical year)"
        rows.append(dict(file=os.path.relpath(f, ROOT), bytes=os.path.getsize(f), sha256=h, **{"class": cls}))
    return pd.DataFrame(rows)


def designs_and_outputs():
    rows = []
    for case, c in CASES.items():
        fd = J(c, "optimisation_v2", "final_designs.json")
        if not fd: continue
        for d, v in fd.items():
            row = dict(case=case, design=d, scope=v.get("scope"), **{"class": "S"}); row.update({f"x_{k}": q for k, q in v["x"].items()})
            row.update({k: q for k, q in v["r"].items() if np.isscalar(q)}); rows.append(row)
    return pd.DataFrame(rows)


def eplus_resim():
    rows = []
    for case, c in CASES.items():
        for e in (J(c, "optimisation_v2", "eplus_resim.json") or []):
            rows.append(dict(case=case, **{k: v for k, v in e.items() if np.isscalar(v)}, **{"class": "S (EnergyPlus vs corrected model)"}))
    return pd.DataFrame(rows)


def benchmarks():
    rows = []
    for case, c in CASES.items():
        b1 = J(c, "optimisation_v2", "b1_results.json")
        if b1:
            for mode in ("UA", "plain"):
                for a, s in b1[mode]["summary"].items(): rows.append(dict(case=case, benchmark="B1", mode=mode, algorithm=a, **{k: v for k, v in s.items() if np.isscalar(v)}))
        b3 = J(c, "optimisation_v2", "b3_results.json")
        if b3:
            for w, s in b3["summary"].items(): rows.append(dict(case=case, benchmark="B3", algorithm=w, **{k: v for k, v in s.items() if np.isscalar(v)}))
        b2 = J(c, "optimisation_v2", "b2_results.json")
        if b2:
            for a, s in b2["summary"].items(): rows.append(dict(case=case, benchmark="B2", algorithm=a, **{k: v for k, v in s.items() if np.isscalar(v)}))
        b4 = J(c, "optimisation_v2", "b4_results.json")
        if b4:
            for k, t in b4["tests"].items(): rows.append(dict(case=case, benchmark="B4", algorithm=f"NSGA-II {k}", **t))
    return pd.DataFrame(rows).assign(**{"class": "S"})


def uncertainty():
    rows = []
    for case, c in CASES.items():
        mc = J(c, "uncertainty_v2", "mc_results.json")
        if mc:
            for d, s in mc["vs_D0"].items(): rows.append(dict(case=case, kind="MC vs D0", design=d, N=mc["N"], **s))
            for d, s in mc["summary"].items(): rows.append(dict(case=case, kind="MC WLC", design=d, N=mc["N"], **s["WLC"]))
        sb = J(c, "uncertainty_v2", "sobol_results.json")
        if sb:
            for t in [t for t in sb if isinstance(sb[t], dict) and "ST" in sb[t]]:
                for n, s1, st in zip(sb["names"], sb[t]["S1"], sb[t]["ST"]): rows.append(dict(case=case, kind=f"Sobol {t}", design=n, S1=s1, ST=st, N=sb["n"]))
    return pd.DataFrame(rows).assign(**{"class": "S"})


def radiance():
    rows = []
    for case, c in CASES.items():
        r = J(c, "radiance", "radiance_results.json") or {}
        for d, v in r.items():
            for z, m in v.get("zones", {}).items(): rows.append(dict(case=case, design=d, zone=z, **{k: q for k, q in m.items() if np.isscalar(q)}))
        g = J(c, "radiance", "glare_calibration.json")
        if g: rows.append(dict(case=case, design="glare calibration", zone="all", k_match=g["k_match"], k_ls=g["k_ls"], f_rad=g["f_rad"], f_proxy_old=g["f_proxy_old"]))
    return pd.DataFrame(rows).assign(**{"class": "S (Radiance)"})


def geometry():
    rows = []
    for case, c in CASES.items():
        r = J(c, "bim_v2", "bim_v2_results.json") or {}
        for d, v in r.items():
            row = dict(case=case, design=d, ifc=v["ifc"]); row.update({k: q for k, q in v["takeoff"].items() if np.isscalar(q)}); rows.append(row)
            for el, pr in v.get("provenance", {}).items(): rows.append(dict(case=case, design=d, element=el, provenance=json.dumps(pr)))
    return pd.DataFrame(rows)


def hashes():
    rows = []
    pats = ["outputs/*/optimisation_v2/*.json", "outputs/*/uncertainty_v2/*.json", "outputs/*/radiance/*.json", "outputs/*/bim_v2/*.ifc", "outputs/*/correction_v2/*.json",
            "outputs/*/calibration/*.json", "outputs/figures_v2/*.png", "outputs/verification_v2/*", "scripts/*.py", "scripts/lcbf_mc/*.py"]
    for p in pats:
        for f in sorted(glob.glob(os.path.join(ROOT, p))):
            rows.append(dict(file=os.path.relpath(f, ROOT), bytes=os.path.getsize(f), sha256=hashlib.sha256(open(f, "rb").read()).hexdigest()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    old = pd.ExcelFile(os.path.join(OUT, "register", "LCBF_provenance_assumption_register.xlsx"))
    sheets = {"legend": legend(), "inputs_model_tags": model_inputs(), "inputs_register_v1": old.parse("inputs_and_assumptions"),
              "lca_factors": lca_factors(), "oekobaudat_datasets": oekobaudat(), "measured_energy": measured(), "weather_files": weather(),
              "calibration": calibration(), "geometry_ifc": geometry(), "designs_outputs": designs_and_outputs(), "eplus_resimulation": eplus_resim(),
              "benchmarks": benchmarks(), "radiance": radiance(), "uncertainty": uncertainty(), "tools_substitutions": old.parse("tools_and_substitutions"), "file_hashes": hashes()}
    extra = os.path.join(OUT, "register", "tools_v2.csv")
    if os.path.exists(extra): sheets["tools_substitutions"] = pd.concat([sheets["tools_substitutions"], pd.read_csv(extra)], ignore_index=True)
    lim = os.path.join(OUT, "register", "limitation_resolution_matrix.csv")
    if os.path.exists(lim): sheets["limitation_resolution"] = pd.read_csv(lim)
    with pd.ExcelWriter(DEST, engine="openpyxl") as w:
        for n, df in sheets.items():
            df.to_excel(w, sheet_name=n[:31], index=False)
            ws = w.sheets[n[:31]]
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(48, max(10, max(len(str(c.value)) if c.value is not None else 0 for c in col[:60]) + 2))
            ws.freeze_panes = "A2"
    print("written", DEST, {n: len(df) for n, df in sheets.items()})
