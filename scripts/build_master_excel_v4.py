"""Master Excel workbook with provenance, v3 (final revision).

Input sheets reuse the tagged-source extractors of build_master_excel.py (model inputs, LCA factors, ÖKOBAUDAT,
measured energy, weather files). Every v3 result file is flattened into long format (case, file, key path, value),
so each number reported in the manuscript can be traced to the file that produced it. Nothing is typed in by hand.
"""
import os, json, glob, hashlib, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import build_master_excel as B
from lcbf_mc import OUT

ROOT = B.ROOT
DEST = os.path.join(OUT, "register", "LCBF_master_provenance.xlsx")
CASES = {"Harare": "harare", "Regensburg": "regensburg", "Xian": "xian"}


def flat(obj, pre=""):
    if isinstance(obj, dict):
        for k, v in obj.items(): yield from flat(v, f"{pre}/{k}" if pre else str(k))
    elif isinstance(obj, list):
        if len(obj) > 60 and all(isinstance(v, (int, float)) or v is None for v in obj):
            a = np.array([np.nan if v is None else v for v in obj], float)
            yield pre + " [summary]", f"n={a.size} mean={np.nanmean(a):.6g} min={np.nanmin(a):.6g} max={np.nanmax(a):.6g}"
        else:
            for i, v in enumerate(obj): yield from flat(v, f"{pre}[{i}]")
    else:
        yield pre, obj


def long(files, cls):
    rows = []
    for f in files:
        try: d = json.load(open(f))
        except Exception: continue
        rel = os.path.relpath(f, ROOT); case = next((C for C, c in CASES.items() if f"/{c}/" in f), "all")
        for k, v in flat(d):
            if isinstance(v, float) and not np.isfinite(v): v = None
            rows.append(dict(case=case, file=rel, key=k, value=v if (v is None or np.isscalar(v)) else json.dumps(v), **{"class": cls}))
    return pd.DataFrame(rows)


def G(*p): return sorted(glob.glob(os.path.join(OUT, *p)))


def hashes():
    rows = []
    pats = ["outputs/*/optimisation_v3/*.json", "outputs/*/uncertainty_v3/*.json", "outputs/*/radiance_v3/*.json", "outputs/*/bim_v3/*.ifc",
            "outputs/*/wlc_v3/*.json", "outputs/*/recal_v3/*.json", "outputs/*/correction_v2/*.json", "outputs/structure_v3/*.json",
            "outputs/ifc_interop_v3/*.*", "outputs/pv_validation_v4/*", "outputs/efficiency_v4.json", "outputs/figures_v3/*.png", "verification/results_v3/*", "scripts/*.py", "scripts/*.sh", "scripts/lcbf_mc/*.py"]
    for p in pats:
        for f in sorted(glob.glob(os.path.join(ROOT, p))):
            if os.path.isfile(f): rows.append(dict(file=os.path.relpath(f, ROOT), bytes=os.path.getsize(f), sha256=hashlib.sha256(open(f, "rb").read()).hexdigest()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    old = pd.ExcelFile(os.path.join(OUT, "register", "LCBF_provenance_assumption_register.xlsx"))
    sheets = {"legend": B.legend(), "inputs_model_tags": B.model_inputs(), "inputs_register_v1": old.parse("inputs_and_assumptions"),
              "lca_factors": B.lca_factors(), "oekobaudat_datasets": B.oekobaudat(), "measured_energy": B.measured(), "weather_files": B.weather()}
    sheets["recalibration_regensburg"] = long(G("regensburg", "recal_v3", "*.json"), "S vs M")
    sheets["recalibration_xian"] = long(G("xian", "recal_v3", "*.json") + G("xian", "calibration", "*.json"), "S vs M")
    sheets["surrogates_conformal"] = long(G("*", "optimisation_v3", "surrogate*_results.json") + G("*", "optimisation_v3", "clf_independent_test.json"), "S")
    sheets["benchmarks_B1_B4"] = long([f for n in ("b1", "b2", "b3", "b4") for f in G("*", "optimisation_v3", f"{n}_results.json")], "S")
    sheets["statistics"] = long(G("*", "optimisation_v3", "stats_v3.json"), "C")
    sheets["designs_final"] = long(G("*", "optimisation_v3", "final_designs.json") + G("*", "optimisation_v3", "moo_results.json"), "S")
    sheets["eplus_resimulation"] = long(G("*", "optimisation_v3", "eplus_resim.json"), "S (EnergyPlus)")
    sheets["eq10_control"] = long(G("*", "optimisation_v3", "eq10_compare.json"), "S")
    sheets["wlc_en15978"] = long(G("*", "wlc_v3", "wlc_results.json"), "S")
    sheets["monte_carlo_sobol"] = long(G("*", "uncertainty_v3", "*.json"), "S")
    sheets["radiance"] = long(G("*", "radiance_v3", "radiance_v3_results.json"), "S (Radiance)")
    sheets["structure_opensees"] = long(G("structure_v3", "*.json") + G("figures_v3", "opensees3d_results_v3.json"), "S (OpenSeesPy)")
    sheets["ifc_geometry"] = long(G("*", "bim_v3", "bim_v3_results.json"), "R/S")
    sheets["ifc_interop_external"] = pd.concat([long(G("ifc_interop_v3", "report.json"), "S"), pd.read_csv(os.path.join(OUT, "ifc_interop_v3", "roundtrip.csv")).assign(file="outputs/ifc_interop_v3/roundtrip.csv")], ignore_index=True)
    sheets["ifc_missing_properties"] = pd.read_csv(os.path.join(OUT, "ifc_interop_v3", "missing_properties.csv"))
    for n in ("stata_vs_python_v3", "matlab_vs_python_v3"):
        f = os.path.join(ROOT, "verification", "results_v3", n + ".csv")
        if os.path.exists(f): sheets[n] = pd.read_csv(f)
    t = old.parse("tools_and_substitutions"); extra = os.path.join(OUT, "register", "tools_v2.csv")
    sheets["tools_substitutions"] = pd.concat([t] + [pd.read_csv(os.path.join(OUT, "register", f)) for f in ("tools_v2.csv", "tools_v3.csv", "tools_v4.csv") if os.path.exists(os.path.join(OUT, "register", f))], ignore_index=True)
    sheets["limitation_resolution"] = pd.read_csv(os.path.join(OUT, "register", "limitation_resolution_matrix_v4.csv"))
    sheets["doi_report"] = pd.read_csv(os.path.join(ROOT, "manuscript", "v4", "reports", "ref_verification_v4.csv"))
    sheets["recal_split_sample_v4"] = long([os.path.join(OUT, "regensburg", "recal_v3", "recal_v4.json")], "S vs M")
    sheets["pv_validation_v4"] = pd.concat([long([os.path.join(OUT, "pv_validation_v4", "pv_validation.json")], "S vs M (PVDAQ)")] +
        [pd.read_csv(f).assign(file=os.path.relpath(f, ROOT)) for f in sorted(glob.glob(os.path.join(OUT, "pv_validation_v4", "*.csv")))], ignore_index=True)
    sheets["pv_uncertainty_final"] = long([os.path.join(OUT, "pv_validation_v4", "pv_uncertainty_v5.json")], "S vs M (PVDAQ)")
    sheets["xian_temporal_final"] = long([os.path.join(OUT, "xian", "recal_v3", "recal_v5_temporal.json")], "S vs M")
    sheets["ifc_schema_repair_r3"] = long([os.path.join(OUT, "ifc_interop_v3", f) for f in ("schema_repair_v6.json", "schema_original_express_v6.json", "schema_repair_reimport_v6.json")], "C (validation)")
    sheets["regensburg_boundary_r3"] = long([os.path.join(OUT, "regensburg", "recal_v3", "recal_v6_boundary.json")], "S vs M")
    sheets["facade_irradiance_r4"] = long([os.path.join(OUT, "facade_irradiance_v7", "facade_irradiance_v7.json")], "S vs M (Burgos)")
    sheets["eq9_check_r3"] = long([os.path.join(OUT, "register", "eq9_check_r3.json")], "C (verification)")
    sheets["anchors_en1992_4_v4"] = long([os.path.join(OUT, "structure_v3", "anchor_v4.json")], "S (EN 1992-4)")
    sheets["efficiency_v4"] = long([os.path.join(OUT, "efficiency_v4.json")], "S (timing)")
    sheets["file_hashes"] = hashes()
    with pd.ExcelWriter(DEST, engine="openpyxl") as w:
        idx = pd.DataFrame([(n, len(df)) for n, df in sheets.items()], columns=["sheet", "rows"])
        idx.to_excel(w, sheet_name="index", index=False)
        for n, df in sheets.items():
            df.to_excel(w, sheet_name=n[:31], index=False)
            ws = w.sheets[n[:31]]; ws.freeze_panes = "A2"
            for col in ws.columns: ws.column_dimensions[col[0].column_letter].width = min(60, max(10, max(len(str(c.value or ""))  for c in col[:200]) + 2))
    print(DEST); print(idx.to_string(index=False))
