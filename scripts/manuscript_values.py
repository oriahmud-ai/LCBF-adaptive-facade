import os as _os; LCBF_ROOT = _os.environ.get("LCBF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
# Numerical values quoted in the manuscript, computed only from result files in outputs/ (dictionary V).
# Used to fill the manuscript text; run check_manuscript_values.py to recompute and compare them. Keys are prefixed by case: H Harare, R Regensburg, X Xi'an.
import json as _j, os as _o, numpy as _np, csv as _csv

_OUT = LCBF_ROOT + "/outputs"
_C = {"H": "harare", "R": "regensburg", "X": "xian"}
_CN = {"H": "Harare", "R": "Regensburg", "X": "Xian"}


def _J(*p):
    fn = _o.path.join(_OUT, *p)
    return _j.load(open(fn)) if _o.path.exists(fn) else None


def f0(v): return "–" if v is None or v != v else ("0" if abs(v) < 0.5 else f"{v:,.0f}".replace("-", "−"))
def f1(v): return "–" if v is None or v != v else f"{v:,.1f}".replace("-", "−")
def f2(v): return "–" if v is None or v != v else f"{v:,.2f}".replace("-", "−")
def f3(v): return "–" if v is None or v != v else f"{v:.3f}".replace("-", "−")
def pct(v, d=1): return "–" if v is None or v != v else (f"{v:.{d}f}").replace("-", "−")
def pv(p):
    if p is None: return "–"
    if p < 0.001: return "< 0.001"
    return f"{p:.3f}"

# ---- IFC interoperability on independently authored models (ifc_interop_v3.py) ----
_ifc = _J("ifc_interop_v3", "report.json")
if _ifc:
    _lab = {"Ifc4_SampleHouse": "Xbim house (IFC4)", "Ifc4_Revit_ARC": "Revit 2021 building (IFC4)", "Ifc2x3_Duplex_Architecture": "Revit 2011 duplex (IFC2X3)"}
    _miss = {}
    with open(_o.path.join(_OUT, "ifc_interop_v3", "missing_properties.csv")) as f:
        for r in _csv.DictReader(f):
            m = _miss.setdefault(r["model"], [0, 0, set()]); m[0] += int(r["n_elements"]); m[1] += int(r["n_missing"])
            if int(r["n_missing"]) > 0: m[2].add(r["property"])
    rows = ["| | " + " | ".join(_lab[r["model"]] for r in _ifc) + " |", "|---|" + ":-:|" * len(_ifc)]
    def row(name, fn): rows.append(f"| {name} | " + " | ".join(fn(r) for r in _ifc) + " |")
    row("Entities; GUIDs; property values", lambda r: f"{r['entities']:,}; {r['roundtrip']['guids_orig']:,}; {r['roundtrip']['props_orig']:,}")
    row("Schema issues in / out", lambda r: f"{r['validation_input']['n_issues']} / {r['validation_output']['n_issues']}")
    row("Required property values missing", lambda r: f"{_miss[r['model']][1]:,} of {_miss[r['model']][0]:,} ({100*_miss[r['model']][1]/_miss[r['model']][0]:.0f}%)")
    row("Storeys; floor area (m²)", lambda r: f"{r['import_summary']['n_floors']}; {r['import_summary']['floor_area']:.1f}")
    row("Wall / window area lost in abstraction", lambda r: pct(100*r['abstraction_loss']['total_wall_rel']) + "% / " + pct(100*r['abstraction_loss']['total_window_rel']) + "%")
    row("EnergyPlus heating / cooling (kWh/m²)", lambda r: f"{r['eplus_D0']['heat_kwh_m2']:.1f} / {r['eplus_D0']['cool_kwh_m2']:.1f}")
    row("Frame section; β", lambda r: f"{r['structure']['section']}; {r['structure']['beta']:.2f}")
    row("WLC as found → optimised (kg CO₂e/m², 60 a, incremental scope)", lambda r: f"{r['D0']['WLC']:,.0f} → {r['optimum']['r']['WLC']:,.0f}")
    row("Elements written back", lambda r: f"{r['n_new_elements']}")
    row("GUIDs / properties lost; max geometry error", lambda r: f"{r['roundtrip']['guids_lost']} / {r['roundtrip']['props_changed_or_lost']}; {r['roundtrip']['geom_max_rel_area']:.0f}")
    row("Total pipeline time (s)", lambda r: f"{sum(r['timing_s'].values()):.0f}")
    V["TAB_ifc"] = "\n".join(rows)
    V["ifc_n_models"] = str(len(_ifc))
    V["ifc_guids_total"] = f"{sum(r['roundtrip']['guids_orig'] for r in _ifc):,}"
    V["ifc_props_total"] = f"{sum(r['roundtrip']['props_orig'] for r in _ifc):,}"
    V["ifc_time_max"] = f0(max(sum(r['timing_s'].values()) for r in _ifc))
    V["ifc_time_min"] = f0(min(sum(r['timing_s'].values()) for r in _ifc))
    _d = [r for r in _ifc if r["schema"] == "IFC2X3"][0]
    V["ifc_mig_issues"] = str(_d["validation_output"]["n_issues"])
    _sr = _J("ifc_interop_v3", "schema_repair_v6.json"); _so = _J("ifc_interop_v3", "schema_original_express_v6.json")
    if _sr:
        V["ifc_schema_err"] = ", ".join(str(r["errors_before"]) for r in _sr)
        V["ifc_schema_src"] = ", ".join(str(_so[r["file"].split("/")[-1].replace("_LCBF_IFC4.ifc", ".ifc")]["n"]) for r in _sr)
        V["ifc_schema_after"] = str(max(r["errors_after"] for r in _sr))
        V["ifc_schema_nrep"] = f"{sum(sum(r['repairs'].values()) for r in _sr):,}"
        V["ifc_schema_vals"] = f"{sum(r['roundtrip']['n_property_values'] for r in _sr):,}"
        assert all(r["roundtrip"]["guids_identical"] and r["roundtrip"]["property_values_preserved"] for r in _sr)
    V["ifc_wall_loss_max"] = pct(-100 * min(r["abstraction_loss"]["total_wall_rel"] for r in _ifc), 0)
    _rv = [r for r in _ifc if r["model"] == "Ifc4_Revit_ARC"][0]
    V["ifc_revit_U_max"] = f1(_rv["U_declared"]["wall"]["declared_range"][1]); V["ifc_revit_U_n"] = f"{_rv['U_declared']['wall']['n_declared'] - _rv['U_declared']['wall']['n_plausible']} of {_rv['U_declared']['wall']['n_declared']}"
    _red = [100 * (1 - r["optimum"]["r"]["WLC"] / r["D0"]["WLC"]) for r in _ifc]
    V["ifc_red_range"] = f"{min(_red):.0f}–{max(_red):.0f}"
    V["ifc_miss_share_range"] = f"{min(100*_miss[m][1]/_miss[m][0] for m in _miss):.0f}–{max(100*_miss[m][1]/_miss[m][0] for m in _miss):.0f}"

# ---- structure (struct_v3.py) ----
_s = _J("structure_v3", "struct_results.json")
if _s:
    _b = _s["benchmarks"]["results"]
    V["st_bench_err"] = f"{max(max(r['M_rel_err'], r['d_rel_err']) for r in _b):.0e}"
    bet = [(c, o, v) for c, d in _s["cases"].items() for o, v in d.items()]
    V["st_form_range"] = f"{min(v['FORM']['beta'] for _, _, v in bet):.2f}–{max(v['FORM']['beta'] for _, _, v in bet):.2f}"
    V["st_is_range"] = f"{min(v['IS']['beta'] for _, _, v in bet):.2f}–{max(v['IS']['beta'] for _, _, v in bet):.2f}"
    V["st_mc_range"] = f"{min(v['MC']['beta'] for _, _, v in bet):.2f}–{max(v['MC']['beta'] for _, _, v in bet):.2f}"
    V["st_dform_is_max"] = f"{max(abs(v['FORM']['beta'] - v['IS']['beta']) for _, _, v in bet):.3f}"
    V["st_util_uls_max"] = f2(max(v["util_uls"] for _, _, v in bet)); V["st_util_sls_max"] = f2(max(v["util_sls"] for _, _, v in bet))
    V["st_beta60_min"] = f2(min(v["FORM_60a_approx"] for _, _, v in bet))
    V["st_anchor_max"] = f1(max(cmb["anchor_out_of_plane_kN"] for _, _, v in bet for cmb in v["combinations"].values() if cmb.get("anchor_out_of_plane_kN") is not None))
    V["st_mc_n"] = f"{bet[0][2]['MC']['n']:,}"; V["st_is_n"] = f"{bet[0][2]['IS']['n']:,}"

# ---- Xi'an bias-corrected weather (recal_xian_v3.py build_w1) ----
def _epw_ghi(fn):
    tot = 0.0
    with open(fn) as f:
        for i, ln in enumerate(f):
            if i >= 8: tot += float(ln.split(",")[13])
    return tot / 1000.0
_w1 = LCBF_ROOT + "/data/derived/weather/Xian_ISD-POWERbc_2022.epw"
if _o.path.exists(_w1): V["X_ghi_bc"] = f"{_epw_ghi(_w1):,.0f}"

# ---- Regensburg recalibration (recal_regensburg_v3.py, recal_diag_v3.py) ----
_rr = _J("regensburg", "recal_v3", "recal_results.json"); _rd = _J("regensburg", "recal_v3", "diagnostics.json")
if _rr:
    _S = _rr["structures"]; _lbl = {"S0_H2_allyear": "S0 electricity, all year", "S1_H1_thermal": "S1 thermal, all year",
        "S2_H2_season2017": "S2 electricity, 2017 meter seasons", "S3_H2_changeover": "S3 electricity, changeover", "S4_changeover_partcool": "S4 S3 + part-cooled area",
        "S5_changeover_partcool_cop": "S5 S4 + free efficiencies", "S6_H1_changeover_partcool": "S6 thermal, changeover, part-cooled"}
    rows = ["| Structure | 2017 objective | 2018 heating NMBE / CV(RMSE) / R² | 2018 cooling NMBE / CV(RMSE) / R² | Exact E+ 2018 heating / cooling CV(RMSE) |", "|---|:-:|:-:|:-:|:-:|"]
    for k, s in _S.items():
        g = s["gof_2018"]; ex = _rr.get("exact", {}).get(k)
        exs = f"{f1(ex['2018']['gof']['heat']['CVRMSE'])} / {f1(ex['2018']['gof']['cool']['CVRMSE'])}" if ex else "–"
        rows.append(f"| {_lbl[k]} | {f1(s['objective_2017'])} | {f1(g['heat']['NMBE'])} / {f1(g['heat']['CVRMSE'])} / {f2(g['heat']['R2'])} | {f1(g['cool']['NMBE'])} / {f1(g['cool']['CVRMSE'])} / {f2(g['cool']['R2'])} | {exs} |")
    V["TAB_recal"] = "\n".join(rows)
    V["R_S0_hcv"] = f1(_S["S0_H2_allyear"]["gof_2018"]["heat"]["CVRMSE"]); V["R_S0_ccv"] = f1(_S["S0_H2_allyear"]["gof_2018"]["cool"]["CVRMSE"])
    _s1 = _S["S1_H1_thermal"]; V["R_S1_cool_ratio"] = f1(sum(_s1["pred_2018"]["cool"]) / sum(_rr["measured"]["2018"]["cool"]))
    V["R_S6_fc"] = f"{100*_S['S6_H1_changeover_partcool']['structural']['f_c']:.0f}%"
    _s5 = _S["S5_changeover_partcool_cop"]["gof_2018"]
    V["R_S5_hnmbe"] = f1(_s5["heat"]["NMBE"]); V["R_S5_hcv"] = f1(_s5["heat"]["CVRMSE"]); V["R_S5_ccv"] = f1(_s5["cool"]["CVRMSE"])
    if _rr.get("exact"):
        V["R_exact_maxdiff"] = f1(max(abs(_rr["exact"][k]["2018"]["gof"][q]["CVRMSE"] - _S[k]["gof_2018"][q]["CVRMSE"]) for k in _rr["exact"] for q in ("heat", "cool")))
    if _rr.get("bayes"):
        _bb = _rr["bayes"]["S5_changeover_partcool_cop"]["pred"]["2018"]["gof"]
        V["R_bay_hcov"] = f0(100 * _bb["heat"]["coverage95"]); V["R_bay_ccov"] = f0(100 * _bb["cool"]["coverage95"])
if _rd:
    V["R_dd_hcv17"] = f0(_rd["heat_regression"]["CVRMSE_by_year"]["2017"]); V["R_dd_hcv18"] = f0(_rd["heat_regression"]["CVRMSE_by_year"]["2018"])
    V["R_dd_ccv17"] = f0(_rd["cool_regression"]["CVRMSE_by_year"]["2017"]); V["R_dd_ccv18"] = f0(_rd["cool_regression"]["CVRMSE_by_year"]["2018"])
    _se = _rd["resolution"]["S5_changeover_partcool_cop"]["season"]
    V["R_S5_season_h"] = f"NMBE {f1(_se['heat_NMBE'])}, CV(RMSE) {f1(_se['heat_CV'])}"; V["R_S5_season_c"] = f"NMBE {f1(_se['cool_NMBE'])}, CV(RMSE) {f1(_se['cool_CV'])}"

# ---- surrogates, conformal, classifiers (surrogate_results.json, clf_independent_test.json) ----
_rows = ["| | Harare | Regensburg | Xi'an |", "|---|:-:|:-:|:-:|"]
_SR = {k: _J(c, "optimisation_v3", "surrogate_results.json") for k, c in _C.items()}
_CT = {k: _J(c, "optimisation_v3", "clf_independent_test.json") for k, c in _C.items()}
if all(_SR.values()):
    def _r(name, fn): _rows.append(f"| {name} | " + " | ".join(fn(k) for k in "HRX") + " |")
    _r("WLC learner; test R²; CV(RMSE) (%)", lambda k: f"{_SR[k]['selected']['WLC']}; {f3(_SR[k]['learners']['WLC']['test']['R2'])}; {f2(_SR[k]['learners']['WLC']['test']['CVRMSE'])}")
    _r("WLC 90% one-sided margin (kg CO₂e/m²); test coverage", lambda k: f"{f1(_SR[k]['margins90']['WLC'])}; {f2(_SR[k]['one_sided_coverage_test']['WLC'])}")
    _r("WLC two-sided 90% width; coverage", lambda k: f"{f1(_SR[k]['interval_widths']['WLC']['two_sided_width'])}; {f2(_SR[k]['interval_widths']['WLC']['two_sided_coverage'])}")
    _r("Constraint coverage: glare / overheating / LCC", lambda k: " / ".join(f2(_SR[k]['feasibility_coverage']['marginal_coverage'][c]) for c in ('fglare', 'overheat_h', 'LCC')))
    _r("Joint constraint coverage (test)", lambda k: f2(_SR[k]['feasibility_coverage']['joint_coverage']))
    if all(_CT.values()):
        _r("Feasible share, independent test (n = 5,000)", lambda k: f"{100*_CT[k]['feasible_share']:.1f}%")
        _r("Classifier ROC-AUC: baseline / boundary-aware", lambda k: f"{f3(_CT[k]['original']['AUC'])} / {f3(_CT[k]['used_classifier']['AUC'])}")
        _r("PR-AUC: baseline / boundary-aware", lambda k: f"{f3(_CT[k]['original']['PR_AUC'])} / {f3(_CT[k]['used_classifier']['PR_AUC'])}")
        _r("Recall / precision: baseline", lambda k: f"{f2(_CT[k]['original']['recall'])} / {f2(_CT[k]['original']['precision'])}")
        _r("Recall / precision: boundary-aware (threshold)", lambda k: f"{f2(_CT[k]['used_classifier']['recall'])} / {f2(_CT[k]['used_classifier']['precision'])} ({f2(_CT[k]['used_classifier']['threshold'])})")
        _r("Violation rate: plain / UA screen", lambda k: f"{f3(_CT[k]['screens']['plain']['violation_rate'])} / {f3(_CT[k]['screens']['margins_and_classifier']['violation_rate'])}")
        _r("Feasible designs excluded by UA screen", lambda k: f"{100*_CT[k]['screens']['margins_and_classifier']['missed_feasible_rate']:.0f}%")
        _r("WLC penalty of the UA screen (best accepted vs best feasible)", lambda k: (pct(_CT[k]['screens']['margins_and_classifier']['WLC_penalty_of_screen_pct'], 2) + "%") if _CT[k]['screens']['margins_and_classifier']['WLC_penalty_of_screen_pct'] is not None else "none accepted")
    V["TAB_surr"] = "\n".join(_rows)
    for k in "HRX":
        s = _SR[k]; V[f"{k}_joint_cov"] = f2(s["feasibility_coverage"]["joint_coverage"])
        V[f"{k}_wlc_R2"] = f3(s["learners"]["WLC"]["test"]["R2"])
        if _CT[k]:
            t = _CT[k]; V[f"{k}_ct_feas"] = f"{100*t['feasible_share']:.1f}"; V[f"{k}_ct_nfeas"] = f"{t['n_feasible']:,}"
            for nm, key in (("o", "original"), ("r", "used_classifier")):
                V[f"{k}_ct_{nm}_auc"] = f3(t[key]["AUC"]); V[f"{k}_ct_{nm}_rec"] = f2(t[key]["recall"]); V[f"{k}_ct_{nm}_prec"] = f2(t[key]["precision"]); V[f"{k}_ct_{nm}_prauc"] = f3(t[key]["PR_AUC"])
            sc = t["screens"]; V[f"{k}_ct_viol_plain"] = pct(100 * sc["plain"]["violation_rate"]); V[f"{k}_ct_viol_ua"] = pct(100 * sc["margins_and_classifier"]["violation_rate"])
            V[f"{k}_ct_miss_ua"] = f0(100 * sc["margins_and_classifier"]["missed_feasible_rate"]); p = sc["margins_and_classifier"]["WLC_penalty_of_screen_pct"]
            V[f"{k}_ct_pen_ua"] = pct(p, 2) if p is not None else "–"
    V["cov_min"] = f2(min(min(_SR[k]['one_sided_coverage_test'][o] for o in ('WLC', 'LCC', 'fglare', 'overheat_h')) for k in "HRX"))
    V["cov_max"] = f2(max(max(_SR[k]['one_sided_coverage_test'][o] for o in ('WLC', 'LCC', 'fglare', 'overheat_h')) for k in "HRX"))
    V["joint_cov_range"] = f"{min(_SR[k]['feasibility_coverage']['joint_coverage'] for k in 'HRX'):.2f}–{max(_SR[k]['feasibility_coverage']['joint_coverage'] for k in 'HRX'):.2f}"

# ---- Xi'an recalibration (recal_xian_v3.py) ----
_xr = _J("xian", "recal_v3", "recal_results.json")
if _xr and len(_xr["variants"]) == 4:
    v = _xr["variants"]
    V["X_lomo_W0C0"] = f1(v["W0_C0"]["lomo"]["CVRMSE"]); V["X_lomo_W1C0"] = f1(v["W1_C0"]["lomo"]["CVRMSE"]); V["X_lomo_W0C1"] = f1(v["W0_C1"]["lomo"]["CVRMSE"]); V["X_lomo_W1C1"] = f1(v["W1_C1"]["lomo"]["CVRMSE"])
    V["X_lomo_nmbe"] = f1(v["W0_C0"]["lomo"]["NMBE"]); V["X_lomo_cov"] = f0(100 * v["W0_C0"]["lomo"]["coverage95"])
    V["X_h1h2"] = f1(v["W0_C0"]["JanJun_to_JulDec"]["CVRMSE"]); V["X_h2h1"] = f1(v["W0_C0"]["JulDec_to_JanJun"]["CVRMSE"])
    V["X_nh_h"] = f1(v["W0_C0"]["nonheating_to_heating"]["CVRMSE"]); V["X_nh_h_nmbe"] = f1(v["W0_C0"]["nonheating_to_heating"]["NMBE"])
    V["X_h_nh"] = f1(v["W0_C0"]["heating_to_nonheating"]["CVRMSE"])
    V["X_nh_h_range"] = f"{min(q['nonheating_to_heating']['CVRMSE'] for q in v.values()):.0f}–{max(q['nonheating_to_heating']['CVRMSE'] for q in v.values()):.0f}"
    _m = _np.array(_xr["measured"]); _p = _np.array(v["W0_C0"]["lomo_pred"]); _e = (_p - _m) ** 2
    V["X_dec_share"] = f0(100 * _e[11] / _e.sum()); V["X_lomo_nodec"] = f1(100 * _np.sqrt(_e[:11].mean()) / _m[:11].mean())
    V["X_valid_text"] = (f"The 2022 model met the ASHRAE targets when fitted to all twelve months, but its leave-one-month-out (LOMO) CV(RMSE) was {V['X_lomo_W0C0']}% "
        f"(NMBE {V['X_lomo_nmbe']}%). Bias-corrected irradiance gave {V['X_lomo_W1C0']}% and a temperature-dependent COP {V['X_lomo_W0C1']}%. "
        f"Temporal splits located the problem: calibrated on the non-heating months, the model predicted the heating months with CV(RMSE) {V['X_nh_h_range']}% and overestimated them by "
        f"{V['X_nh_h_nmbe']}%, so one year of whole-building electricity identifies the heating COP and infiltration only weakly. December alone contributed {V['X_dec_share']}% of the "
        f"squared LOMO error (CV(RMSE) {V['X_lomo_nodec']}% over the other months). The residual error was carried into the uncertainty analysis as model-form discrepancy.")

# ---- benchmarks B1-B3 (b1/b2/b3_results.json, stats_v3.json) ----
_ALG = ["NSGA-II", "GA", "DE", "PSO", "SA", "Random"]
_ST = {k: _J(c, "optimisation_v3", "stats_v3.json") for k, c in _C.items()}
_B1 = {k: _J(c, "optimisation_v3", "b1_results.json") for k, c in _C.items()}
_B3 = {k: _J(c, "optimisation_v3", "b3_results.json") for k, c in _C.items()}
def _b1row(k, a):
    s = _ST[k]["B1"]["summary"][a]; ci = s.get("median_ci95") or [None, None]
    hp = _ST[k]["B1"]["pairwise"].get(a, {}).get("holm_p") if a != "NSGA-II" else None
    return f"{f1(s['median'])} [{f1(ci[0])}, {f1(ci[1])}]" + ("" if a == "NSGA-II" else f"; {pv(hp)}") + ("" if s["feasible"] == s["n"] else f"; {s['feasible']}/{s['n']} feasible")
_rows = ["| Algorithm | Harare | Regensburg | Xi'an |", "|---|:-:|:-:|:-:|"]
_have = [k for k in "HRX" if _ST[k] and "B1" in _ST[k]]
for a in _ALG:
    _rows.append(f"| {a} | " + " | ".join(_b1row(k, a) if k in _have else "running" for k in "HRX") + " |")
def _one(k, nm):
    if k not in _have: return "running"
    s = _ST[k]["B1"]["summary"].get(nm)
    if not s or s.get("outcome") is None:
        rr = _B1[k]["UA"]["runs"].get(nm, [{}])[0]
        return "no feasible point" if rr.get("final_WLC") is None else f1(rr["final_WLC"])
    rr = _B1[k]["UA"]["runs"][nm][0]; tag = " (after repair)" if "repaired" in rr else ""
    return f1(s["outcome"]) + tag
for nm, lab in (("DIRECT", "DIRECT (single run)"), ("Gurobi_UA", "Gurobi, quadratic surface (single run)")):
    _rows.append(f"| {lab} | " + " | ".join(_one(k, nm) for k in "HRX") + " |")
def _plain(k):
    if k not in _have: return "running"
    s = _B1[k]["plain"]["summary"]["NSGA-II"]
    return f"{f1(s['final_WLC_mean'])} ± {f1(s['final_WLC_sd'])}; {s['feasible_after_resim']}/30 → {s['feasible_after_repair']}/30"
_rows.append("| NSGA-II, surrogate-mean constraints (mean ± SD; feasible after re-simulation → after repair) | " + " | ".join(_plain(k) for k in "HRX") + " |")
def _hv(k):
    if k not in _have or "B2" not in _ST[k]: return "running"
    m = _ST[k]["B2"]["HV"]["median"]; return f"{f3(m['NSGA-II'])} / {f3(max(v for a, v in m.items() if a != 'NSGA-II'))}"
_rows.append("| B2 hypervolume median: NSGA-II / best other | " + " | ".join(_hv(k) for k in "HRX") + " |")
_WL = {"W1": "B3 W1, net-energy objective", "W2": "B3 W2, WLC without structural mass", "W3": "B3 W3, WLC without GP correction", "W4": "B3 W4, full closed loop"}
for w in ("W1", "W2", "W3", "W4"):
    _rows.append(f"| {_WL[w]} (mean WLC; feasible of 30) | " + " | ".join((f"{f1(_B3[k]['summary'][w]['WLC_mean'])}; {_B3[k]['summary'][w]['feasible']}" if _B3[k] else "running") for k in "HRX") + " |")
V["TAB_bench"] = "\n".join(_rows)
for k in _have:
    s = _ST[k]["B1"]["summary"]; V[f"{k}_b1_nsga"] = f1(s["NSGA-II"]["median"])
    V[f"{k}_b1_range"] = f"{f1(min(s[a]['median'] for a in _ALG))}–{f1(max(s[a]['median'] for a in _ALG))}"
    p = _B1[k]["plain"]["summary"]["NSGA-II"]; ua = _B1[k]["UA"]["summary"]["NSGA-II"]
    V[f"{k}_plain_mean"] = f1(p["final_WLC_mean"]); V[f"{k}_plain_resim"] = str(p["feasible_after_resim"]); V[f"{k}_plain_rep"] = f1(p["repair_evals_mean"])
    V[f"{k}_ua_mean"] = f1(ua["final_WLC_mean"]); V[f"{k}_ua_cost"] = pct(abs(100 * (ua["final_WLC_mean"] / p["final_WLC_mean"] - 1)) if abs(ua["final_WLC_mean"] / p["final_WLC_mean"] - 1) < 5e-4 else 100 * (ua["final_WLC_mean"] / p["final_WLC_mean"] - 1))
    V[f"{k}_direct"] = _one(k, "DIRECT"); V[f"{k}_gurobi"] = _one(k, "Gurobi_UA").replace(" (after repair)", "")
    if "B2" in _ST[k]:
        hv = _ST[k]["B2"]["HV"]; V[f"{k}_hv_nsga"] = f3(hv["median"]["NSGA-II"])
        V[f"{k}_hv_other"] = f3(max(v for a, v in hv["median"].items() if a != "NSGA-II"))
        V[f"{k}_hv_holm_max"] = pv(max(q["holm_p"] for q in hv["pairwise"].values()))
for k in "HRX":
    if _B3[k]:
        s = _B3[k]["summary"]
        for w in ("W1", "W2", "W3", "W4"):
            V[f"{k}_b3_{w}"] = f1(s[w]["WLC_mean"]); V[f"{k}_b3_{w}_f"] = str(s[w]["feasible"])
        V[f"{k}_b3_w1_gap"] = pct(100 * (s["W1"]["WLC_mean"] / s["W4"]["WLC_mean"] - 1))
        V[f"{k}_b3_w2_gap"] = pct(100 * (s["W2"]["WLC_mean"] / s["W4"]["WLC_mean"] - 1))
        V[f"{k}_b3_w3_gap"] = pct(100 * (s["W3"]["WLC_mean"] / s["W4"]["WLC_mean"] - 1))

# ---- Regensburg benchmark sentences (computed from its outputs once available) ----
if "R" in _have:
    _sg = _ST["R"]["B1"]["summary"]; _g = _B1["R"]["UA"]["runs"]["Gurobi_UA"][0]; _nm = _sg["NSGA-II"]["median"]
    if _g.get("final_WLC") is None: V["R_gurobi_text"] = "In Regensburg the Gurobi incumbent could not be repaired to a feasible design."
    else:
        _gap = 100 * (_g["final_WLC"] / _nm - 1)
        V["R_gurobi_text"] = (f"In Regensburg it was feasible without repair but {abs(_gap):.1f}% {'worse' if _gap > 0 else 'better'} than the NSGA-II median; its response-surface WLC was {100 * (1 - _g['obj_rs'] / _g['phys']['WLC']):.0f}% below the re-simulated value." if _g.get("feasible")
                              else f"In Regensburg it needed repair and ended {abs(_gap):.1f}% {'above' if _gap > 0 else 'below'} the NSGA-II median.")
    _d = _sg.get("DIRECT", {}); _rk = _d.get("rank_among_NSGA_runs")
    V["R_direct_text"] = "" if _rk is None else (f", and in Regensburg ({_one('R', 'DIRECT')}) it was worse than every NSGA-II run" if _rk >= 1 else f", and in Regensburg ({_one('R', 'DIRECT')}) it was {'worse' if _rk > 0.5 else 'better'} than {100 * (_rk if _rk > 0.5 else 1 - _rk):.0f}% of the NSGA-II runs")
if _B3.get("R"):
    _s = _B3["R"]["summary"]
    V["R_b3_text"] = (f"In Regensburg all reduced workflows stayed feasible, at mean WLC " + ", ".join(f1(_s[w]["WLC_mean"]) for w in ("W1", "W2", "W3")) + f" against {f1(_s['W4']['WLC_mean'])} for W4."
                      if all(_s[w]["feasible"] == 30 for w in ("W1", "W2", "W3")) else
                      "In Regensburg W1–W3 had " + ", ".join(str(_s[w]["feasible"]) for w in ("W1", "W2", "W3")) + " feasible designs of 30.")

# ---- B4 control smoothness and Eq. (10) (b4_results.json, eq10_compare.json) ----
for k, c in _C.items():
    b4 = _J(c, "optimisation_v3", "b4_results.json"); e = _J(c, "optimisation_v3", "eq10_compare.json")
    if b4:
        t = b4["tests"]; p1 = t["physics_0.01"]; p10 = t["physics_0.1"]
        V[f"{k}_b4_L1red"] = f0(p1["L1_reduction_pct"]); V[f"{k}_b4_L10"] = f0(p1["mean_L1_0"]); V[f"{k}_b4_L1"] = f0(p1["mean_L1"])
        V[f"{k}_b4_ec0"] = f"{p1['mean_ec0']:,.0f}"; V[f"{k}_b4_ec"] = f"{p1['mean_ec']:,.0f}"; V[f"{k}_b4_pen"] = f2(p1["penalty_pct"]); V[f"{k}_b4_penmax"] = f2(p1["max_penalty_pct"])
        V[f"{k}_b4_feas"] = str(p1["feasible"]); V[f"{k}_b4_sat"] = "yes" if abs(t["physics_0.1"]["L1_reduction_pct"] - p1["L1_reduction_pct"]) < 0.5 else "no"
        V[f"{k}_b4_ecred"] = f0(100 * (1 - p1["mean_ec"] / p1["mean_ec0"]))
    if e:
        a = e["agreement"]; V[f"{k}_eq10_rho"] = f3(a["spearman"]); V[f"{k}_eq10_canc"] = pct(100 * a["cancelled_fraction_mean"]); V[f"{k}_eq10_canc95"] = pct(100 * a["cancelled_fraction_p95"])
        V[f"{k}_eq10_nfeas"] = str(e["n_feasible"]); sel = e.get("selection") or {}
        V[f"{k}_eq10_same"] = ("all" if sel and all(v.get("same_design") for v in sel.values()) else (f"{sum(v.get('same_design', False) for v in sel.values())} of {len(sel)}" if sel else "none (no feasible designs)"))
_rows = ["| | Harare | Regensburg | Xi'an |", "|---|:-:|:-:|:-:|"]
def _b4(k, fn):
    return fn(k) if f"{k}_b4_L1red" in V else "running"
for lab, fn in (("Mean L1, α = 0 → α = 1% (physics)", lambda k: f"{V[k+'_b4_L10']} → {V[k+'_b4_L1']} (−{V[k+'_b4_L1red']}%)"),
                ("EC state changes per year, α = 0 → 1%", lambda k: f"{V[k+'_b4_ec0']} → {V[k+'_b4_ec']}"),
                ("WLC penalty at α = 1%: mean (max) %", lambda k: f"{V[k+'_b4_pen']} ({V[k+'_b4_penmax']})"),
                ("Feasible incumbents (of 30)", lambda k: V[k + "_b4_feas"]),
                ("Spearman ρ, per-actuator vs aggregate L1 (1,200 designs)", lambda k: V.get(k + "_eq10_rho", "running")),
                ("Cancelled switching under aggregate form: mean (95th pct) %", lambda k: f"{V[k+'_eq10_canc']} ({V[k+'_eq10_canc95']})" if k + "_eq10_canc" in V else "running")):
    _rows.append(f"| {lab} | " + " | ".join(_b4(k, fn) for k in "HRX") + " |")
V["TAB_b4"] = "\n".join(_rows)

# ---- WLC by EN 15978 module, payback, service life (wlc_v3/wlc_results.json) ----
_WD = ["D0", "D0_ECL", "O1", "O2", "B1_best", "B4_a0"]
_WN = {"D0": "D0 as built", "D0_ECL": "D0 + EC + louvres", "O1": "O1 (free)", "O2": "O2 (EC + louvres)", "B1_best": "B1 best", "B4_a0": "B4 (α = 0)"}
_WL = {k: _J(c, "wlc_v3", "wlc_results.json") for k, c in _C.items()}
def _pb(d):
    p = [d[s]["payback_years"] for s in ("static", "moderate", "deep")]
    return "/".join("–" if q is None else str(q) for q in p)
_rows = ["| Case | Design | A1–A3 | A4–A5 | B4 | B6 | C3–C4 | D (reported, not netted) | WLC incremental | WLC whole building | Payback (a): static/moderate/deep |",
         "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|:-:|"]
for k in "HRX":
    if not _WL[k]: _rows.append(f"| {_CN[k]} | running | | | | | | | | | |"); continue
    for dn in _WD:
        if dn not in _WL[k]["designs"]: continue
        d = _WL[k]["designs"][dn]; m = d["moderate"]["modules"]
        _rows.append(f"| {_CN[k].replace('Xian', 'Xi’an')} | {_WN[dn]} | {f1(m['A1_A3'])} | {f1(m['A4'] + m['A5'])} | {f1(m['B4'])} | {f1(m['B6'])} | {f1(m['C3_C4'])} | {f1(m['D'])} | {f1(m['WLC_incremental'])} | {f1(m['WLC_whole'])} | {_pb(d)} |")
V["TAB_wlc"] = "\n".join(_rows)
for k in "HRX":
    if not _WL[k]: continue
    D = _WL[k]["designs"]; g = lambda dn, key="WLC_incremental": D[dn]["moderate"]["modules"][key]
    for dn in _WD:
        if dn in D:
            V[f"{k}_wlc_{dn}"] = f1(g(dn)); V[f"{k}_wlcw_{dn}"] = f1(g(dn, "WLC_whole")); V[f"{k}_pb_{dn}"] = _pb(D[dn])
            V[f"{k}_red_{dn}"] = f0(100 * (1 - g(dn) / g("D0"))); V[f"{k}_redw_{dn}"] = f0(100 * (1 - g(dn, "WLC_whole") / g("D0", "WLC_whole")))
            V[f"{k}_b6share_{dn}"] = f0(100 * g(dn, "B6") / g(dn))
    lp = D["O1"]["service_life_sensitivity_WLC"]["life_pv"]; V[f"{k}_life_pv"] = f"{f1(min(lp.values()))}–{f1(max(lp.values()))}"
    if "O2" in D:
        le = D["O2"]["service_life_sensitivity_WLC"]["life_ec"]; V[f"{k}_life_ec_O2"] = pct(100 * (max(le.values()) / min(le.values()) - 1))

# ---- Monte Carlo, Sobol and robust selection (uncertainty_v3) ----
_SNM = {"inf_mult": "infiltration", "gain_mult": "internal gains", "cop": "COP", "weather": "weather year", "grid": "grid pathway", "structure": "wind load",
        "F_ec_igu": "EC-glazing factor", "F_al_primary": "aluminium factor", "F_pv_std": "PV factor", "F_a4_frac": "transport share", "emb_mult": "embodied multiplier",
        "corr_err": "surrogate error", "irradiance": "irradiance", "geometry": "geometry", "model_form": "model form", "service_life": "service lives", "pv_yield": "PV yield",
        "vent_ach": "ventilation rate", "hr_eff": "heat recovery", "setback": "set-back", "dT_cool": "cooling set-point", "equip_w_m2": "equipment gains",
        "inf_ach": "infiltration", "cop_heat": "heating COP", "cop_cool": "cooling COP", "base_w_m2": "base load", "dhw_l_per_m2_day": "hot water"}
_MCD = ["D0_ECL", "O1", "O2", "B1_best", "B4_a0.05"]
_rows = ["| | Harare | Regensburg | Xi'an |", "|---|:-:|:-:|:-:|"]
_MC = {k: _J(c, "uncertainty_v3", "mc_results.json") for k, c in _C.items()}; _SB = {k: _J(c, "uncertainty_v3", "sobol_results.json") for k, c in _C.items()}
def _mc(k, fn):
    try: return fn(k)
    except Exception: return "running"
for dn in _MCD:
    _rows.append(f"| P(WLC < D0), {_WN.get(dn, 'B4 (α = 5%)')} | " + " | ".join(_mc(k, lambda k: f3(_MC[k]["vs_D0"][dn]["prob_lower_WLC"])) for k in "HRX") + " |")
_rows.append("| Mean WLC reduction of B1 best vs D0 (5th–95th pct) % | " + " | ".join(_mc(k, lambda k: f"{f1(_MC[k]['vs_D0']['B1_best']['red_mean_pct'])} ({f1(_MC[k]['vs_D0']['B1_best']['red_p5'])} to {f1(_MC[k]['vs_D0']['B1_best']['red_p95'])})") for k in "HRX") + " |")
_rows.append("| Robust choice: max P(best) / min mean regret / minimax regret | " + " | ".join(_mc(k, lambda k: " / ".join(_MC[k]["robust_choice"][q].replace("_best", "").replace("B1", "B1 best") for q in ("max_p_best", "min_mean_regret", "minimax_scenario_regret"))) for k in "HRX") + " |")
def _top1(k):
    st = _SB[k]["reduction_pct"]["ST"]; nm = _SB[k]["names"]; i = int(_np.argmax(st))
    return f"{_SNM.get(nm[i], nm[i])} ({st[i]:.2f})"
def _top(k, n=3):
    st = _SB[k]["reduction_pct"]["ST"]; nm = _SB[k]["names"]; o = _np.argsort(st)[::-1][:n]
    return "; ".join(f"{_SNM.get(nm[i], nm[i])} {st[i]:.2f}" for i in o)
_rows.append("| Largest total Sobol indices of the O1 reduction | " + " | ".join(_mc(k, _top) for k in "HRX") + " |")
V["TAB_mc"] = "\n".join(_rows)
for k in "HRX":
    if _MC[k]:
        for dn in _MCD:
            if dn in _MC[k]["vs_D0"]: V[f"{k}_p_{dn}"] = f3(_MC[k]["vs_D0"][dn]["prob_lower_WLC"])
        V[f"{k}_mc_top"] = _mc(k, _top); V[f"{k}_mc_N"] = f"{_MC[k]['N']:,}"
        V[f"{k}_pbest_B1"] = f2(_MC[k]["robust"]["B1_best"]["p_best"]) if "B1_best" in _MC[k]["robust"] else "–"

# ---- Radiance with explicit EC states (radiance_v3_results.json) ----
_RD = {k: _J(c, "radiance_v3", "radiance_v3_results.json") for k, c in _C.items()}
_RDD = [("D0", "D0 as built"), ("D0_ECL", "D0 + EC + louvres"), ("O1", "O1"), ("O2", "O2"), ("B4_a0", "B4 (α = 0)"), ("B4_a0.05", "B4 (α = 5%)")]
_rows = ["| Design | Harare | Regensburg | Xi'an |", "|---|:-:|:-:|:-:|"]
def _rad(k, dn):
    if not _RD[k] or dn not in _RD[k]: return "running"
    m = _RD[k][dn]["mean_over_zones"]
    return f"{f2(m['explicit_UDI'])}; {f2(m['explicit_sDA300_50'])} / {f2(m['scaled_sDA300_50'])}; {f3(m['explicit_fglare_DGPs040'])}"
for dn, lab in _RDD: _rows.append(f"| {lab} | " + " | ".join(_rad(k, dn) for k in "HRX") + " |")
V["TAB_rad"] = "\n".join(_rows)
for k in "HRX":
    if not _RD[k]: continue
    for dn, _ in _RDD:
        if dn in _RD[k]:
            m = _RD[k][dn]["mean_over_zones"]; t = dn.replace(".", "")
            V[f"{k}_rad_{t}_udi"] = f2(m["explicit_UDI"]); V[f"{k}_rad_{t}_sda"] = f2(m["explicit_sDA300_50"]); V[f"{k}_rad_{t}_sdas"] = f2(m["scaled_sDA300_50"]); V[f"{k}_rad_{t}_gl"] = f3(m["explicit_fglare_DGPs040"])

# ---- support-frame mass and carbon share; timing; modelled floor area ----
_sh = []; _sho = []
for k, c in _C.items():
    fd = _J(c, "optimisation_v3", "final_designs.json"); wl = _WL.get(k)
    if not fd: continue
    r = lambda d: fd[d].get("r", fd[d])
    ad = [d for d in ("O2", "B4_a0", "D0_ECL") if d in fd and r(d)["frame_kg"] > 0]
    if ad: V[f"{k}_frame_kg"] = f"{max(r(d)['frame_kg'] for d in ad):,.0f}"
    if wl:
        for d in ad:
            m = wl["designs"][d]["moderate"]["modules"]; emb = m["WLC_incremental"] - m["B6"]
            if emb > 0:
                _sh.append(100 * (r(d)["WLC"] - r(d)["WLC_nostruct"]) / emb)
                if d != "D0_ECL": _sho.append(_sh[-1])
if _sh: V["frame_share_range"] = f"{min(_sh):.0f}–{max(_sh):.0f}"
if _sho: V["frame_share_opt"] = f"{min(_sho):.1f}–{max(_sho):.1f}"
for k, c in _C.items():
    m = _J(c, "optimisation_v3", "dataset_meta.json")
    if m: V[f"t_eval_{k}"] = f2(m["t_per_eval_s"])
    lr = _J(c, "correction_v2", "learn_results.json")
    if lr and k != "H": V[f"t_ep_{k}"] = f0(lr["timing"]["t_eplus_mean"])
_bim = _J("regensburg", "bim_v2", "bim_v2_results.json")
if _bim: V["R_gfa"] = f"{_bim['D0']['takeoff']['GFA_ifc']:,.0f}"

# ---- Regensburg-specific benchmark sentences (computed) ----
if "R" in _have:
    s = _ST["R"]["B1"]; pw = s["pairwise"]; sig = [a for a in _ALG[1:] if pw[a]["holm_p"] < 0.05]
    rng_ = max(s["summary"][a]["median"] for a in _ALG[:-1]) - min(s["summary"][a]["median"] for a in _ALG[:-1])
    g = _B1["R"]["UA"]["runs"]["Gurobi_UA"][0]; gw = g.get("final_WLC")
    _nm0 = s["summary"]["NSGA-II"]["median"]; _mx = max(abs(s["summary"][a]["median"] / _nm0 - 1) for a in _ALG) * 100
    V["R_b1_text"] = (f"In Regensburg the medians spanned {f1(min(s['summary'][a]['median'] for a in _ALG))}–{f1(max(s['summary'][a]['median'] for a in _ALG))}, and "
                      + (f"only {' and '.join(sig)} differed from NSGA-II." if sig else "none differed from NSGA-II."))
    V["R_gurobi_note"] = f1(gw) if gw else "–"
if "R" in _have:
    V["R_gurobi_gap"] = f1(100 * (_ST["R"]["B1"]["summary"]["Gurobi_UA"]["outcome"] / _ST["R"]["B1"]["summary"]["NSGA-II"]["median"] - 1))
_hvp = [max(q["holm_p"] for q in _ST[k]["B2"]["HV"]["pairwise"].values()) for k in "HRX" if _ST[k] and "B2" in _ST[k]]
if len(_hvp) == 3: V["hv_holm_max"] = pv(max(_hvp)).replace("< ", "")

# ---- Regensburg model-form discrepancy used in the Monte Carlo (same rule as mc_v3.MF_SD) ----
try:
    _rr = _J("regensburg", "recal_v3", "recal_results.json")["bayes"]["S5_changeover_partcool_cop"]["pred"]["2018"]["gof"]
    _ss = _J("regensburg", "recal_v3", "diagnostics.json")["resolution"]["S5_changeover_partcool_cop"]["season"]
    V["R_mf_h"] = f1(max(abs(_rr["heat"]["NMBE"]), _ss["heat_CV"])); V["R_mf_c"] = f1(max(abs(_rr["cool"]["NMBE"]), _ss["cool_CV"]))
except Exception as e:
    pass

# ---- computed result sentences for Xi'an/Regensburg uncertainty, Regensburg WLC/B4/daylight, conclusions ----
_NAME = {"H": "Harare", "R": "Regensburg", "X": "Xi'an"}
def _mc_text(k):
    m = _MC.get(k)
    if not m: return None
    v = m["vs_D0"]; rc = m["robust_choice"]; dp = m["stratified"]["scen"]["deep"]
    rob = sorted(set(rc.values())); rob = " and ".join(r.replace("_best", " best").replace("_a0.05", "") for r in rob)
    deep = [d for d in ("B1_best", "O1") if d in dp and dp[d] >= dp["D0"]]
    t = (f"In {_NAME[k]} the probabilities were {f3(v['B1_best']['prob_lower_WLC'])} (B1 best), {f3(v['O1']['prob_lower_WLC'])} (O1), "
         f"{f3(v['O2']['prob_lower_WLC'])} (O2) and {f3(v['D0_ECL']['prob_lower_WLC'])} (D0_ECL), the robust choice was {rob}, and the largest total Sobol index of the O1 reduction was that of {_top1(k)}.")
    if deep: t += f" Under deep decarbonisation the mean WLC of {' and '.join(d.replace('_best', ' best') for d in deep)} exceeded or matched that of D0."
    return t
for _k in "XR":
    _t = _mc_text(_k)
    if _t: V[f"{_k}_mc_text"] = _t
if _MC.get("X"):
    V["X_disc_mc"] = (f"In Xi'an the optimised designs beat the as-built block in {f3(_MC['X']['vs_D0']['B1_best']['prob_lower_WLC'])} (B1 best) and {f3(_MC['X']['vs_D0']['O1']['prob_lower_WLC'])} (O1) "
                      f"of the samples, and the largest share of the variance of the saving came from {_top('X', 1).rsplit(' ', 1)[0]}.")
if _MC.get("R"):
    V["R_disc_mc"] = (f"In Regensburg, where the calibrated model is reliable only at seasonal resolution, the best B1 design beat D0 in {f3(_MC['R']['vs_D0']['B1_best']['prob_lower_WLC'])} of the samples, "
                        f"and the largest share of the variance of the saving came from {_top('R', 1).rsplit(' ', 1)[0]}.")
_WLR = _WL.get("R")
if _WLR:
    _m = lambda d, sc="moderate": _WLR["designs"][d][sc]["modules"]
    try:
        _r = 100 * (1 - _m("B1_best")["WLC_incremental"] / _m("D0")["WLC_incremental"]); _rw = 100 * (1 - _m("B1_best")["WLC_whole"] / _m("D0")["WLC_whole"])
        V["R_wlc_text"] = f"In Regensburg it {'lowered' if _r > 0 else 'raised'} the incremental WLC by {pct(abs(_r))}% ({pct(abs(_rw))}% of the whole-building WLC), with B6 making up {V.get('R_b6share_B1_best', '–')}% of its incremental WLC."
    except Exception: pass
_b4R = _J("regensburg", "optimisation_v3", "b4_results.json")
if _b4R:
    _L = [q["L1"] for r_ in _b4R["runs"] for q in r_["front"]]
    if abs(float(_b4R["tests"]["physics_0.01"]["L1_reduction_pct"])) < 0.5 and max(_L) - min(_L) < 0.5:
        V["R_b4_text"] = (f"In Regensburg every point of all 30 fronts had the same L1 ({min(_L):.1f}): the WLC-optimal thresholds already lay at the bounds where switching is lowest, so no tolerance reduced it.")
    else:
        V["R_b4_text"] = (f"In Regensburg L1 fell by {V['R_b4_L1red']}% and EC state changes by {V['R_b4_ecred']}% at a mean penalty of {V['R_b4_pen']}%.")
_eqR = _J("regensburg", "optimisation_v3", "eq10_compare.json")
V["R_eq10_rho_text"] = f", Regensburg {V['R_eq10_rho']}" if _eqR and "R_eq10_rho" in V else ""
if "R_rad_D0_udi" in V:
    V["RX_rad_text"] = (f"In Regensburg O1 raised UDI from {V['R_rad_D0_udi']} to {V.get('R_rad_O1_udi', '–')} and cut the glare share from {V['R_rad_D0_gl']} to {V.get('R_rad_O1_gl', '–')}.")
_reds = [float(V[f"{k}_red_B1_best"].replace("−", "-")) for k in "HRX" if f"{k}_red_B1_best" in V and V[f"{k}_red_B1_best"] not in ("–", "running")]
if len(_reds) == 3:
    V["concl_red_range"] = f"{min(_reds):.0f}–{max(_reds):.0f}"; V["hl_red_range"] = V["concl_red_range"]
_l1 = [float(V[f"{k}_b4_L1red"]) for k in "HRX" if f"{k}_b4_L1red" in V]
if len(_l1) == 3: V["concl_L1_range"] = f"{min(_l1):.0f}–{max(_l1):.0f}"
if all(_MC.get(k) for k in "HRX"):
    _rb = {k: set(_MC[k]["robust_choice"].values()) for k in "HRX"}
    _pb = [_MC[k]["vs_D0"]["B1_best"]["prob_lower_WLC"] for k in "HRX"]
    V["concl_robust"] = (f"The best design beat the as-found building in {min(_pb):.2f}–{max(_pb):.2f} of 10,000 joint samples of calibration, weather, data, service life and grid uncertainty"
                         + ("; it was also the robust choice in every building." if all(_rb[k] == {"B1_best"} for k in "HRX") else "; the robust choice differed between buildings (Table 9)."))

# ---- Regensburg payback sentence for the discussion; Eq. (10) ranges ----
def _pbtxt(v):
    a = v.split("/"); lab = ("static", "moderate", "deep"); ok = [(l, x) for l, x in zip(lab, a) if x not in ("–", "")]
    if not ok: return "never paid back"
    if len(ok) == 1: return f"paid back only under a {ok[0][0]} grid ({ok[0][1]} years)"
    return "paid back after " + " and ".join(f"{x} years ({l})" for l, x in ok) + ("" if len(ok) == 3 else ", and never under deep decarbonisation")
if "R_pb_O2" in V and "R_pb_B4_a0" in V:
    V["R_disc_text"] = f"In Regensburg, O2 {_pbtxt(V['R_pb_O2'])} and B4 {_pbtxt(V['R_pb_B4_a0'])}."
_c = [float(V[f"{k}_eq10_canc"]) for k in "HRX" if f"{k}_eq10_canc" in V]; _c95 = [float(V[f"{k}_eq10_canc95"]) for k in "HRX" if f"{k}_eq10_canc95" in V]
if len(_c) == 3: V["eq10_canc_range"] = f"{min(_c):.0f}–{max(_c):.0f}"; V["eq10_canc95_max"] = f"{max(_c95):.0f}"

if _ST.get("R") and "B2" in _ST["R"]:
    _h = _ST["R"]["B2"]["HV"]; V["R_hv_min"] = f3(min(_h["median"].values())); V["R_hv_max"] = f3(max(_h["median"].values())); V["R_hv_pmin"] = f2(min(q["holm_p"] for q in _h["pairwise"].values()))
if "st_bench_err" in V and float(V["st_bench_err"]) < 1e-13: V["st_bench_err"] = "10⁻¹³"

if _SB.get("H"): V["H_mc_top1"] = _top("H", 1).rsplit(" ", 1)[1]

# ------------------------------------------------------------------ v4 additions (empirical tests, anchors, efficiency)
_R4 = _J("regensburg", "recal_v3", "recal_v4.json")
_PV = _J("pv_validation_v4", "pv_validation.json")
_AN = _J("structure_v3", "anchor_v4.json")
_EF = _J("efficiency_v4.json")
_L4 = _R4["loyo"]
_vals = [_L4[k][c][v][q]["CVRMSE"] for k in _L4 for c, v in (("2017", "2018"), ("2018", "2017")) for q in ("heat", "cool")]
V["R4_cv_min"] = f0(min(_vals)); V["R4_n_struct"] = str(len(_L4))
_s5r = _L4["S5_changeover_partcool_cop"]["2018"]["2017"]
V["R4_rev_hcv"] = f0(_s5r["heat"]["CVRMSE"]); V["R4_rev_ccv"] = f0(_s5r["cool"]["CVRMSE"])
_sh = _R4["shift"]
V["R4_sh15_h18"] = f0(_sh["2018"]["15"]["heat"]["CVRMSE"]); V["R4_sh15_c18"] = f0(_sh["2018"]["15"]["cool"]["CVRMSE"])
V["R4_sh15_h17"] = f0(_sh["2017"]["15"]["heat"]["CVRMSE"]); V["R4_sh15_c17"] = f0(_sh["2017"]["15"]["cool"]["CVRMSE"])
_a = _PV["system50"]
V["PV_g_nmbe"] = pct(_a["A4_ac_monthly_common_hours"]["NMBE"]); V["PV_g_cv"] = pct(_a["A4_ac_monthly_common_hours"]["CVRMSE"])
V["PV_g_dcv"] = pct(_a["A4_ac_daily"]["CVRMSE"], 0); V["PV_g_poa"] = pct(_a["A3_poa_hourly"]["NMBE"]); V["PV_g_dc"] = pct(_a["A2_dc_model_15min"]["NMBE"])
V["PV_g_tK"] = pct(_a["A1_temperature"]["mean_error_K"]); V["PV_g_days"] = str(_a["n_days"])
_b = _PV["system11227"]["albedo_0.25_as_in_LCBF"]
V["PV_v_nmbe"] = pct(_b["monthly"]["NMBE"]); V["PV_v_cv"] = pct(_b["monthly"]["CVRMSE"], 0); V["PV_v_n"] = str(_b["monthly"]["n"])
V["PV_v_sf_nmbe"] = pct(_b["monthly_snowfree_Apr_Sep"]["NMBE"]); V["PV_v_sf_cv"] = pct(_b["monthly_snowfree_Apr_Sep"]["CVRMSE"], 0)
V["PV_v_ann"] = pct(100 * (_b["annual_ratio"] - 1))
_ac = _AN["cases"]
V["AN_R_util"] = f2(_ac["Regensburg"]["default_M10_hef60_single"]["governing"]); V["AN_X_util0"] = f2(_ac["Xian"]["default_M10_hef60_single"]["governing"])
_sx = _ac["Xian"]["selected"]; V["AN_X_sel"] = f"M{_sx['d']}, h~ef~ = {_sx['hef']} mm"; V["AN_X_util"] = f2(_sx["governing"])
V["AN_H_NRk"] = f1(_ac["Harare"]["required_NRk_kN"])
V["EF_speed_range"] = f"{min(_EF[c]['speedup_rc_vs_eplus'] for c in ('harare','regensburg','xian')):.0f}–{max(_EF[c]['speedup_rc_vs_eplus'] for c in ('harare','regensburg','xian')):.0f}"
V["EF_eplus_range"] = f"{min(_EF[c]['t_eplus_s'] for c in ('harare','regensburg','xian')):.1f}–{max(_EF[c]['t_eplus_s'] for c in ('harare','regensburg','xian')):.1f}"
_su = [sum(v for v in _EF[c]["surrogate_s_per_design"].values() if isinstance(v, float)) for c in ("harare", "regensburg", "xian")]
V["EF_surr_us"] = f"{min(_su)*1e6:.0f}–{max(_su)*1e6:.0f}"
V["EF_b1_days"] = f"{min(_EF[c]['b1_equivalent_eplus_days'] for c in ('harare','regensburg','xian')):.0f}–{max(_EF[c]['b1_equivalent_eplus_days'] for c in ('harare','regensburg','xian')):,.0f}"
V["EF_ifc_t"] = f"{min(r['t_import_s'] for r in _EF['ifc_models']):.1f}–{max(r['t_import_s'] for r in _EF['ifc_models']):.1f}"
V["EF_ifc_ent"] = f"{min(r['entities'] for r in _EF['ifc_models']):,}–{max(r['entities'] for r in _EF['ifc_models']):,}"

# ---- final revision: vertical PV extended period and measured PV error model; Xi'an additional temporal tests ----
_PU = _J("pv_validation_v4", "pv_uncertainty_v5.json")
if _PU:
    V["PV_v_nmbe"] = pct(_PU["monthly"]["NMBE"]); V["PV_v_cv"] = pct(_PU["monthly"]["CVRMSE"], 0); V["PV_v_n"] = str(_PU["n_months"])
    V["PV_v_sf_nmbe"] = pct(_PU["monthly_snowfree_Apr_Sep"]["NMBE"]); V["PV_v_sf_cv"] = pct(_PU["monthly_snowfree_Apr_Sep"]["CVRMSE"], 0)
    V["PV_v_boot"] = f"{pct(_PU['nmbe_bootstrap_95'][0])} to {pct(_PU['nmbe_bootstrap_95'][1])}"
    V["PV_v_nwin"] = str(_PU["n_windows"]); V["PV_v_win"] = f"{_PU['window_ratio_min']:.2f}–{_PU['window_ratio_max']:.2f}"
    _rm = _PU["ratio_meas_sim_by_month"]; V["PV_v_dec"] = f"{_rm['12']:.2f}"; V["PV_v_may"] = f"{_rm['5']:.2f}"
    V["PV_mc_sd"] = f"{100 * _PU['mc_pv_yield_multiplier']['sd']:.1f}"
_X5 = _J("xian", "recal_v3", "recal_v5_temporal.json")
if _X5:
    _q = _X5["W0_C0"]
    V["X5_los_cv"] = f1(_q["leave_one_season_out"]["CVRMSE"]); V["X5_los_nmbe"] = f1(_q["leave_one_season_out"]["NMBE"])
    V["X5_hb_cv"] = f1(_q["hblock_1"]["CVRMSE"]); V["X5_hb_nmbe"] = f1(_q["hblock_1"]["NMBE"]); V["X5_hb_cov"] = f0(100 * _q["hblock_1"]["coverage95"])
    V["X5_fw_cv"] = f1(_q["forward_one_step"]["CVRMSE"]); V["X5_fw_nmbe"] = f1(_q["forward_one_step"]["NMBE"])
    _vv = [v for k, v in _X5.items() if isinstance(v, dict) and "hblock_1" in v]
    V["X5_any_pass"] = "none" if not any(abs(v[t]["NMBE"]) <= 5 and v[t]["CVRMSE"] <= 15 for v in _vv for t in ("leave_one_season_out", "hblock_1", "forward_one_step")) else "some"

# ---- r3: further measurement-boundary structures S7 (weather-dependent COP) and S8 (thermal + distribution/standby) ----
_B6 = _J("regensburg", "recal_v3", "recal_v6_boundary.json")
if _B6:
    _oos = {k: [(_B6[k][c][str(_B6[k][c]["validation_year"])]) for c in ("cal2017", "cal2018")] for k in ("S7_H2_weather_COP", "S8_H1_distribution_standby")}
    _hh = [g["heat"]["CVRMSE"] for v in _oos.values() for g in v]; _cc = [g["cool"]["CVRMSE"] for v in _oos.values() for g in v]
    V["R6_h_range"] = f"{min(_hh):.0f}–{max(_hh):.0f}"; V["R6_c_range"] = f"{min(_cc):.0f}–{max(_cc):.0f}"
    V["R6_cv_min_all"] = f0(min(min(_vals), min(_hh + _cc)))
    V["R6_any_ashrae"] = any(g["ashrae_heat"] or g["ashrae_cool"] for v in _oos.values() for g in v)

# ---- r4: façade irradiance vs measured vertical irradiation (Burgos, facade_irradiance_v7.py) ----
_FI = _J("facade_irradiance_v7", "facade_irradiance_v7.json")
if _FI:
    _B = _FI["B_measuredGD_transposition"]; _A = _FI["A_power_haydavies"]; _P = ("SOUTH", "EAST", "WEST", "NORTH")
    V["F7_n"] = f"{_FI['n_days_qc']:,}"
    V["F7_B_nmbe_sew"] = f"{min(_B[p]['haydavies']['daily']['NMBE'] for p in _P[:3]):.1f} to {max(_B[p]['haydavies']['daily']['NMBE'] for p in _P[:3]):+.1f}".replace("-", "−")
    V["F7_B_nmbe_n"] = f1(_B["NORTH"]["haydavies"]["daily"]["NMBE"])
    V["F7_B_cv_s"] = f0(_B["SOUTH"]["haydavies"]["daily"]["CVRMSE"])
    V["F7_B_cv_ew"] = f"{min(_B[p]['haydavies']['daily']['CVRMSE'] for p in ('EAST','WEST')):.0f}–{max(_B[p]['haydavies']['daily']['CVRMSE'] for p in ('EAST','WEST')):.0f}"
    V["F7_B_perez_n"] = f1(_B["NORTH"]["perez"]["daily"]["NMBE"])
    V["F7_A_m_nmbe"] = f"{min(_A[p]['monthly']['NMBE'] for p in _P):.1f} to {max(_A[p]['monthly']['NMBE'] for p in _P):+.1f}".replace("-", "−")
    V["F7_A_m_cv"] = f"{min(_A[p]['monthly']['CVRMSE'] for p in _P):.0f}–{max(_A[p]['monthly']['CVRMSE'] for p in _P):.0f}"
    V["F7_A_d_cv"] = f"{min(_A[p]['daily']['CVRMSE'] for p in _P):.0f}–{max(_A[p]['daily']['CVRMSE'] for p in _P):.0f}"
    V["F7_A_s_nmbe"] = f1(_A["SOUTH"]["monthly"]["NMBE"])
    V["F7_powerG_cv"] = f0(_FI["C_power_G"]["daily"]["CVRMSE"]); V["F7_powerG_nmbe"] = f1(_FI["C_power_G"]["daily"]["NMBE"])

# ---- r4: orientation of the thermal-model rectangle (ifc_interop_v3.py r3 fix) ----
_old = _J("ifc_interop_v3", "superseded_r3_unrotated", "report.json")
if _old and _ifc:
    _o = {r["model"]: r for r in _old}
    V["ifc_or_dup_old"] = f0(100 * max(abs(v) for v in _o["Ifc2x3_Duplex_Architecture"]["abstraction_loss"]["wall_area_rel"].values()))
    _n = {r["model"]: r for r in _ifc}
    V["ifc_or_dup_new"] = f0(100 * max(abs(v) for v in _n["Ifc2x3_Duplex_Architecture"]["abstraction_loss"]["wall_area_rel"].values()))
    V["ifc_rev_angle"] = f0(_n["Ifc4_Revit_ARC"]["import_summary"]["rect_theta_deg"] % 90)
    V["ifc_rev_minrect"] = f0(_n["Ifc4_Revit_ARC"]["import_summary"].get("minrect_theta_deg", float("nan")) % 90)
    V["ifc_tot_wall_range"] = f"{min(-100 * r['abstraction_loss']['total_wall_rel'] for r in _ifc):.0f}–{max(-100 * r['abstraction_loss']['total_wall_rel'] for r in _ifc):.0f}"
    V["ifc_n_fins"] = str(sum(r["n_new_elements"] for r in _ifc))
if _FI:
    V["F7_nm"] = str(_FI["A_power_haydavies"]["SOUTH"]["n_months"])
    V["F7_Bm_nmbe_sew"] = f"{min(_B[p]['haydavies']['monthly']['NMBE'] for p in _P[:3]):.1f} to {max(_B[p]['haydavies']['monthly']['NMBE'] for p in _P[:3]):+.1f}".replace("-", "−")
    V["F7_Bm_cv_sew"] = f"{min(_B[p]['haydavies']['monthly']['CVRMSE'] for p in _P[:3]):.1f}–{max(_B[p]['haydavies']['monthly']['CVRMSE'] for p in _P[:3]):.1f}"
    V["F7_Bm_n"] = f"{_B['NORTH']['haydavies']['monthly']['NMBE']:.1f}".replace("-", "−")
    V["F7_A_ew"] = f"{min(_A[p]['monthly']['NMBE'] for p in ('EAST','WEST')):.1f} to {max(_A[p]['monthly']['NMBE'] for p in ('EAST','WEST')):+.1f}".replace("-", "−")
    V["F7_A_n"] = f1(_A["NORTH"]["monthly"]["NMBE"])
