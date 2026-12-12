import os as _os; LCBF_ROOT = _os.environ.get("LCBF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
"""Consolidated three-case comparison table. Harare = published values of the original manuscript (P*), not re-run."""
import json, numpy as np, pandas as pd, sys
sys.path.insert(0, LCBF_ROOT + "/scripts")
from lcbf_mc import structure as S
O = LCBF_ROOT + "/outputs"; J = lambda p: json.load(open(f"{O}/{p}"))
rows = []
def row(group, ind, h, r, x, note=""): rows.append(dict(group=group, indicator=ind, Harare=h, Regensburg=r, Xian=x, note=note))
f1 = lambda v: f"{v:,.1f}"; f0 = lambda v: f"{v:,.0f}"; pc = lambda v: f"{v:.1f}%"
C = {}
for c in ("regensburg", "xian"):
    d = dict(moo=J(f"{c}/optimisation/moo_results.json"), b1=J(f"{c}/optimisation/b1_results.json"), b4=J(f"{c}/optimisation/b4_results_ec.json"),
             sur=J(f"{c}/optimisation/surrogate_results.json"), meta=J(f"{c}/optimisation/dataset_meta.json"), cor=J(f"{c}/correction/correction_results.json"),
             mc=J(f"{c}/post/mc_uncertainty.json")["summary"], ev=J(f"{c}/post/eplus_verification.json"), ew=J(f"{c}/post/eplus_wlc_check.json"),
             ifc=J(f"{c}/post/ifc_roundtrip.json"), cm=J(f"{c}/optimisation/b1_constraint_margins.json"), ctrl=J(f"{c}/post/control_diagnostic.json"),
             rel=pd.read_csv(f"{O}/{c}/post/reliability_sweep.csv"), cal=J(f"{c}/calibration/calibration_results.json"))
    C[c] = d
R, X = C["regensburg"], C["xian"]
rc = R["cal"]["summary"][R["cal"]["selected_hypothesis"]]["results"]
row("Case", "Building type", "single-storey 3-bedroom dwelling (design drawings)", "3-storey office (existing; Tausendpfund)", "6-storey brick-concrete residential (existing)")
row("Case", "Climate (Köppen)", "Cwb, 17.8° S", "Cfb/Dfb, 49.0° N", "Cwa/BSk, 34.3° N")
row("Case", "Floor area modelled (m²)", "72.5", "1,190.7 (published 1,200)", "1,692.0")
row("Case", "Geometry evidence", "figured drawings", "RECONSTRUCTED (no drawings)", "RECONSTRUCTED (no drawings)")
row("Case", "Thermal zones", "1 (7 blocks)", "15 (core + 4 perimeter × 3)", "24 (4 × 6)")
row("Case", "Façade structural system", "Al posts/rails on masonry", "Al posts/rails on RC frame (assumed)", "Al posts/rails on brick-concrete (assumed)")
row("Case", "Design weather", "synthesised from 1991–2020 normals", "TMYx 2011–2025 (Oberhub)", "CSWD typical year")
row("Case", "Carbon scope", "whole building (new design)", "retrofit: added components + operation", "retrofit: added components + operation", "Harare WLC not comparable in absolute terms")
row("Validation", "Measured data", "none", "monthly heating/cooling electricity 2017–18", "monthly electricity 2022")
g = rc["cal_2018"]
row("Validation", "Heating: NMBE / CV(RMSE) / R² (unseen year)", "–", f"{g['gof_heat']['NMBE']:+.1f}% / {g['gof_heat']['CVRMSE']:.1f}% / {g['gof_heat']['R2']:.2f}", "–", "Regensburg 2018 not used in calibration")
row("Validation", "Cooling: NMBE / CV(RMSE) / R² (unseen year)", "–", f"{g['gof_cool']['NMBE']:+.1f}% / {g['gof_cool']['CVRMSE']:.1f}% / {g['gof_cool']['R2']:.2f}", "–")
gx, gl = X["cal"]["calibrated_all_months"]["gof"], X["cal"]["loo_cv"]["gof"]
row("Validation", "Electricity: NMBE / CV(RMSE) / R² (calibrated; LOO)", "–", "–", f"{gx['NMBE']:+.1f}% / {gx['CVRMSE']:.1f}% / {gx['R2']:.2f}; LOO {gl['NMBE']:+.1f}% / {gl['CVRMSE']:.1f}% / {gl['R2']:.2f}")
row("Validation", "ASHRAE Guideline 14 monthly criteria (±5% NMBE, 15% CV)", "n/a", "not met (cooling CV)", "met (calibrated and LOO)")
for c, nm in ((R, "Regensburg"), (X, "Xian")): pass
cr = lambda d, q: d["cor"]["holdout"][q]["corrected"]
row("Surrogate & correction", "Corrected model vs EnergyPlus, unseen designs: CV(RMSE) heat / cool", "0.31% (heat+cool)", f"{cr(R,'heat')['CVRMSE']:.2f}% / {cr(R,'cool')['CVRMSE']:.2f}%", f"{cr(X,'heat')['CVRMSE']:.2f}% / {cr(X,'cool')['CVRMSE']:.2f}%")
row("Surrogate & correction", "Uncorrected 5R1C NMBE heat / cool", "+40.6% (heat+cool)", f"{R['cor']['holdout']['heat']['rc']['NMBE']:+.1f}% / {R['cor']['holdout']['cool']['rc']['NMBE']:+.1f}%", f"{X['cor']['holdout']['heat']['rc']['NMBE']:+.1f}% / {X['cor']['holdout']['cool']['rc']['NMBE']:+.1f}%")
def ewmax(d): return max(abs(v["diff_pct"]) for k, v in d["ew"].items() if isinstance(v, dict) and "diff_pct" in v)
row("Surrogate & correction", "Max WLC difference, model vs EnergyPlus loads (5 reported designs)", "–", pc(ewmax(R)), pc(ewmax(X)))
row("Surrogate & correction", "WLC surrogate hold-out R² (GBT / GBT+prior)", "0.956 (GBT); 0.991 (GP)", f"{R['sur']['holdout']['WLC']['GBT']['R2']:.3f} / {R['sur']['holdout']['WLC']['GBT+prior']['R2']:.3f}", f"{X['sur']['holdout']['WLC']['GBT']['R2']:.3f} / {X['sur']['holdout']['WLC']['GBT+prior']['R2']:.3f}")
lc = lambda d: d["sur"]["learning_curve"] if isinstance(d["sur"]["learning_curve"].get("100_prior"), float) else d["sur"]["learning_curve"]
row("Surrogate & correction", "WLC CV(RMSE) with 100 training designs: prior / no prior", "1.0% / 1.7%", f"{lc(R)['100_prior']:.2f}% / {lc(R)['100_noprior']:.2f}%", f"{lc(X)['100_prior']:.2f}% / {lc(X)['100_noprior']:.2f}%")
row("Efficiency", "Physics evaluation (s, one core)", "0.67", f"{R['meta']['t_dataset_s']*4/600:.2f}", f"{X['meta']['t_dataset_s']*4/600:.2f}", "600 designs on 4 cores")
row("Efficiency", "Reduced-order run / EnergyPlus run (s)", "– / –", f"{R['cor']['timing']['t_fast_mean']:.2f} / {R['cor']['timing']['t_eplus_mean']:.1f}", f"{X['cor']['timing']['t_fast_mean']:.2f} / {X['cor']['timing']['t_eplus_mean']:.1f}")
row("Efficiency", "IFC4 entities / round-trip errors", "5,212 / 0", f"{R['ifc']['entities']:,} / {R['ifc']['roundtrip_errors']}", f"{X['ifc']['entities']:,} / {X['ifc']['roundtrip_errors']}")
for k, lab in (("D0", "as built/drawn"), ("O1", "optimised (TOPSIS)")):
    h = {"D0": dict(WLC=1563, heat=0.3, cool=35.5, pv=0, up=293.2, b6=1251), "O1": dict(WLC=1206, heat=1.8, cool=26.1, pv=70.3, up=275.5, b6=880)}[k]
    r, x = R["moo"][k]["r"], X["moo"][k]["r"]
    row("Energy & carbon", f"Heating / cooling demand, {lab} (kWh/m²a)", f"{h['heat']} / {h['cool']}", f"{r['heat_kwh_m2']:.1f} / {r['cool_kwh_m2']:.1f}", f"{x['heat_kwh_m2']:.1f} / {x['cool_kwh_m2']:.1f}")
    row("Energy & carbon", f"Site electricity EUI, {lab} (kWh/m²a)", "–", f1(r["eui_kwh_m2"]), f1(x["eui_kwh_m2"]))
    row("Energy & carbon", f"PV generation, {lab} (kWh/m²a)", f1(h["pv"]), f1(r["pv_kwh_m2"]), f1(x["pv_kwh_m2"]))
    row("Energy & carbon", f"Upfront A1–A5, {lab} (kg CO₂e/m²)", f1(h["up"]), f1(r["upfront"]), f1(x["upfront"]))
    row("Energy & carbon", f"Operational B6, {lab} (kg CO₂e/m², 60 a)", f0(h["b6"]), f0(r["B6"]), f0(x["B6"]))
    row("Energy & carbon", f"Whole-life carbon, {lab} (kg CO₂e/m², 60 a)", f0(h["WLC"]), f0(r["WLC"]), f0(x["WLC"]))
red = lambda d: 100 * (1 - d["moo"]["O1"]["r"]["WLC"] / d["moo"]["D0"]["r"]["WLC"])
row("Energy & carbon", "WLC reduction O1 vs D0 (moderate grid)", "23%", pc(red(R)), pc(red(X)))
row("Energy & carbon", "WLC reduction recomputed with EnergyPlus loads", "–", pc(R["ew"]["reduction_O1_vs_D0_pct"]["eplus"]), pc(X["ew"]["reduction_O1_vs_D0_pct"]["eplus"]))
row("Energy & carbon", "Carbon-optimal B1 design (NSGA-II mean, kg CO₂e/m²)", "1,170.7", f1(R["b1"]["summary"]["NSGA-II"]["mean"]), f1(X["b1"]["summary"]["NSGA-II"]["mean"]))
xo = lambda d: d["moo"]["O1"]["x"]
row("Design", "O1: EC / louvres / hood (m) / roof PV / BIPV", "yes / no / 1.00 / 20% / 7%",
    *[f"{'yes' if xo(d)['ec'] else 'no'} / {'yes' if xo(d)['louvre'] else 'no'} / {xo(d)['hood']:.2f} / {100*xo(d)['roof_pv']:.0f}% / {100*xo(d)['bipv']:.0f}%" for d in (R, X)])
def relrow(d):
    s = d["rel"]; b = s[(s.mu_theta == 1.0) & (s.V_w == 0.25)].iloc[0]
    return f"β {b.beta_pf:.2f} → {b.beta_rel:.2f} ({b.section_pf} → {b.section_rel}); binding {int(s.binding.sum())}/18; mass +{100*(s.mass_ratio.max()-1):.0f}% max"
row("Structure", "Façade post reliability (V_w 0.25, μθ 1.0): partial-factor → reliability-designed", "binding 9/18; mass up to +24%", relrow(R), relrow(X))
row("Structure", "Characteristic wind pressure (Pa)", "–", f0(S.WIND["Regensburg"]["wk"]), f0(S.WIND["Xian"]["wk"]))
fe = lambda d: f"{d['moo']['O1']['n_front']} / {d['moo']['O1']['n_feasible']}"
row("Optimisation", "Pareto designs / feasible after re-simulation", "100 / 99", fe(R), fe(X))
b1s = lambda d: ", ".join(f"{a} {v['mean']:.1f}" for a, v in d["b1"]["summary"].items())
row("Optimisation", "B1 mean WLC by algorithm", "NSGA-II 1,170.7 … Random 1,179.5", b1s(R), b1s(X))
nf = lambda d: f"{50 - d['cm']['n_violating']}/50 feasible; max LCC excess {d['cm']['max_LCC_violation_pct']:.2f}% of cap"
row("Optimisation", "B1 incumbents feasible after re-simulation", "all except Gurobi", nf(R), nf(X))
def b4(d):
    t = d["b4"]["tests"]["physics_0.05"]; return f"EC changes {t['mean_ec0']:.0f} → {t['mean_ec']:.0f} ({t['ec_reduction_pct']:.1f}%); WLC +{t['penalty_pct']:.2f}%; Holm p(L1) {t['holm_p_L1']:.2f}"
row("Control smoothness", "B4 (EC + louvres required) α = 5% vs α = 0, physics order", "EC switching −70% for WLC +3.4% (synthetic year); −38% for +1.0% (Denver TMY3)", b4(R), b4(X))
cd = lambda d: f"glare override adds {d['ctrl']['full rule']['S0'] - d['ctrl']['no glare override']['S0']} of {d['ctrl']['full rule']['S0']} EC changes at S0"
row("Control smoothness", "Controller-rule diagnostic", "–", cd(R), cd(X))
mcs = lambda d: f"{100*d['mc']['moderate']['frac_O1_better']:.0f}%; reduction {d['mc']['moderate']['red_mean_pct']:.1f}% [{d['mc']['moderate']['red_p5']:.1f}, {d['mc']['moderate']['red_p95']:.1f}]"
row("Uncertainty", "MC (1,000 samples, moderate grid): share O1 < D0; reduction mean [P5, P95]", "100% (all scenarios)", mcs(R), mcs(X))
def top(c):
    s = J(f"{c}/post/sensitivity.json")["sobol"]; o = np.argsort(s["ST"])[::-1][:3]
    return ", ".join(f"{s['names'][i]} {s['ST'][i]:.2f}" for i in o)
row("Uncertainty", "Largest Sobol S_T (WLC)", "recycled Al 0.54, roof PV, EC", top("regensburg"), top("xian"))
T = pd.DataFrame(rows)
T.to_csv(f"{O}/tables/table_consolidated_three_cases.csv", index=False)
with pd.ExcelWriter(f"{O}/tables/table_consolidated_three_cases.xlsx") as w: T.to_excel(w, sheet_name="three_cases", index=False)
open(f"{O}/tables/table_consolidated_three_cases.md", "w").write(T.to_markdown(index=False))
print(T.to_string(max_colwidth=60))
