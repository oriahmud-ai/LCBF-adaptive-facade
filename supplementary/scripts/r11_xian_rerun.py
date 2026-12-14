"""R11: Xi'an chain repeated with the DNI-corrected design-year weather file (round 6 of the revision).
Compares the archived outputs (weather file as supplied; /home/user/rerun_archive/xian_supplied) with the full rerun
(LCBF_ROOT=/home/user/rerun_xian: EnergyPlus correction retrained, glare rule recalibrated, B1-B4 optimisation, final designs,
EnergyPlus re-simulation, Radiance v3 for 7 designs, WLC, Monte Carlo + Sobol) and with the reduced sensitivity of R8.
Output: /home/user/analysis/results/r11_xian_rerun.json"""
import json, os
A = "/home/user/rerun_archive/xian_supplied"; B = "/home/user/rerun_xian/outputs/xian"
AR = "/home/user/analysis/results"; BR = "/home/user/analysis_xr/results"
J = lambda p: json.load(open(p))
out = {}
# correction accuracy (120 independent EnergyPlus test designs)
for tag, root in (("supplied", A), ("corrected", B)):
    L = J(f"{root}/correction_v2/learn_results.json")
    out.setdefault("correction", {})[tag] = {t: {m: {k: L["learners"][t][m][k] for k in ("RMSE", "NMBE", "CVRMSE", "R2")} for m in ("uncorrected", "GP", "GBT")} for t in ("heat", "cool")}
    out["correction"][tag]["selected"] = L["selected"]; out["correction"][tag]["coverage"] = L["coverage"]
# glare calibration
out["glare_calibration"] = {"archived": J(f"{A}/radiance/glare_calibration.json") if os.path.exists(f"{A}/radiance/glare_calibration.json") else None,
                            "corrected_2026_toolchain": J("/home/user/rerun_archive/glare_calibration_corrected_toolchain2026.json"),
                            "supplied_2026_toolchain": J("/home/user/rerun_archive/glare_calibration_supplied_toolchain2026.json")}
# final designs
FA, FB = J(f"{A}/optimisation_v3/final_designs.json"), J(f"{B}/optimisation_v3/final_designs.json")
q = ("WLC", "WLC_increment", "WLC_whole", "overheat_h", "UDI", "fglare", "LCC", "pv_kwh_m2", "heat_kwh_m2", "cool_kwh_m2", "eui_kwh_m2")
out["designs"] = {}
for k in FA:
    out["designs"][k] = {}
    for tag, F in (("supplied", FA), ("corrected", FB)):
        r = F[k]["r"]; r0 = F["D0"]["r"]
        out["designs"][k][tag] = {**{x: r[x] for x in q}, "dWLC_pct": 100 * (r["WLC"] / r0["WLC"] - 1),
                                  "dWLC_whole_pct": 100 * (r["WLC_whole"] / r0["WLC_whole"] - 1), "x": F[k]["x"]}
# R8 sensitivity (archived designs, unchanged model, corrected file)
R8 = J(f"{AR}/r8_xian_dni_qc.json")["designs"]["corrected"]
for k in out["designs"]:
    if k in R8: out["designs"][k]["sensitivity_r8"] = {x: R8[k][x] for x in ("overheat_h", "dWLC_pct_vs_D0", "WLC")}
# EnergyPlus re-simulation of final designs
out["eplus_resim"] = {"supplied": J(f"{A}/optimisation_v3/eplus_resim.json"), "corrected": J(f"{B}/optimisation_v3/eplus_resim.json")}
# classifier
for tag, root in (("supplied", A), ("corrected", B)):
    c = J(f"{root}/optimisation_v3/clf_independent_test.json")
    out.setdefault("classifier", {})[tag] = {"n_feasible": c["n_feasible"], "feasible_share": c["feasible_share"], "AUC": c["original"]["AUC"], "F1": c["original"]["F1"]}
# break-even, Radiance, UA penalty, comfort pricing
for name in ("r1_breakeven", "r7_radiance_daylight", "r6_conservatism", "r3_comfort_constrained"):
    a, b = J(f"{AR}/{name}.json"), J(f"{BR}/{name}.json")
    key = "xian" if "xian" in a else "Xian"
    out[name] = {"supplied": a[key], "corrected": b[key]}
# Monte Carlo (if finished)
for tag, root in (("supplied", A), ("corrected", B)):
    f = f"{root}/uncertainty_v3/mc_results.json"
    if os.path.exists(f): out.setdefault("mc", {})[tag] = J(f)
f4 = f"{BR}/r4_joint_probability.json"
if os.path.exists(f4): out["r4_joint_probability"] = {"supplied": J(f"{AR}/r4_joint_probability.json")["Xian"], "corrected": J(f4)["Xian"]}
json.dump(out, open(f"{AR}/r11_xian_rerun.json", "w"), indent=1, default=float)
print("written", list(out))
for tag, root in (("supplied", A), ("corrected", B)):
    sb = J(f"{root}/uncertainty_v3/sobol_results.json"); n = sb["names"]; ST = sb["reduction_pct"]["ST"]
    out.setdefault("sobol_O1_reduction_ST", {})[tag] = dict(zip(n, ST))
json.dump(out, open(f"{AR}/r11_xian_rerun.json", "w"), indent=1, default=float)
