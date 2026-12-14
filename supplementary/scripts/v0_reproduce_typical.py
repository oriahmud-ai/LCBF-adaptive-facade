"""V0: reproduce archived final-design records with the design-year weather (TMYx/CSWD) supplied by the author."""
from common import *
TYP = {k: CS.EPW[k] for k in CASES}
KEYS = ["WLC", "upfront", "B4", "C", "B6", "heat_kwh_m2", "cool_kwh_m2", "eui_kwh_m2", "pv_kwh_m2", "UDI", "fglare", "overheat_h"]
out = {}; worst = 0
for case in CASES:
    assert os.path.exists(TYP[case]), TYP[case]
    c = context(case, TYP[case]); fd = final_designs(case); out[case] = {}
    for k in fd:
        o = EV.evaluate(c, fd[k]["x"]); r = fd[k]["r"]; d = {}
        for q in KEYS:
            a, b = float(o[q]), float(r[q]); rel = abs(a - b) / max(abs(b), 1e-9) if abs(b) > 1e-9 else abs(a - b)
            d[q] = dict(reeval=a, archive=b, rel_diff=rel); worst = max(worst, rel)
        out[case][k] = d
        print(case, k, "max rel diff %.2e" % max(v["rel_diff"] for v in d.values()), flush=True)
out["_max_rel_diff"] = worst; out["_weather"] = TYP
json.dump(out, open("results/v0_reproduce_typical.json", "w"), indent=1)
print("WORST", worst)
