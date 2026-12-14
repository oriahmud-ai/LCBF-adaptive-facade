"""R0b: recover the two ÖKOBAUDAT gross densities (screed, mortar) that the register sheet does not list, by matching the
archived whole-building base inventory (base_upfront of D0 in final_designs.json, all three cases). Base upfront carbon is
linear in each density, so two unknowns are identified exactly from the archived values."""
from common import *
from lcbf_mc import inventory as INVm
import numpy as np
D = {"screed": 0.0, "mortar": 0.0}
INVm.dens = lambda k: D[k]
rows = []; rhs = []
for case in CASES:
    c = context(case, HIST[case]); x = final_designs(case)["D0"]["x"]; r0 = final_designs(case)["D0"]["r"]
    P = fast.build(c.b, x, c.cl, c.b["calib"]); A = P["Af"].sum()
    def bu(s, m):
        D["screed"], D["mortar"] = s, m
        return INVm.totals(INVm.baseline(c.b, P, x), T=60, a4=0.05, a5=0.05)["upfront"] / A
    b00 = bu(0, 0); rows.append([bu(1, 0) - b00, bu(0, 1) - b00]); rhs.append(r0["base_upfront"] - b00)
sol, res, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
print("screed density %.3f, mortar density %.3f, residual" % tuple(sol), res, rows, rhs)
json.dump(dict(screed=float(sol[0]), mortar=float(sol[1])), open("densities.json", "w"))
