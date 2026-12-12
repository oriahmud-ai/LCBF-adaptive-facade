"""Re-render existing IFC4 files (camera fix) without rebuilding them. Usage: python3 rerender_v2.py CASE DESIGN ..."""
import sys, os, json, numpy as np
sys.argv = [sys.argv[0], sys.argv[1]] + sys.argv[2:]
import build_ifc_v2 as B
from lcbf_mc import model as M, OUT
case = sys.argv[1]; b = B.setup(case)[0]; OD = os.path.join(OUT, case.lower(), "bim_v2")
for name in sys.argv[2:]:
    if name == "D0": x = M.as_drawn(b)
    elif name == "D0_ECL": x = dict(M.as_drawn(b), ec=1, louvre=1)
    else:
        d = json.load(open(os.path.join(OUT, case.lower(), "optimisation_v2", "designs.json"))); x = M.vec_to_x(b, np.array(d[name]["v"]))
    p = os.path.join(OD, f"{case}_{name}.ifc"); B.render(p, os.path.join(OD, f"{case}_{name}_render.png"), b, x); print("rendered", name, flush=True)
