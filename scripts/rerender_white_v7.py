"""Re-render the existing v3 IFC4 files (D0, B1_best) on a white ground for publication. No model is rebuilt.
Usage: python3 rerender_white_v7.py CASE"""
import sys, os, json, inspect
case = sys.argv[1]
import build_ifc_v3 as B
from lcbf_mc import OUT
src = inspect.getsource(B.render)
src = src.replace("void plastic ground_m 0 0 5 .32 .36 .28 0 0", "void plastic ground_m 0 0 5 .80 .80 .80 0 0")
src = src.replace("skyfunc glow sky_glow 0 0 4 .9 .95 1.1 0", "skyfunc glow sky_glow 0 0 4 1 1 1 0").replace("skyfunc glow grnd_glow 0 0 4 1 .9 .8 0", "skyfunc glow grnd_glow 0 0 4 1 1 1 0")
src = src.replace("def render(", "def render_white(")
exec(src, B.__dict__)
b = B.setup(case)[0]; OD = os.path.join(OUT, case.lower(), "bim_v3")
res = json.load(open(os.path.join(OD, "bim_v3_results.json")))
for name in ("D0", "B1_best"):
    p = os.path.join(OD, f"{case}_{name}.ifc")
    B.render_white(p, os.path.join(OD, f"{case}_{name}_render_white.png"), b, res[name]["x"]); print("rendered", case, name, flush=True)
