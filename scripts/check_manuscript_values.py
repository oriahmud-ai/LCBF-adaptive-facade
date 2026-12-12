"""Recompute every numerical value quoted in the manuscript from outputs/ and compare it with the
reference set recorded when the submitted manuscript was built (outputs/register/manuscript_values_reference.json).
Usage: python scripts/check_manuscript_values.py [--write-reference]"""
import json, os, sys, runpy
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get("LCBF_ROOT", os.path.dirname(HERE))
REF = os.path.join(ROOT, "outputs", "register", "manuscript_values_reference.json")
V = {k: str(v) for k, v in runpy.run_path(os.path.join(HERE, "manuscript_values.py"), init_globals={"V": {}})["V"].items()}
if "--write-reference" in sys.argv:
    json.dump(V, open(REF, "w"), indent=1, ensure_ascii=False, sort_keys=True); print(f"wrote {len(V)} values to {REF}"); sys.exit(0)
ref = json.load(open(REF))
same = [k for k in ref if V.get(k) == ref[k]]; diff = [k for k in ref if k in V and V[k] != ref[k]]
missing = [k for k in ref if k not in V]; extra = [k for k in V if k not in ref]
print(f"values in reference: {len(ref)} | identical: {len(same)} | different: {len(diff)} | not recomputed: {len(missing)} | new: {len(extra)}")
for k in diff[:50]: print(f"  DIFF {k}: reference={ref[k][:80]!r} recomputed={V[k][:80]!r}")
for k in missing[:50]: print(f"  MISSING {k}")
sys.exit(1 if diff or missing else 0)
