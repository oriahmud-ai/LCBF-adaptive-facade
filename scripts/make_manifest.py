"""Run manifest: software versions, platform, timings from the result files and SHA-256 of every output."""
import json, os, sys, hashlib, platform, glob, importlib.metadata as md, subprocess, datetime
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
pk = {}
for p in ["numpy", "scipy", "pandas", "scikit-learn", "pymoo", "SALib", "numba", "openseespy", "ifcopenshell",
          "pvlib", "matplotlib", "openpyxl", "pyenergyplus-lbnl", "statsmodels"]:
    try: pk[p] = md.version(p)
    except Exception: pk[p] = "not installed"
try:
    oct_v = subprocess.run(["octave", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
except Exception: oct_v = "not available"
tim = {}
for c in ("regensburg", "xian"):
    t = {}
    try:
        m = json.load(open(os.path.join(OUT, c, "optimisation", "moo_results.json")))
        t["moo_O1_opt_s"] = m["O1"]["t_opt"]; t["moo_O1_resim_s"] = m["O1"]["t_resim"]
        t["dataset_600_s"] = json.load(open(os.path.join(OUT, c, "optimisation", "dataset_meta.json")))["t_dataset_s"]
        cr = json.load(open(os.path.join(OUT, c, "correction", "correction_results.json")))
        t["fast_eval_s"] = cr["timing"]["t_fast_mean"]; t["eplus_run_s"] = cr["timing"]["t_eplus_mean"]
        b1 = json.load(open(os.path.join(OUT, c, "optimisation", "b1_results.json")))
        t["b1_mean_run_s"] = {a: v["time"] for a, v in b1["summary"].items()}
    except Exception as e: t["error"] = str(e)
    tim[c] = t
files = {}
for f in sorted(glob.glob(os.path.join(OUT, "**", "*"), recursive=True)):
    if os.path.isfile(f) and not f.endswith(".pkl"):
        files[os.path.relpath(f, ROOT)] = hashlib.sha256(open(f, "rb").read()).hexdigest()
for f in sorted(glob.glob(os.path.join(ROOT, "scripts", "**", "*.py"), recursive=True)) + \
         sorted(glob.glob(os.path.join(ROOT, "verification", "**", "*.*"), recursive=True)):
    if os.path.isfile(f) and "__pycache__" not in f:
        files[os.path.relpath(f, ROOT)] = hashlib.sha256(open(f, "rb").read()).hexdigest()
man = dict(created_utc=datetime.datetime.utcnow().isoformat(timespec="seconds"), python=sys.version.split()[0],
           platform=platform.platform(), cpu_count=os.cpu_count(), packages=pk,
           energyplus="25.2 (pyenergyplus-lbnl wheel)", octave=oct_v, timings_s=tim, sha256=files)
json.dump(man, open(os.path.join(OUT, "run_manifest.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in man.items() if k != "sha256"}, indent=1)); print(len(files), "files hashed")
