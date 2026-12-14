"""R7: zone-mean Radiance daylight metrics (explicit-state Radiance runs, v3) for the final designs.
Extracted from the repository's archived outputs (outputs/<case>/radiance_v3/radiance_v3_results.json, produced by
scripts/run_radiance_v3.py). No new Radiance ray-tracing is executed here (Radiance/pyradiance not installed).
Usage: python r7_radiance_daylight.py [--check]"""
import os, sys, json, numpy as np
REPO = os.environ.get("LCBF_ROOT", "/home/user/oriahmud-ai/lcbf-adaptive-facade")
KEYS = dict(UDI="UDI", UDI_exceeded="UDI_exceeded", UDI_fell_short="UDI_fell_short", fglare="fglare_DGPs040",
            lux="mean_workplane_lux", sDA="sDA300_50")

def run():
    out = {}
    for case in ("harare", "regensburg", "xian"):
        R = json.load(open(os.path.join(REPO, "outputs", case, "radiance_v3", "radiance_v3_results.json")))
        out[case] = {}
        for name, d in R.items():
            z = d["zones"]
            m = {k: float(np.mean([z[q]["explicit"][v] for q in z])) for k, v in KEYS.items()}
            m["UDI_splitflux"] = float(np.mean([z[q]["splitflux_UDI"] for q in z]))
            out[case][name] = m
    return out

if __name__ == "__main__":
    fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "r7_radiance_daylight.json")
    out = run()
    if "--check" in sys.argv:
        old = json.load(open(fn))
        print("designs equal:", all(set(out[c]) == set(old[c]) for c in old),
              "| max abs difference vs stored:", max(abs(out[c][n][k] - old[c][n][k]) for c in old for n in old[c] for k in old[c][n]))
    else:
        json.dump(out, open(fn, "w"), indent=1)
