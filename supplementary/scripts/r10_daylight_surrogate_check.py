"""R10: agreement of the in-loop split-flux daylight model with Radiance (explicit EC states) for the designs simulated in both.
Inputs: results/r7_radiance_daylight.json (Radiance zone means and split-flux UDI per design) and results/g0_hourly_<case>.npz
(hourly zone-mean split-flux work-plane illuminance, occupied hours). Output: results/r10_daylight_surrogate_check.json"""
import json, numpy as np
from scipy.stats import spearmanr
RES = "/home/user/analysis/results"
R7 = json.load(open(f"{RES}/r7_radiance_daylight.json")); out = {}
for c in ("Harare", "Regensburg", "Xian"):
    r = R7[c.lower()]; ks = [k for k in r if isinstance(r[k], dict) and "UDI_splitflux" in r[k]]
    sf = np.array([r[k]["UDI_splitflux"] for k in ks]); rd = np.array([r[k]["UDI"] for k in ks])
    z = np.load(f"{RES}/g0_hourly_{c}.npz"); bins = {}
    for k in ("D0", "D0_ECL"):
        e = z[f"{k}__E"]; m = (z[f"{k}__occh"] > 0) & (e > 0)
        bins[k] = dict(splitflux_short=float((e[m] < 100).mean()), splitflux_exceeded=float((e[m] > 2000).mean()),
                       radiance_short=r[k]["UDI_fell_short"], radiance_exceeded=r[k]["UDI_exceeded"])
    out[c] = dict(designs=ks, udi_splitflux=sf.tolist(), udi_radiance=rd.tolist(), spearman=float(spearmanr(sf, rd)[0]),
                  mae=float(np.abs(sf - rd).mean()), bias=float((sf - rd).mean()),
                  retrofit_sign_agrees=bool(np.sign(sf[ks.index("D0_ECL")] - sf[ks.index("D0")]) == np.sign(rd[ks.index("D0_ECL")] - rd[ks.index("D0")])), bins=bins)
json.dump(out, open(f"{RES}/r10_daylight_surrogate_check.json", "w"), indent=1)
for c, v in out.items(): print(c, round(v["spearman"], 2), v["retrofit_sign_agrees"], {k: {a: round(b, 3) for a, b in x.items()} for k, x in v["bins"].items()})
