"""R9: descriptive statistics of the FLEXLAB Cell A records (dataset 5 of Sartori et al., Data in Brief 48 (2023) 109149;
Mendeley Data doi:10.17632/xztfbtsgys.3), used only as an external diagnostic reference for indoor temperature and desk
illuminance. Not a measurement of the Harare, Regensburg or Xi'an buildings. Input: ext/ds5-cella-state.csv (unchanged).
Output: results/r9_flexlab_check.json"""
import json, hashlib, pandas as pd, numpy as np
fn = "ext/ds5-cella-state.csv"; a = pd.read_csv(fn, parse_dates=["time"])
cols = {"T1": "ra_zone_air_temp1_C", "T2": "ra_zone_air_temp2_C", **{f"E{i}": f"ra_licor_desk{i}_1_lux" for i in range(1, 7)}}
st = {k: dict(n=int(a[c].notna().sum()), availability=float(a[c].notna().mean()), mean=float(a[c].mean()), min=float(a[c].min()), max=float(a[c].max())) for k, c in cols.items()}
step = a.time.diff().dt.total_seconds()
out = dict(file=fn, sha256=hashlib.sha256(open(fn, "rb").read()).hexdigest(), rows=len(a), first=str(a.time.min()), last=str(a.time.max()),
           step_s_mode=float(step.mode()[0]), irregular_steps=int((step != 60).sum() - 1), stats=st,
           glare_or_ec_columns=[c for c in a.columns if any(w in c.lower() for w in ("glare", "dgp", "tint", "ec_", "switch"))])
json.dump(out, open("results/r9_flexlab_check.json", "w"), indent=1); print(json.dumps(out, indent=1)[:1500])
