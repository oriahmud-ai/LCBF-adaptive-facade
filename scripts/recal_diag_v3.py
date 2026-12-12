"""Regensburg v3: diagnostics of the measured monthly series (no observation is altered or removed).

1. Degree-day consistency: monthly measured heating vs heating degree days (base 15 C) and cooling vs cooling degree
   hours (base 18 C) from the DWD weather of the same year; ordinary least squares on all 24 months; standardised
   residuals |z| > 2 are flagged as months inconsistent with the weather (candidate meter-reading-date effects).
2. Temporal-resolution sensitivity of the validation: the 2018 predictions of every structure (and of the exact
   re-simulations) are compared with the measurements at monthly, two-monthly, quarterly, seasonal and annual
   resolution. Aggregation does not change any value; it only tests whether the misfit is a timing problem (which
   aggregation removes) or a magnitude problem (which it does not).
Output: outputs/regensburg/recal_v3/diagnostics.json"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from lcbf_mc import stats, OUT, DATA
from lcbf_mc.weather import read_epw

OD = os.path.join(OUT, "regensburg", "recal_v3"); res = json.load(open(os.path.join(OD, "recal_results.json")))
M = {int(y): (np.array(v["heat"]), np.array(v["cool"])) for y, v in res["measured"].items()}
out = {}


def dd(y):
    _, w, _ = read_epw(os.path.join(DATA, "derived", "weather", f"DEU_Regensburg_DWD_{y}.epw")); t = w.tdb.values[:8760].astype(float)
    mon = pd.date_range(f"{y}-01-01", periods=8760, freq="h").month.values; td = pd.Series(t).groupby(np.arange(8760) // 24).mean().values
    md = pd.date_range(f"{y}-01-01", periods=365, freq="D").month.values
    hdd = np.bincount(md - 1, np.clip(15 - td, 0, None), 12); cdh = np.bincount(mon - 1, np.clip(t - 18, 0, None), 12)
    return hdd, cdh


rows = []
for y in (2017, 2018):
    hdd, cdh = dd(y)
    for m in range(12): rows.append(dict(year=y, month=m + 1, heat=M[y][0][m], cool=M[y][1][m], HDD15=hdd[m], CDH18=cdh[m]))
D = pd.DataFrame(rows)
for q, x in (("heat", "HDD15"), ("cool", "CDH18")):
    A = np.c_[np.ones(len(D)), D[x].values]; b, *_ = np.linalg.lstsq(A, D[q].values, rcond=None); r = D[q].values - A @ b
    z = r / r.std(ddof=2); D[q + "_fit"] = A @ b; D[q + "_z"] = z
    cvy = {str(y): float(100 * np.sqrt(np.mean(r[D.year.values == y] ** 2)) / D[q][D.year.values == y].mean()) for y in (2017, 2018)}
    out[q + "_regression"] = dict(CVRMSE_by_year=cvy, intercept=float(b[0]), slope=float(b[1]), R2=float(1 - (r ** 2).sum() / ((D[q] - D[q].mean()) ** 2).sum()),
                                  flagged=[dict(year=int(a["year"]), month=int(a["month"]), measured=float(a[q]), expected=float(a[q + "_fit"]), z=float(a[q + "_z"]))
                                           for _, a in D.iterrows() if abs(a[q + "_z"]) > 2])
out["monthly_table"] = D.round(3).to_dict(orient="records")

AGG = {"monthly": [[m] for m in range(12)], "two_monthly": [[2 * k, 2 * k + 1] for k in range(6)], "quarterly": [[3 * k, 3 * k + 1, 3 * k + 2] for k in range(4)],
       "season": [[0, 1, 2, 9, 10, 11], [3, 4, 5, 6, 7, 8]], "annual": [list(range(12))]}


def agg(v, g): return np.array([np.sum(np.asarray(v)[i]) for i in g])


def score(ph, pc, y=2018):
    r = {}
    for k, g in AGG.items():
        mh, mc, h, c = agg(M[y][0], g), agg(M[y][1], g), agg(ph, g), agg(pc, g)
        r[k] = dict(heat_NMBE=float(100 * (h - mh).sum() / mh.sum()), heat_CV=float(100 * np.sqrt(np.mean((h - mh) ** 2)) / mh.mean()) if len(g) > 1 else None,
                    cool_NMBE=float(100 * (c - mc).sum() / mc.sum()), cool_CV=float(100 * np.sqrt(np.mean((c - mc) ** 2)) / mc.mean()) if len(g) > 1 else None)
    return r


out["resolution"] = {nm: score(s["pred_2018"]["heat"], s["pred_2018"]["cool"]) for nm, s in res["structures"].items()}
for nm, e in res.get("exact", {}).items(): out["resolution"]["exact_" + nm] = score(e["2018"]["heat"], e["2018"]["cool"])
json.dump(out, open(os.path.join(OD, "diagnostics.json"), "w"), indent=1, default=float)
for q in ("heat", "cool"): print(q, {k: v for k, v in out[q + "_regression"].items() if k != "flagged"}, [(f["year"], f["month"], round(f["z"], 1)) for f in out[q + "_regression"]["flagged"]])
for nm, r in out["resolution"].items():
    print(nm, " | ".join(f"{k}: H {r[k]['heat_CV'] if r[k]['heat_CV'] is None else round(r[k]['heat_CV'])}/{round(r[k]['heat_NMBE'])} C {r[k]['cool_CV'] if r[k]['cool_CV'] is None else round(r[k]['cool_CV'])}/{round(r[k]['cool_NMBE'])}" for k in r))
