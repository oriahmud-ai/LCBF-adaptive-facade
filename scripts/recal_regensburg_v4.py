"""Regensburg v4: further, defensible tests of the monthly validation failure (no forcing).

loyo : split-sample in BOTH directions with the cached 100-run x structure grid of recal_regensburg_v3.py
       (calibrate 2017 -> validate 2018, and calibrate 2018 -> validate 2017), and a pooled two-year calibration
       evaluated by leave-one-year-out. All structures S0-S6 reported.
shift: DIAGNOSTIC ONLY (not validation). If the monthly meter readings were not taken at calendar month ends, monthly
       totals of a correct model would still disagree. For the exact EnergyPlus S5 model, the reading dates that best
       explain each year are found by dynamic programming with every interior reading allowed to move by at most
       +/-K days (K = 0, 3, 7, 10, 15); the same reading dates apply to heating and cooling. The error that remains with
       the best dates is a lower bound of what any reading-date explanation can achieve. Year boundaries are fixed.
resolution: errors at 1-, 2-, 3-month and seasonal resolution for the selected model in both directions.
Output: outputs/regensburg/recal_v3/recal_v4.json
"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import recal_regensburg_v3 as R3
from lcbf_mc import stats

OD = R3.OD; M = R3.M; Y = (2017, 2018)


def ashrae(g): return bool(abs(g["NMBE"]) <= 5 and g["CVRMSE"] <= 15)


def stage_loyo():
    Rr = R3.load_runs(); T = {y: R3.trm(y) for y in Y}; out = {}
    for nm, grid in R3.structures().items():
        P = {y: np.array([[R3.obj(*R3.monthly(*Rr[(i, y)][:2], y, s, T, None), y) for i in range(100)] for s in grid]) for y in Y}
        res = {}
        for cal, val in ((2017, 2018), (2018, 2017), ("pooled", None)):
            o = P[2017] + P[2018] if cal == "pooled" else P[cal]
            k, i = np.unravel_index(np.argmin(o), o.shape); s = grid[k]
            r = dict(structural={a: (list(b) if isinstance(b, tuple) else b) for a, b in s.items()}, lhs_index=int(i),
                     physical=dict(zip(R3.NAMES, (R3.LO + R3.U[i] * (R3.HI - R3.LO)).tolist())))
            for y in Y:
                g = R3.full_gof(*R3.monthly(*Rr[(i, y)][:2], y, s, T, None), y)
                r[str(y)] = dict(heat={q: g["heat"][q] for q in ("NMBE", "CVRMSE", "R2")}, cool={q: g["cool"][q] for q in ("NMBE", "CVRMSE", "R2")},
                                 ashrae_heat=ashrae(g["heat"]), ashrae_cool=ashrae(g["cool"]))
            if cal == "pooled":   # leave-one-year-out: calibrate on one year, predict the other
                r["note"] = "pooled fit is in-sample for both years; out-of-sample evidence is the two split directions"
            res[str(cal)] = r
        out[nm] = res
        print(nm, " | ".join(f"cal {c}: val heat CV {res[c][str(v)]['heat']['CVRMSE']:.0f} cool CV {res[c][str(v)]['cool']['CVRMSE']:.0f}"
                              for c, v in (("2017", 2018), ("2018", 2017))), flush=True)
    return out


def best_dates(hd, cd, mh, mc, y, K):
    """Daily simulated heat/cool (metered units); measured monthly mh, mc; interior boundaries moved by <= K days."""
    nd = len(hd); ch = np.r_[0, np.cumsum(hd)]; cc = np.r_[0, np.cumsum(cd)]
    ends = np.cumsum(pd.date_range(f"{y}-01-01", periods=12, freq="MS").days_in_month.values)   # nominal boundary day index
    sh, sc = mh.std() or 1, mc.std() or 1
    cand = [[0]] + [list(range(max(1, e - K), min(nd - 1, e + K) + 1)) for e in ends[:-1]] + [[nd]]
    cost = {(0, 0): (0.0, None)}
    for m in range(1, 13):
        new = {}
        for b in cand[m]:
            bestv = None
            for a in cand[m - 1]:
                if (m - 1, a) not in cost or a >= b: continue
                v = cost[(m - 1, a)][0] + ((ch[b] - ch[a] - mh[m - 1]) / sh) ** 2 + ((cc[b] - cc[a] - mc[m - 1]) / sc) ** 2
                if bestv is None or v < bestv[0]: bestv = (v, a)
            if bestv: new[(m, b)] = bestv
        cost.update(new)
    b = [nd]; m = 12
    while m > 0: b.append(cost[(m, b[-1])][1]); m -= 1
    b = b[::-1]; ph = np.diff(ch[b]); pc = np.diff(cc[b])
    return ph, pc, (np.array(b[1:-1]) - ends[:-1]).tolist()


def stage_shift():
    res = json.load(open(os.path.join(OD, "recal_results.json"))); s = res["structures"]["S5_changeover_partcool_cop"]["structural"]; out = {}
    for y in Y:
        z = np.load(os.path.join(R3.RD, f"exact_S5_changeover_partcool_cop_{y}.npz"))
        hd = z["heat"].sum(1).reshape(-1, 24).sum(1) / s["cop_h"]; cd = z["cool"].sum(1).reshape(-1, 24).sum(1) / s["cop_c"]
        out[str(y)] = {}
        for K in (0, 3, 7, 10, 15):
            ph, pc, sh = best_dates(hd, cd, M[y][0], M[y][1], y, K)
            g = R3.full_gof(ph, pc, y)
            out[str(y)][str(K)] = dict(heat={q: g["heat"][q] for q in ("NMBE", "CVRMSE")}, cool={q: g["cool"][q] for q in ("NMBE", "CVRMSE")}, shifts_days=sh,
                                       ashrae_heat=ashrae(g["heat"]), ashrae_cool=ashrae(g["cool"]))
            print(y, "K", K, "heat CV %.1f cool CV %.1f" % (g["heat"]["CVRMSE"], g["cool"]["CVRMSE"]), sh, flush=True)
    return out


def stage_resolution(lo):
    """Aggregation of the split-sample predictions (both directions, structure S5) to coarser resolutions."""
    Rr = R3.load_runs(); T = {y: R3.trm(y) for y in Y}; out = {}
    for cal, val in ((2017, 2018), (2018, 2017)):
        r = lo["S5_changeover_partcool_cop"][str(cal)]; s = r["structural"]; i = r["lhs_index"]
        mh, mc = R3.monthly(*Rr[(i, val)][:2], val, s, T, None); o = {}
        for n in (1, 2, 3, 6):
            agg = lambda v: np.add.reduceat(v, np.arange(0, 12, n))
            gh = stats.gof(agg(mh), agg(M[val][0])); gc = stats.gof(agg(mc), agg(M[val][1]))
            o[f"{n}-month"] = dict(heat_NMBE=gh["NMBE"], heat_CV=gh["CVRMSE"], cool_NMBE=gc["NMBE"], cool_CV=gc["CVRMSE"])
        out[f"cal{cal}_val{val}"] = o
    return out


if __name__ == "__main__":
    fn = os.path.join(OD, "recal_v4.json"); res = json.load(open(fn)) if os.path.exists(fn) else {}
    for st in sys.argv[1:]:
        if st == "resolution": res["resolution"] = stage_resolution(res["loyo"])
        else: res[st] = globals()[f"stage_{st}"]()
        json.dump(res, open(fn, "w"), indent=1, default=float)
