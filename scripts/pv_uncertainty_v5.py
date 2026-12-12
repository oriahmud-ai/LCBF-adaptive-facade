"""Vertical-facade PV: extended validation period and the measured error model propagated to the Monte Carlo analysis.

PVDAQ 11227 (Palmer AK, 5.85 kWp, tilt 90, azimuth 180) is used from 2020-11-01 (the 5.85 kWp configuration; the
Jan-Oct 2020 series belongs to a smaller earlier array and is excluded) to 2025-01-31. The LCBF PV chain is applied
without tuning (pv_validation_v4.chain, albedo 0.25 as in LCBF). Months with fewer than 25 measured days are excluded.
Measured error model: ratio meas/sim of energy in every complete 12-month window (rolling, monthly step, windows made
only of valid months). The Monte Carlo multiplier on PV yield is N(1, s) truncated to [0.5, 1.5], where s is the root mean
square of (ratio - 1) over the windows of the vertical array and the annual ratio of the tilted Golden array, i.e. bias
and variability are both treated as uncertainty; no bias correction is applied to the design model.
Output: outputs/pv_validation_v4/pv_uncertainty_v5.json, system11227_monthly_extended.csv"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import pv_validation_v4 as P

def main():
    fr = [pd.read_csv(os.path.join(P.RAW, f"s11227_{y}.csv"), index_col=0, parse_dates=True) for y in range(2020, 2026)]
    m = pd.concat(fr)["ac_energy_inv_17648_daily_sum"].rename("meas"); m = m[(m.index >= "2020-11-01") & (m.index < "2025-02-01")]
    w = P.power("palmer", range(2020, 2026), 61.600984, -149.168372)
    s = P.chain(w, 90.0, 180.0, 5.85, albedo=0.25)
    loc = s.ac_kw.tz_convert("America/Anchorage"); sd = loc.groupby(loc.index.date).sum(); sd.index = pd.to_datetime(sd.index)
    d = pd.DataFrame(dict(sim=sd)).join(m, how="inner").dropna(); d = d[d.meas >= 0]
    mon = d.resample("MS").sum(); n = d.resample("MS").size(); mon = mon[n >= 25]
    mon.to_csv(os.path.join(P.OD, "system11227_monthly_extended.csv"))
    out = dict(period=[str(mon.index.min().date()), str(mon.index.max().date())], n_months=int(len(mon)), n_days=int(len(d)),
               monthly=P.gof(mon.sim, mon.meas), daily=P.gof(d.sim, d.meas), annual_ratio_sim_meas=float(mon.sim.sum() / mon.meas.sum()))
    sf = mon[mon.index.month.isin([4, 5, 6, 7, 8, 9])]; out["monthly_snowfree_Apr_Sep"] = P.gof(sf.sim, sf.meas)
    # by calendar month: mean ratio meas/sim
    r = (mon.meas / mon.sim).replace([np.inf, -np.inf], np.nan)
    out["ratio_meas_sim_by_month"] = {int(k): float(v) for k, v in r.groupby(r.index.month).mean().items()}
    # rolling 12-month windows of valid months only
    full = pd.date_range(mon.index.min(), mon.index.max(), freq="MS"); valid = mon.reindex(full)
    win = []
    for i in range(len(full) - 11):
        q = valid.iloc[i:i + 12]
        if q.notna().all().all(): win.append(dict(start=str(full[i].date()), ratio_meas_sim=float(q.meas.sum() / q.sim.sum())))
    out["rolling_12_month"] = win
    rr = np.array([x["ratio_meas_sim"] for x in win]); out["n_windows"] = int(len(rr))
    out["window_ratio_mean"] = float(rr.mean()) if len(rr) else None; out["window_ratio_sd"] = float(rr.std(ddof=1)) if len(rr) > 1 else None
    out["window_ratio_min"] = float(rr.min()) if len(rr) else None; out["window_ratio_max"] = float(rr.max()) if len(rr) else None
    # bootstrap (months resampled) 95% CI of the NMBE of the whole period
    rng = np.random.default_rng(3); b = []
    for _ in range(5000):
        k = rng.integers(len(mon), size=len(mon)); b.append(100 * (mon.sim.values[k].sum() - mon.meas.values[k].sum()) / mon.meas.values[k].sum())
    out["nmbe_bootstrap_95"] = [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
    g = json.load(open(os.path.join(P.OD, "pv_validation.json")))["system50"]["A4_annual_ratio"]
    dev = np.r_[rr - 1, 1 / g - 1]
    out["golden_annual_ratio_meas_sim"] = float(1 / g)
    out["mc_pv_yield_multiplier"] = dict(distribution="normal(1, sd) truncated to [0.5, 1.5]", sd=float(np.sqrt(np.mean(dev ** 2))),
                                         basis="RMS of (meas/sim - 1) over rolling 12-month windows of PVDAQ 11227 and the Golden 2012 annual ratio")
    out["note"] = __doc__
    json.dump(out, open(os.path.join(P.OD, "pv_uncertainty_v5.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("note", "rolling_12_month")}, indent=1))

if __name__ == "__main__":
    main()
