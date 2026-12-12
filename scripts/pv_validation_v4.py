"""Empirical check of the LCBF photovoltaic chain against monitored PV systems (NREL PVDAQ, OEDI data lake).

The chain is exactly the one used in lcbf_mc/lca.py:pv_hourly (Hay-Davies transposition, NOCT cell temperature,
PVWatts DC with gamma -0.4 %/K, 14 % system losses, 96 % inverter), applied WITHOUT any tuning to the measured systems.
Weather comes from NASA POWER hourly (the source used for the Xi'an and Harare reconstructions), so the comparison
tests the full weather-to-energy chain, not only the module model.
  A  NREL x-Si 6 (PVDAQ 50, Golden CO, 6.0 kWp, tilt 45, azimuth 158), 2012, 1-min data (POA sensor faulty after 2012):
     A1 cell temperature model vs measured module temperature (measured POA and ambient as inputs)
     A2 DC model vs measured DC power (measured POA, measured module temperature; isolates the electrical model)
     A3 POA from POWER weather vs measured POA (transposition + weather data)
     A4 full chain (POWER weather -> AC) vs measured AC energy: hourly, daily, monthly
  B  Vertical south-facing array (PVDAQ 11227, Palmer AK, 5.85 kWp, tilt 90, azimuth 180), 2021-2024, daily AC energy:
     full chain vs measured daily and monthly energy (a facade-mounted case; snow albedo not modelled)
Output: outputs/pv_validation_v4/pv_validation.json, monthly CSVs, figure data.
"""
import os, sys, json, glob, numpy as np, pandas as pd, pvlib
sys.path.insert(0, os.path.dirname(__file__))
from lcbf_mc import stats, OUT, DATA
RAW = os.path.join(DATA, "raw", "pvdaq"); OD = os.path.join(OUT, "pv_validation_v4"); os.makedirs(OD, exist_ok=True)


def power(site, years, lat, lon):
    fr = []
    for y in years:
        p = json.load(open(os.path.join(RAW, f"power_{site}_{y}.json")))["properties"]["parameter"]
        d = pd.DataFrame(p); d.index = pd.to_datetime(d.index, format="%Y%m%d%H", utc=True); fr.append(d)
    w = pd.concat(fr).replace(-999.0, np.nan)
    t = w.index + pd.Timedelta(minutes=30)                  # POWER hourly values are hour averages: sun position at mid-hour
    sp = pvlib.solarposition.get_solarposition(t, lat, lon)
    w["zen"] = sp["apparent_zenith"].values; w["azi"] = sp["azimuth"].values; w["dni_extra"] = pvlib.irradiance.get_extra_radiation(t).values
    return w


def chain(w, tilt, az, kwp, noct=45.0, albedo=0.25):
    r = pvlib.irradiance.get_total_irradiance(tilt, az, w.zen, w.azi, w.ALLSKY_SFC_SW_DNI.clip(lower=0), w.ALLSKY_SFC_SW_DWN.clip(lower=0),
                                              w.ALLSKY_SFC_SW_DIFF.clip(lower=0), dni_extra=w.dni_extra, model="haydavies", albedo=albedo)
    g = np.nan_to_num(np.asarray(r["poa_global"], float)); tc = w.T2M.values + (noct - 20.0) / 800.0 * g
    dc = np.clip(np.nan_to_num(pvlib.pvsystem.pvwatts_dc(g, tc, kwp * 1000.0, -0.004)) * (1 - 0.14), 0, None)
    return pd.DataFrame(dict(poa=g, tc=tc, ac_kw=dc * 0.96 / 1000.0), index=w.index)


def gof(sim, meas):
    g = stats.gof(np.asarray(sim, float), np.asarray(meas, float)); return {k: g[k] for k in ("n", "NMBE", "CVRMSE", "R2", "r2_corr", "MAE", "RMSE")}


def system50():
    fs = sorted(glob.glob(os.path.join(RAW, "s50_2012", "*.csv")))
    m = pd.concat(pd.read_csv(f, parse_dates=["measured_on"]) for f in fs).set_index("measured_on").sort_index()
    m.index = m.index.tz_localize("Etc/GMT+7")           # PVDAQ NREL Golden logs local standard time (MST)
    m = m[~m.index.duplicated()]
    cols = dict(poa="poa_irradiance__750", ta="ambient_temp__759", tm="module_temp_1__760", dc="dc_power__751", ac="ac_power__752")
    d = pd.DataFrame({k: pd.to_numeric(m[v], errors="coerce") for k, v in cols.items()}).mask(lambda q: q <= -9999)
    res = dict(n_days=len(fs), n_minutes=int(len(d)))
    day = d[(d.poa > 50) & d.notna().all(axis=1)]
    # A1 temperature (steady-state NOCT model, 1-min data averaged to 15 min to damp thermal lag)
    q = day.resample("15min").mean().dropna(); q = q[q.poa > 100]
    tc = q.ta + 25.0 / 800.0 * q.poa
    res["A1_temperature"] = dict(n=int(len(q)), mean_error_K=float((tc - q.tm).mean()), rmse_K=float(np.sqrt(((tc - q.tm) ** 2).mean())), note="NOCT 45 C as in lca.py")
    # A2 DC model with measured POA and module temperature
    pdc = np.clip(pvlib.pvsystem.pvwatts_dc(q.poa, q.tm, 6000.0, -0.004), 0, None) * (1 - 0.14)
    res["A2_dc_model_15min"] = gof(pdc, q.dc)
    res["A2_dc_model_15min"]["annual_ratio_sim_meas"] = float(pdc.sum() / q.dc.sum())
    # hourly measured (W -> kWh per hour); require >= 50 of 60 minutes present
    hcount = d.ac.resample("1h").count(); hm = d.resample("1h").mean()[hcount >= 50]
    hm.index = hm.index.tz_convert("UTC")
    w = power("golden", [2012], 39.742, -105.1727); s = chain(w, 45.0, 158.0, 6.0)
    idx = hm.dropna(subset=["ac", "poa"]).index.intersection(s.index); j = hm.loc[idx]
    res["A3_poa_hourly"] = gof(s.loc[idx, "poa"], hm.loc[idx, "poa"].clip(lower=0))
    meas_ac = hm.loc[j.index, "ac"].clip(lower=0) / 1000.0; sim_ac = s.loc[j.index, "ac_kw"]
    res["A4_ac_hourly"] = gof(sim_ac, meas_ac)
    dd = pd.DataFrame(dict(sim=sim_ac, meas=meas_ac)); dd["date"] = dd.index.tz_convert("Etc/GMT+7").date
    cnt = dd.groupby("date").size(); daily = dd.groupby("date")[["sim", "meas"]].sum()[cnt >= 20]
    res["A4_ac_daily"] = gof(daily.sim, daily.meas)
    dd["month"] = dd.index.tz_convert("Etc/GMT+7").month; mon = dd.groupby("month")[["sim", "meas"]].sum()
    res["A4_ac_monthly_common_hours"] = gof(mon.sim, mon.meas); res["A4_annual_ratio"] = float(mon.sim.sum() / mon.meas.sum())
    mon.to_csv(os.path.join(OD, "system50_monthly.csv")); return res


def system11227():
    fr = [pd.read_csv(os.path.join(RAW, f"s11227_{y}.csv"), index_col=0, parse_dates=True) for y in (2021, 2022, 2023, 2024)]
    m = pd.concat(fr)["ac_energy_inv_17648_daily_sum"].rename("meas"); m = m[m.index >= "2020-11-01"]
    w = power("palmer", [2021, 2022, 2023, 2024], 61.600984, -149.168372)
    out = {}
    for alb, tag in ((0.25, "albedo_0.25_as_in_LCBF"), (None, "albedo_POWER_hourly")):
        s = chain(w, 90.0, 180.0, 5.85, albedo=0.25 if alb else w.ALLSKY_SRF_ALB.clip(0, 1).fillna(0.25).values)
        loc = s.ac_kw.tz_convert("America/Anchorage"); sd = loc.groupby(loc.index.date).sum(); sd.index = pd.to_datetime(sd.index)
        d = pd.DataFrame(dict(sim=sd)).join(m, how="inner").dropna(); d = d[d.meas >= 0]
        mon = d.resample("MS").sum(); n = d.resample("MS").size(); mon = mon[n >= 25]
        o = dict(daily=gof(d.sim, d.meas), monthly=gof(mon.sim, mon.meas), n_days=int(len(d)), annual_ratio=float(d.sim.sum() / d.meas.sum()))
        sm = mon[mon.index.month.isin([4, 5, 6, 7, 8, 9])]; o["monthly_snowfree_Apr_Sep"] = gof(sm.sim, sm.meas)
        out[tag] = o; mon.to_csv(os.path.join(OD, f"system11227_monthly_{tag}.csv"))
    return out


if __name__ == "__main__":
    R = dict(note=__doc__, system50=system50(), system11227=system11227())
    json.dump(R, open(os.path.join(OD, "pv_validation.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in R.items() if k != "note"}, indent=1, default=float)[:4000])
