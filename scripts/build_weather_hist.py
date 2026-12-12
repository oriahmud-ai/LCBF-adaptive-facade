"""Actual-year EPWs: Xi'an 2021-2022 and Harare 2014-2024 (ISD + NASA POWER);
cross-check of the Regensburg DWD files against NASA POWER irradiance."""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from lcbf_mc.histweather import build, power_hourly
from lcbf_mc.weather import write_epw, read_epw
from lcbf_mc import DATA
od = os.path.join(DATA, "derived", "weather"); os.makedirs(od, exist_ok=True)
logs = {}
xi_t = os.path.join(DATA, "raw/xian/CHN_SN_Xian.570360_CSWD.epw")
ha_t = os.path.join(DATA, "raw/harare/ZWE_HA_Harare.Intl.AP.677750_TMYx.2011-2025.epw")
jobs = [("Xian", "57036", "xian", 2022, xi_t, 8, 34.27, 108.95, 397.0, "Xian")]
jobs += [("Harare", "67775", "harare", y, ha_t, 2, -17.83, 31.05, 1490.0, "Harare") for y in range(2014, 2025)]
for case, st, pre, y, tpl, tz, lat, lon, el, city in jobs:
    h, df, log = build(case, st, pre, y, tpl, tz, lat, lon, el, city)
    fn = os.path.join(od, f"{case}_ISD-POWER_{y}.epw"); write_epw(fn, h, df)
    logs[f"{case}_{y}"] = log; print(case, y, log["tmean"], log["ghi_kwh"], log["isd_missing_h"]["tdb"], log["filled_from_power_h"]["tdb"])
for nm, tpl in (("Xian_CSWD", xi_t), ("Harare_TMYx", ha_t)):
    _, t, _ = read_epw(tpl)
    logs[nm] = dict(tmean=round(float(t.tdb.mean()), 2), ghi_kwh=round(float(t.ghi.sum()/1000), 1),
                    hdd18=round(float(((18-t.tdb).clip(lower=0)).sum()/24)), cdd18=round(float(((t.tdb-18).clip(lower=0)).sum()/24)))
# Regensburg: DWD (Weihenstephan solar, 77 km) vs NASA POWER at the site
for y in (2017, 2018):
    _, d, _ = read_epw(os.path.join(od, f"DEU_Regensburg_DWD_{y}.epw"))
    pw, off = power_hourly("regensburg", y, 12.1019)
    lst_end = pd.date_range(f"{y}-01-01 01:00", periods=8760, freq="h")
    utc_end = lst_end - pd.Timedelta(hours=1)
    g = pw["ALLSKY_SFC_SW_DWN"].reindex(utc_end - pd.Timedelta(hours=1)).fillna(0).values
    t2 = pw["T2M"].reindex(utc_end).values
    m = pd.DataFrame(dict(dwd=d.ghi.values, power=g, month=lst_end.month - (lst_end.hour == 0)))
    mm = m.groupby((lst_end - pd.Timedelta(hours=1)).month)[["dwd", "power"]].sum() / 1000
    ok = ~np.isnan(t2)
    logs[f"Regensburg_{y}_check"] = dict(ghi_dwd_kwh=round(float(d.ghi.sum()/1000), 1), ghi_power_kwh=round(float(g.sum()/1000), 1),
        monthly_ghi_r=round(float(np.corrcoef(mm.dwd, mm.power)[0, 1]), 3),
        hourly_ghi_rmse_wm2=round(float(np.sqrt(((d.ghi.values-g)**2).mean())), 1),
        t_dwd_mean=round(float(d.tdb.mean()), 2), t_power_mean=round(float(np.nanmean(t2)), 2),
        t_hourly_rmse=round(float(np.sqrt(np.nanmean((d.tdb.values[ok]-t2[ok])**2))), 2))
    print(y, logs[f"Regensburg_{y}_check"])
json.dump(logs, open(os.path.join(od, "weather_hist_log.json"), "w"), indent=1)
