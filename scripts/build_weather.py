import os, json, sys
sys.path.insert(0, os.path.dirname(__file__))
from lcbf_mc.weather import build_regensburg_actual_year, write_epw, read_epw
from lcbf_mc import DATA, OUT
os.makedirs(os.path.join(DATA, "derived", "weather"), exist_ok=True)
tmy = os.path.join(DATA, "raw/regensburg/tmyx/DEU_BY_Regensburg-Oberhub.107760_TMYx.2011-2025.epw")
logs = {}
for y in (2017, 2018):
    h, df, log = build_regensburg_actual_year(y, tmy)
    fn = os.path.join(DATA, "derived", "weather", f"DEU_Regensburg_DWD_{y}.epw")
    write_epw(fn, h, df)
    logs[y] = dict(missing_before_fill=log, ghi_kwh=float(df.ghi.sum()/1000), tmean=float(df.tdb.mean()),
                   hdd18=float(((18-df.tdb).clip(lower=0)).sum()/24))
_, t, _ = read_epw(tmy)
logs["TMYx"] = dict(ghi_kwh=float(t.ghi.sum()/1000), tmean=float(t.tdb.mean()), hdd18=float(((18-t.tdb).clip(lower=0)).sum()/24))
_, x, _ = read_epw(os.path.join(DATA, "raw/xian/CHN_SN_Xian.570360_CSWD.epw"))
logs["Xian_CSWD"] = dict(ghi_kwh=float(x.ghi.sum()/1000), tmean=float(x.tdb.mean()), hdd18=float(((18-x.tdb).clip(lower=0)).sum()/24))
json.dump(logs, open(os.path.join(DATA, "derived", "weather", "weather_build_log.json"), "w"), indent=1)
print(json.dumps(logs, indent=1))
