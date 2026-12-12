"""EPW reading/writing and construction of actual-year EPW files from DWD observations."""
import os, glob, numpy as np, pandas as pd
from . import DATA

EPW_COLS = ["year","month","day","hour","minute","flags","tdb","tdp","rh","p","etr_h","etr_n","ir_h",
            "ghi","dni","dhi","gh_ill","dn_ill","dh_ill","zen_lum","wdir","wspd","tsky","osky","vis",
            "ceil","pw_obs","pw_codes","precip_w","aod","snow","days_snow","albedo","rain","rain_h"]

def read_epw(path):
    with open(path, encoding="latin1") as f:
        lines = f.read().splitlines()
    header = lines[:8]
    rows = [l.split(",") for l in lines[8:] if l.strip()]
    df = pd.DataFrame(rows, columns=EPW_COLS[:len(rows[0])])
    for c in df.columns:
        if c != "flags":
            df[c] = pd.to_numeric(df[c])
    loc = header[0].split(",")
    meta = dict(city=loc[1], lat=float(loc[6]), lon=float(loc[7]), tz=float(loc[8]), elev=float(loc[9]))
    return header, df, meta

def write_epw(path, header, df):
    with open(path, "w", encoding="latin1", newline="\n") as f:
        for h in header:
            f.write(h + "\n")
        for r in df[EPW_COLS].itertuples(index=False):
            f.write(",".join(str(v) if not isinstance(v, float) else ("%g" % v) for v in r) + "\n")

def _dwd(pattern):
    fn = glob.glob(os.path.join(DATA, "raw", "regensburg", "dwd", pattern))[0]
    d = pd.read_csv(fn, sep=";", skipinitialspace=True)
    d.columns = [c.strip() for c in d.columns]
    return d

def build_regensburg_actual_year(year, template_epw):
    """Hourly EPW for Regensburg (DWD 04104) for calendar `year`.
    Solar: global/diffuse from DWD 05404 Weihenstephan (77 km), mapped by true solar time.
    Times: DWD MESS_DATUM is UTC; EPW uses local standard time (UTC+1), hour-ending.
    Returns (header, df, log)."""
    header, tmy, meta = read_epw(template_epw)
    idx = pd.date_range(f"{year}-01-01 01:00", periods=8760 if year % 4 else 8784, freq="h")  # LST hour-ending
    idx = idx[~((idx.month == 2) & (idx.day == 29))][:8760]
    log = {}
    def series(pattern, col, scale=1.0):
        d = _dwd(pattern)
        t = pd.to_datetime(d["MESS_DATUM"].astype(str).str[:10], format="%Y%m%d%H")
        v = pd.to_numeric(d[col], errors="coerce").where(lambda s: s > -999)
        # DWD hourly value at MESS_DATUM (UTC) -> LST = UTC+1; DWD instantaneous/hour values are taken as hour-ending
        s = pd.Series(v.values * scale, index=t + pd.Timedelta(hours=1))
        s = s[~s.index.duplicated()].reindex(idx)
        log[col] = int(s.isna().sum())
        return s.interpolate(limit=6).bfill().ffill()
    tdb = series("stundenwerte_TU_*/produkt*", "TT_TU")
    rh = series("stundenwerte_TU_*/produkt*", "RF_TU")
    tdp = series("stundenwerte_TD_*/produkt*", "TD")
    p = series("stundenwerte_P0_*/produkt*", "P0", 100.0)
    ws = series("stundenwerte_FF_*/produkt*", "F")
    wd = series("stundenwerte_FF_*/produkt*", "D")
    cc = series("stundenwerte_N_*/produkt*", "V_N")  # octas, -1 = undeterminable
    cc = cc.clip(lower=0) * 10.0 / 8.0
    # solar, Weihenstephan; true solar time (WOZ) hour-ending -> mapped to same LST hour (|error| < 30 min)
    d = _dwd("stundenwerte_ST_*/produkt*")
    t = pd.to_datetime(d["MESS_DATUM_WOZ"].astype(str).str[:13], format="%Y%m%d%H:%M")
    g = pd.to_numeric(d["FG_LBERG"], errors="coerce").where(lambda s: s >= 0) * 2.7778  # J/cm2 -> Wh/m2
    dh = pd.to_numeric(d["FD_LBERG"], errors="coerce").where(lambda s: s >= 0) * 2.7778
    G = pd.Series(g.values, index=t); G = G[~G.index.duplicated()].reindex(idx)
    D = pd.Series(dh.values, index=t); D = D[~D.index.duplicated()].reindex(idx)
    log["FG_LBERG"] = int(G.isna().sum()); log["FD_LBERG"] = int(D.isna().sum())
    G = G.interpolate(limit=3).fillna(0.0); D = np.minimum(D.interpolate(limit=3).fillna(0.0), G)
    # zenith at mid-hour for Regensburg (pvlib)
    import pvlib
    times = (idx - pd.Timedelta(minutes=30)).tz_localize("Etc/GMT-1")
    sp = pvlib.solarposition.get_solarposition(times, meta["lat"], meta["lon"])
    cosz = np.cos(np.radians(sp["zenith"].values))
    dni = np.where(cosz > 0.087, (G.values - D.values) / np.maximum(cosz, 0.087), 0.0)
    dni = np.clip(dni, 0, 1100)
    out = tmy.copy()
    out["year"] = year; out["month"] = idx.month; out["day"] = idx.day; out["hour"] = idx.hour.where(idx.hour > 0, 24)
    # the index is hour-ending: 01:00 .. 24:00; shift so that hour 24 belongs to the previous day
    prev = idx - pd.Timedelta(hours=1)
    out["month"] = prev.month; out["day"] = prev.day; out["hour"] = prev.hour + 1
    out["tdb"] = tdb.round(1).values; out["tdp"] = np.minimum(tdp.values, tdb.values).round(1); out["rh"] = rh.round(0).values
    out["p"] = p.round(0).values; out["wspd"] = ws.round(1).values; out["wdir"] = wd.round(0).values
    out["tsky"] = cc.round(0).values; out["osky"] = cc.round(0).values
    out["ghi"] = G.round(0).values; out["dhi"] = D.round(0).values; out["dni"] = dni.round(0)
    out["ir_h"] = 9999  # EnergyPlus computes horizontal IR from sky cover
    for c in ["gh_ill", "dn_ill", "dh_ill", "zen_lum"]:
        out[c] = 999999 if c != "zen_lum" else 9999
    out["etr_h"] = 9999; out["etr_n"] = 9999
    hdr = list(header)
    hdr[0] = "LOCATION,Regensburg-DWD04104-%d,BY,DEU,DWD-obs,104104,49.0425,12.1019,1.0,365.4" % year
    hdr[5] = "COMMENTS 1,Actual-year file built by LCBF-MC from DWD CDC hourly observations station 04104 (air temperature, humidity, dew point, pressure, wind, cloud cover) and station 05404 Weihenstephan-Duernast (global and diffuse irradiance, 77 km); DNI derived as (GHI-DHI)/cos(zenith)"
    hdr[6] = "COMMENTS 2,Gaps interpolated (<=6 h meteorology, <=3 h solar); ground temperatures and design conditions retained from the TMYx file"
    hdr[7] = "DATA PERIODS,1,1,Data,%s, 1/ 1,12/31" % pd.Timestamp(f"{year}-01-01").day_name()
    return hdr, out, log
