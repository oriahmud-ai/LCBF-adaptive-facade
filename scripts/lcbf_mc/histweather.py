"""Historical actual-year EPW files from NOAA ISD hourly station observations
(air temperature, dew point, wind) and NASA POWER hourly satellite/reanalysis data
(global, direct-normal and diffuse irradiance, downwelling long-wave, cloud amount, pressure).

Time conventions
- ISD DATE is UTC (instantaneous reports). Reports within +-30 min of an hour are averaged.
- POWER with time-standard=LST uses local *solar* time offset round(lon/15) h and hour-beginning
  averages (verified from the irradiance centroid, see weather log); it is converted to UTC.
- EPW rows are local standard time, hour-ending: row h holds the mean of [h-1, h) for fluxes and
  the observation at h:00 for state variables.
"""
import json, os, numpy as np, pandas as pd
from .weather import read_epw, write_epw, EPW_COLS
from . import DATA

RAW = os.path.join(DATA, "raw", "weather_hist")


def _isd_val(s, scale, missing):
    a = s.astype(str).str.split(",", expand=True)
    v = pd.to_numeric(a[0], errors="coerce")
    q = a[1].astype(str)
    v = v.where((v != missing) & q.isin(["0", "1", "4", "5", "9", "A", "C", "I", "M", "P", "R", "U"]))
    return v / scale


def isd_hourly(station, year):
    fn = os.path.join(RAW, "isd", f"{station}_{year}.csv")
    d = pd.read_csv(fn, low_memory=False)
    d = d[d["REPORT_TYPE"].astype(str).str.strip().isin(["FM-15", "FM-12", "FM-16", "SY-MT", "SAO"])]
    t = pd.to_datetime(d["DATE"]).dt.round("h")
    out = pd.DataFrame(index=t)
    out["tdb"] = _isd_val(d["TMP"], 10.0, 9999).values
    out["tdp"] = _isd_val(d["DEW"], 10.0, 9999).values
    w = d["WND"].astype(str).str.split(",", expand=True)
    wd = pd.to_numeric(w[0], errors="coerce").where(lambda x: x != 999)
    ws = pd.to_numeric(w[3], errors="coerce").where(lambda x: x != 9999) / 10.0
    out["wdir"] = wd.values; out["wspd"] = ws.values
    out = out.groupby(level=0).mean()
    return out, dict(station=station, reports=int(len(d)), name=str(d["NAME"].iloc[0]),
                     lat=float(d["LATITUDE"].iloc[0]), lon=float(d["LONGITUDE"].iloc[0]),
                     elev=float(d["ELEVATION"].iloc[0]))


def power_hourly(prefix, year, lon):
    d1 = json.load(open(os.path.join(RAW, "power", f"{prefix}_{year}.json")))
    d2 = json.load(open(os.path.join(RAW, "power", f"lw_{prefix}_{year}.json")))
    off = int(round(lon / 15.0))
    frames = []
    for d, shift in ((d1, off), (d2, 0)):
        p = d["properties"]["parameter"]
        df = pd.DataFrame(p)
        df.index = pd.to_datetime(df.index, format="%Y%m%d%H") - pd.Timedelta(hours=shift)  # -> UTC, hour-beginning
        frames.append(df.replace(-999.0, np.nan))
    return pd.concat(frames, axis=1), off


def build(case, station, prefix, year, template_epw, tz, lat, lon, elev, city):
    header, tmy, meta = read_epw(template_epw)
    # EPW hour-ending local standard time stamps
    lst_end = pd.date_range(f"{year}-01-01 01:00", f"{year+1}-01-01 00:00", freq="h")
    lst_end = lst_end[~(((lst_end - pd.Timedelta(hours=1)).month == 2) & ((lst_end - pd.Timedelta(hours=1)).day == 29))]
    utc_end = lst_end - pd.Timedelta(hours=tz)
    log = dict(case=case, year=year, tz=tz)
    isd, info = isd_hourly(station, year)
    if year > 2000:
        try:  # include last hours of previous / first of next year when available
            pass
        except Exception:
            pass
    pw, off = power_hourly(prefix, year, lon)
    log["power_lst_offset_h"] = off
    # state variables at the hour-ending instant (UTC)
    st = isd.reindex(utc_end)
    pws = pw.reindex(utc_end - pd.Timedelta(hours=1))  # flux mean of [end-1, end)
    pws.index = utc_end
    log["isd"] = info
    log["isd_missing_h"] = {c: int(st[c].isna().sum()) for c in st}
    # fill: linear interpolation of gaps <= 3 h, then NASA POWER meteorology for longer gaps
    pst = pw.reindex(utc_end)  # POWER state approximated by hour-beginning mean of the same hour
    filled = {}
    for c, pc in (("tdb", "T2M"), ("tdp", "T2MDEW"), ("wspd", "WS10M"), ("wdir", "WD10M")):
        s = st[c].interpolate(limit=3, limit_area="inside")
        n_long = int(s.isna().sum())
        if c == "tdb":
            # bias-adjust POWER temperature to the station on overlapping hours before using it as gap fill
            ok = st[c].notna() & pst[pc].notna()
            bias = float((st[c][ok] - pst[pc][ok]).mean()) if ok.sum() > 100 else 0.0
            log["power_T2M_bias_vs_station_K"] = round(bias, 2)
            log["power_T2M_rmse_vs_station_K"] = round(float(np.sqrt(((st[c][ok] - pst[pc][ok] - bias) ** 2).mean())), 2) if ok.sum() > 100 else None
            s = s.fillna(pst[pc] + bias)
        elif c == "tdp":
            ok = st[c].notna() & pst[pc].notna()
            bias = float((st[c][ok] - pst[pc][ok]).mean()) if ok.sum() > 100 else 0.0
            s = s.fillna(pst[pc] + bias)
        else:
            s = s.fillna(pst[pc])
        filled[c] = n_long
        st[c] = s.ffill().bfill()
    log["filled_from_power_h"] = filled
    rh = 100 * np.exp(17.625 * st.tdp / (243.04 + st.tdp)) / np.exp(17.625 * st.tdb / (243.04 + st.tdb))
    ghi = pws["ALLSKY_SFC_SW_DWN"].interpolate(limit=3).fillna(0).clip(lower=0)
    dni = pws["ALLSKY_SFC_SW_DNI"].interpolate(limit=3).fillna(0).clip(lower=0)
    dhi = np.minimum(pws["ALLSKY_SFC_SW_DIFF"].interpolate(limit=3).fillna(0).clip(lower=0), ghi)
    lw = pws["ALLSKY_SFC_LW_DWN"].interpolate(limit=6).ffill().bfill()
    cc = (pws["CLOUD_AMT"].interpolate(limit=6).ffill().bfill() / 10.0).clip(0, 10)
    ps = pws["PS"].interpolate(limit=6).ffill().bfill() * 1000.0  # kPa -> Pa
    log["power_missing_h"] = {k: int(pws[k].isna().sum()) for k in ["ALLSKY_SFC_SW_DWN", "ALLSKY_SFC_SW_DNI", "ALLSKY_SFC_SW_DIFF", "ALLSKY_SFC_LW_DWN", "PS"]}
    out = tmy.iloc[:8760].copy()
    prev = lst_end - pd.Timedelta(hours=1)
    out["year"] = year; out["month"] = prev.month; out["day"] = prev.day; out["hour"] = prev.hour + 1
    out["tdb"] = st.tdb.round(1).values
    out["tdp"] = np.minimum(st.tdp.values, st.tdb.values).round(1)
    out["rh"] = rh.clip(1, 100).round(0).values
    out["p"] = ps.round(0).values
    out["wspd"] = st.wspd.round(1).values; out["wdir"] = st.wdir.fillna(0).round(0).values
    out["ghi"] = ghi.round(0).values; out["dni"] = dni.round(0).values; out["dhi"] = dhi.round(0).values
    out["ir_h"] = lw.round(0).values
    out["tsky"] = cc.round(0).values; out["osky"] = cc.round(0).values
    for c in ["gh_ill", "dn_ill", "dh_ill"]:
        out[c] = 999999
    out["zen_lum"] = 9999; out["etr_h"] = 9999; out["etr_n"] = 9999
    hdr = list(header)
    hdr[0] = f"LOCATION,{city}-ISD{station}-{year},,{meta.get('country','')},ISD+POWER,{station},{lat:.4f},{lon:.4f},{tz:.1f},{elev:.1f}"
    hdr[5] = (f"COMMENTS 1,Actual-year file built by LCBF-MC: NOAA ISD station {station} ({info['name']}) hourly air and dew-point temperature and wind; "
              f"NASA POWER hourly (MERRA-2/CERES SYN1deg) GHI DNI DHI long-wave pressure cloud at {lat:.3f} {lon:.3f}")
    hdr[6] = "COMMENTS 2,Gaps <=3 h interpolated; longer station gaps filled with bias-adjusted NASA POWER; ground temperatures and design days from the TMYx/CSWD template"
    hdr[7] = "DATA PERIODS,1,1,Data,%s, 1/ 1,12/31" % pd.Timestamp(f"{year}-01-01").day_name()
    log["ghi_kwh"] = round(float(out.ghi.sum() / 1000), 1)
    log["tmean"] = round(float(out.tdb.mean()), 2)
    log["hdd18"] = round(float(((18 - out.tdb).clip(lower=0)).sum() / 24), 0)
    log["cdd18"] = round(float(((out.tdb - 18).clip(lower=0)).sum() / 24), 0)
    return hdr, out, log
