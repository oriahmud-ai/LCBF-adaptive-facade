import os as _os; LCBF_ROOT = _os.environ.get("LCBF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
"""Empirical test of the façade irradiance that drives the adaptive-façade controller (Eq. 9a) and the BIPV yield.

Data (measured, M): University of Burgos SWIFT group, daily global horizontal (G), diffuse (D) and direct horizontal
irradiation and global vertical irradiation on south, east, west and north planes, Jan 2014 - Sep 2017 (Hukseflux SR11
pyranometers, DR01 pyrheliometer; CC BY 4.0; doi 10.36443/10259/5511, described in doi 10.1016/j.dib.2018.11.099).
Site 42.3511 N, 3.6889 W, 856 m (station coordinates). Dataset DOI 10.71486/1MSA-DR94 (DataCite; also
handle 10259/5511); associated article doi 10.1016/j.solener.2018.11.021. March 2017 has no source observations.
Tests:
  A  design chain as used in LCBF: NASA POWER hourly weather -> Hay-Davies transposition (albedo 0.2, fast.py) ->
     daily vertical irradiation on the four planes vs measured (weather + transposition error together);
  B  transposition only: measured daily G and D disaggregated to hours (Collares-Pereira & Rabl for G, Liu & Jordan
     for D, standard daily-to-hourly ratios), then Hay-Davies (and isotropic / Perez for comparison) vs measured;
  C  input check: POWER daily G vs measured G.
QC: days kept when G > 0, D <= 1.05 G and all four vertical values > 0 and finite.
Metrics: NMBE and CV(RMSE) (n - p with p = 0 here, i.e. pure prediction), daily and monthly.
Output: outputs/facade_irradiance_v7/facade_irradiance_v7.json, daily csv."""
import os, json, numpy as np, pandas as pd, pvlib, warnings
warnings.filterwarnings("ignore")
ROOT = LCBF_ROOT + ""; RAW = os.path.join(ROOT, "data", "raw", "burgos_gvi"); OD = os.path.join(ROOT, "outputs", "facade_irradiance_v7"); os.makedirs(OD, exist_ok=True)
LAT, LON = 42.3511, -3.6889   # SWIFT station, University of Burgos (elevation 856 m)
PL = {"SOUTH": 180, "EAST": 90, "WEST": 270, "NORTH": 0}

def gof(s, m):
    s, m = np.asarray(s, float), np.asarray(m, float); ok = np.isfinite(s) & np.isfinite(m); s, m = s[ok], m[ok]
    return dict(n=int(ok.sum()), NMBE=float(100 * (s - m).sum() / (len(m) * m.mean())), CVRMSE=float(100 * np.sqrt(((s - m) ** 2).mean()) / m.mean()),
                r=float(np.corrcoef(s, m)[0, 1]))

def measured():
    d = pd.read_excel(os.path.join(RAW, "burgos_gvi_2014_2017.xlsx"), header=None, skiprows=19).iloc[:, :8]
    d.columns = ["date", "G", "D", "B", "SOUTH", "EAST", "WEST", "NORTH"]; d["date"] = pd.to_datetime(d["date"]); d = d.set_index("date").astype(float)
    ok = (d.G > 0) & (d.D <= 1.05 * d.G) & (d[list(PL)] > 0).all(axis=1) & d.notna().all(axis=1)
    return d, d[ok]

def power():
    fr = []
    for y in range(2014, 2018):
        p = json.load(open(os.path.join(RAW, f"power_burgos_{y}.json")))["properties"]["parameter"]
        w = pd.DataFrame(p); w.index = pd.to_datetime(w.index, format="%Y%m%d%H", utc=True); fr.append(w)
    w = pd.concat(fr).replace(-999.0, np.nan); t = w.index + pd.Timedelta(minutes=30)
    sp = pvlib.solarposition.get_solarposition(t, LAT, LON)
    w["zen"] = sp["apparent_zenith"].values; w["azi"] = sp["azimuth"].values; w["dni_extra"] = pvlib.irradiance.get_extra_radiation(t).values
    return w

def to_daily(s):   # UTC hours -> local solar-day sums (Wh/m2/day); daily totals are insensitive to the hour convention
    return s.tz_convert("Europe/Madrid").tz_localize(None).resample("D").sum(min_count=20)

def disaggregate(dm):
    """Daily -> hourly with Collares-Pereira & Rabl (global) and Liu & Jordan (diffuse) ratios (Duffie & Beckman 2013, Eqs. 2.13.1-2.13.4)."""
    idx = pd.date_range(dm.index[0], dm.index[-1] + pd.Timedelta(hours=23), freq="h", tz="Etc/GMT-1")   # CET standard time
    t = idx + pd.Timedelta(minutes=30); sp = pvlib.solarposition.get_solarposition(t, LAT, LON)
    eot = pvlib.solarposition.equation_of_time_spencer71(t.dayofyear)
    hs = pvlib.solarposition.hour_angle(t, LON, eot)                    # degrees
    dec = pvlib.solarposition.declination_spencer71(t.dayofyear); phi = np.radians(LAT)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(dec), -1, 1)); w = np.radians(hs)
    a = 0.409 + 0.5016 * np.sin(ws - np.pi / 3); b = 0.6609 - 0.4767 * np.sin(ws - np.pi / 3)
    rd = (np.pi / 24) * (np.cos(w) - np.cos(ws)) / (np.sin(ws) - ws * np.cos(ws)); rt = rd * (a + b * np.cos(w))
    rd = np.where(np.abs(w) < ws, rd, 0.0); rt = np.where(np.abs(w) < ws, rt, 0.0)
    day = idx.tz_localize(None).normalize(); Gd = dm.G.reindex(day).values; Dd = dm.D.reindex(day).values
    # normalise ratios per day so that hourly sums reproduce the measured daily totals exactly
    rt_s = pd.Series(rt).groupby(day).transform("sum").values; rd_s = pd.Series(rd).groupby(day).transform("sum").values
    ghi = np.where(rt_s > 0, Gd * rt / rt_s, 0); dhi = np.minimum(np.where(rd_s > 0, Dd * rd / rd_s, 0), ghi)
    zen = sp["apparent_zenith"].values; cz = np.cos(np.radians(zen))
    dni = np.where(cz > 0.087, (ghi - dhi) / np.maximum(cz, 0.087), 0.0)
    return pd.DataFrame(dict(ghi=ghi, dhi=dhi, dni=dni, zen=zen, azi=sp["azimuth"].values, dni_extra=pvlib.irradiance.get_extra_radiation(t).values,
                             airmass=pvlib.atmosphere.get_relative_airmass(zen)), index=idx)

def transpose(h, az, model, albedo=0.2):
    kw = dict(dni_extra=h.dni_extra, albedo=albedo, model=model)
    if model == "perez": kw["airmass"] = h.airmass
    r = pvlib.irradiance.get_total_irradiance(90, az, h.zen, h.azi, h.dni, h.ghi, h.dhi, **kw)
    return pd.Series(np.nan_to_num(np.asarray(r["poa_global"], float)), index=h.index)

def monthly_pair(s, m, min_days=25):
    """Monthly totals over days where both series exist; months with fewer than min_days such days are dropped."""
    ok = s.notna() & m.notna(); s, m = s[ok], m[ok]
    n = m.resample("MS").count(); keep = n[n >= min_days].index
    return s.resample("MS").sum().loc[keep], m.resample("MS").sum().loc[keep]


def main():
    raw, m = measured(); res = dict(n_days_total=int(len(raw)), n_days_qc=int(len(m)), period=f"{m.index[0].date()} to {m.index[-1].date()}")
    w = power()
    hA = pd.DataFrame(dict(ghi=w.ALLSKY_SFC_SW_DWN.clip(lower=0), dhi=w.ALLSKY_SFC_SW_DIFF.clip(lower=0), dni=w.ALLSKY_SFC_SW_DNI.clip(lower=0),
                           zen=w.zen, azi=w.azi, dni_extra=w.dni_extra))
    res["C_power_G"] = dict(daily=gof(to_daily(hA.ghi).reindex(m.index), m.G))
    hB = disaggregate(m)
    daily = pd.DataFrame(index=m.index); A, B = {}, {}
    for pl, az in PL.items():
        sA = to_daily(transpose(hA, az, "haydavies")).reindex(m.index); daily[f"{pl}_meas"] = m[pl]; daily[f"{pl}_A_power_haydavies"] = sA
        A[pl] = dict(daily=gof(sA, m[pl]), monthly=gof(*monthly_pair(sA, m[pl], 1)), n_months=int(len(monthly_pair(sA, m[pl], 1)[0])),
                     monthly_complete=gof(*monthly_pair(sA, m[pl], 25)), n_months_complete=int(len(monthly_pair(sA, m[pl], 25)[0])))
        B[pl] = {}
        for mod in ("isotropic", "haydavies", "perez"):
            s = transpose(hB, az, mod); s = s.tz_localize(None).resample("D").sum().reindex(m.index); daily[f"{pl}_B_{mod}"] = s
            B[pl][mod] = dict(daily=gof(s, m[pl]), monthly=gof(*monthly_pair(s, m[pl], 1)), monthly_complete=gof(*monthly_pair(s, m[pl], 25)))
    res["A_power_haydavies"] = A; res["B_measuredGD_transposition"] = B
    # check that disaggregation reproduces daily totals
    res["B_disagg_check_maxabs_G"] = float(np.nanmax(np.abs(hB.ghi.tz_localize(None).resample("D").sum().reindex(m.index) - m.G)))
    # seasonal split of design-chain error for the south plane (heating vs cooling season)
    for nm, mon in (("winter_DJF", (12, 1, 2)), ("summer_JJA", (6, 7, 8))):
        k = m.index.month.isin(mon); res.setdefault("A_south_season", {})[nm] = gof(daily.loc[k, "SOUTH_A_power_haydavies"], m.loc[k, "SOUTH"])
    daily.to_csv(os.path.join(OD, "facade_irradiance_daily_v7.csv"))
    json.dump(res, open(os.path.join(OD, "facade_irradiance_v7.json"), "w"), indent=1)
    print(json.dumps(res["C_power_G"]), res["n_days_qc"], res["B_disagg_check_maxabs_G"])
    for pl in PL: print(pl, "A", {k: round(v, 1) for k, v in A[pl]["daily"].items()}, "| B-HD", {k: round(v, 1) for k, v in B[pl]["haydavies"]["daily"].items()},
                        "| B-Perez CV", round(B[pl]["perez"]["daily"]["CVRMSE"], 1), "| A monthly", round(A[pl]["monthly"]["NMBE"], 1), round(A[pl]["monthly"]["CVRMSE"], 1))

if __name__ == "__main__":
    main()
