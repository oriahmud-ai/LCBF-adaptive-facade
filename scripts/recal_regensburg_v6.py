"""Regensburg r3: electrical-versus-thermal measurement boundary with a weather-dependent heat-pump/chiller efficiency.

Structures S0-S6 (recal_regensburg_v3.py) convert thermal energy to electricity with a constant COP or not at all.
If the metered quantity is electricity (boundary H2), a constant COP removes the month-to-month variation of
efficiency with outdoor temperature, which changes the monthly shape, not only the level. S7 tests this:
  COP_h(t) = eta_h * T_sink,h / (T_sink,h - T_o(t)),   T_sink,h in {308.15, 318.15} K (35 / 45 degC supply)
  EER_c(t) = eta_c * T_evap / (T_o(t) - T_evap),       T_evap = 280.15 K (7 degC chilled water), T_o >= T_evap + 5 K
  clipped to [1.2, 7]; eta_h, eta_c Carnot efficiencies in {0.30, 0.40, 0.50} (typical air-source units 0.3-0.5).
S8 is the thermal boundary H1 (COP = 1) with distribution/standby losses proportional to the operating hours of the
season (constant share of the monthly load plus a fixed monthly standby term).
Calibration on one year, validation on the other (both directions), same cached 100 EnergyPlus runs per year and
same changeover / part-cooling grid as S4-S6. Output: outputs/regensburg/recal_v3/recal_v6_boundary.json"""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import recal_regensburg_v3 as R3
from lcbf_mc.weather import read_epw
from lcbf_mc import stats

Y = (2017, 2018)
TO = {y: read_epw(R3.epw(y))[1].tdb.values[:8760].astype(float) for y in Y}


def monthly_v6(h, c, y, s, T):
    hm = T[y] < s["T_hl"]; cm = T[y] > s["T_cl"]
    k = max(1, int(round(s["f_c"] * h.shape[1]))); order = np.argsort(-c.sum(0)); cz = np.zeros(h.shape[1]); cz[order[:k]] = 1.0
    H = h.sum(1) * hm; C = (c * cz).sum(1) * cm; To = TO[y] + 273.15
    if s["kind"] == "S7":
        coph = np.clip(s["eta_h"] * s["Tsink"] / np.maximum(s["Tsink"] - To, 5.0), 1.2, 7.0)
        eer = np.clip(s["eta_c"] * 280.15 / np.maximum(To - 280.15, 5.0), 1.2, 7.0)
        H = H / coph; C = C / eer
    else:   # S8: thermal boundary with seasonal distribution/standby losses
        H = H * (1 + s["loss"]) + hm * s["standby"]; C = C * (1 + s["loss"]) + cm * s["standby"]
    return np.bincount(R3.MON[y] - 1, H, 12), np.bincount(R3.MON[y] - 1, C, 12)


def grid():
    base = [dict(T_hl=a, T_cl=c, f_c=f) for a in (12, 14, 16) for c in (14, 16, 18, 20) for f in (0.2, 0.33, 0.5, 1.0)]
    g7 = [dict(b, kind="S7", eta_h=eh, eta_c=ec, Tsink=ts) for b in base for eh in (0.3, 0.4, 0.5) for ec in (0.3, 0.4, 0.5) for ts in (308.15, 318.15)]
    g8 = [dict(b, kind="S8", loss=l, standby=sb) for b in base for l in (0.0, 0.1, 0.2) for sb in (0.0, 0.5, 1.0, 2.0)]   # standby kW
    return {"S7_H2_weather_COP": g7, "S8_H1_distribution_standby": g8}


def ashrae(g): return bool(abs(g["NMBE"]) <= 5 and g["CVRMSE"] <= 15)


def seasonal(mh, mc, y):
    w = [1, 2, 3, 10, 11, 12]; s_ = [5, 6, 7, 8, 9]
    mh_o, mc_o = R3.M[y]
    return dict(heat=100 * (np.array(mh)[np.array(w) - 1].sum() - np.array(mh_o)[np.array(w) - 1].sum()) / np.array(mh_o)[np.array(w) - 1].sum(),
                cool=100 * (np.array(mc)[np.array(s_) - 1].sum() - np.array(mc_o)[np.array(s_) - 1].sum()) / np.array(mc_o)[np.array(s_) - 1].sum())


def main():
    Rr = R3.load_runs(); T = {y: R3.trm(y) for y in Y}; out = {}
    for nm, G in grid().items():
        res = {}
        for cal, val in ((2017, 2018), (2018, 2017)):
            best = None
            for s in G:
                for i in range(100):
                    v = R3.obj(*monthly_v6(*Rr[(i, cal)][:2], cal, s, T), cal)
                    if best is None or v < best[0]: best = (v, i, s)
            v, i, s = best; r = dict(structural=s, lhs_index=i, physical=dict(zip(R3.NAMES, (R3.LO + R3.U[i] * (R3.HI - R3.LO)).tolist())))
            for y in Y:
                mh, mc = monthly_v6(*Rr[(i, y)][:2], y, s, T); g = R3.full_gof(mh, mc, y)
                r[str(y)] = dict(heat={q: g["heat"][q] for q in ("NMBE", "CVRMSE", "R2")}, cool={q: g["cool"][q] for q in ("NMBE", "CVRMSE", "R2")},
                                 ashrae_heat=ashrae(g["heat"]), ashrae_cool=ashrae(g["cool"]), pred_heat=mh.tolist(), pred_cool=mc.tolist())
            r["validation_year"] = val; res[f"cal{cal}"] = r
            vv = r[str(val)]; print(nm, f"cal {cal} -> val {val}: heat CV {vv['heat']['CVRMSE']:.1f} NMBE {vv['heat']['NMBE']:.1f} | cool CV {vv['cool']['CVRMSE']:.1f} NMBE {vv['cool']['NMBE']:.1f}", flush=True)
        out[nm] = res
    out["note"] = "Out-of-sample monthly metrics are those of the validation year; calibration metrics are in-sample."
    json.dump(out, open(os.path.join(R3.OD, "recal_v6_boundary.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
