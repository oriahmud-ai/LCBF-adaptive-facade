"""Xi'an: additional temporal out-of-sample tests of the calibrated model (2022 monthly utility electricity).
Uses the emulator, likelihood and MCMC of recal_xian_v3.py unchanged, for all four weather/COP variants.
  (a) leave-one-season-out: DJF, MAM, JJA, SON each predicted from the other nine months;
  (b) h-block cross-validation: month k predicted from a calibration that also excludes months k-1 and k+1
      (removes leakage through month-to-month autocorrelation of weather and occupancy);
  (c) forward chaining: calibrate on Jan..k and predict the next month and the rest of the year, k = 6..11.
Every result is reported, whether or not it meets ASHRAE Guideline 14 (monthly CV(RMSE) <= 15 %, |NMBE| <= 5 %).
Output: outputs/xian/recal_v3/recal_v5_temporal.json"""
import os, sys, json, time, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import recal_xian_v3 as X

def one(wk, cm):
        t0 = time.time(); wf = X.W0 if wk == "W0" else X.W1
        if True:
            runs = X.runs_for(wk)
            me, _ = X.setup_model(runs, wf, cm); v = {}
            seasons = dict(DJF=[11, 0, 1], MAM=[2, 3, 4], JJA=[5, 6, 7], SON=[8, 9, 10])
            p, lo, hi = np.zeros(12), np.zeros(12), np.zeros(12)
            for nm, te in seasons.items():
                ch, _ = X.mcmc(me, np.array([i for i in range(12) if i not in te]), 3000); a, b, c = X.predict(me, ch)
                p[te], lo[te], hi[te] = a[te], b[te], c[te]
            v["leave_one_season_out"] = X.metr(p, lo, hi, np.arange(12)); v["leave_one_season_out_pred"] = p.tolist()
            p, lo, hi = np.zeros(12), np.zeros(12), np.zeros(12)
            for k in range(12):
                ex = {(k - 1) % 12, k, (k + 1) % 12}
                ch, _ = X.mcmc(me, np.array([i for i in range(12) if i not in ex]), 3000); a, b, c = X.predict(me, ch)
                p[k], lo[k], hi[k] = a[k], b[k], c[k]
            v["hblock_1"] = X.metr(p, lo, hi, np.arange(12)); v["hblock_1_pred"] = p.tolist()
            fc = {}; p1, l1, h1 = [], [], []
            for k in range(6, 12):
                ch, _ = X.mcmc(me, np.arange(k), 3000); a, b, c = X.predict(me, ch)
                p1.append(a[k]); l1.append(b[k]); h1.append(c[k])
                fc[f"Jan-{k}"] = X.metr(a, b, c, np.arange(k, 12))
            idx = np.arange(6, 12); P = np.zeros(12); L = np.zeros(12); H = np.zeros(12); P[idx], L[idx], H[idx] = p1, l1, h1
            v["forward_one_step"] = X.metr(P, L, H, idx); v["forward_rest_of_year"] = fc
            v["time_s"] = time.time() - t0
            json.dump(v, open(os.path.join(X.OD, f"recal_v5_temporal_{wk}_{cm}.json"), "w"), indent=1, default=float)
            print(wk, cm, {k: (round(v[k]["CVRMSE"], 1), round(v[k]["NMBE"], 1), round(v[k]["coverage95"], 2)) for k in ("leave_one_season_out", "hblock_1", "forward_one_step")}, flush=True)
def merge():
    out = {"note": __doc__}
    for k in ("W0_C0", "W0_C1", "W1_C0", "W1_C1"):
        fn = os.path.join(X.OD, f"recal_v5_temporal_{k}.json")
        if os.path.exists(fn): out[k] = json.load(open(fn))
    json.dump(out, open(os.path.join(X.OD, "recal_v5_temporal.json"), "w"), indent=1, default=float); print(list(out))

if __name__ == "__main__":
    # usage: recal_xian_v5.py W0 C0  (one variant; run the four in parallel)  |  recal_xian_v5.py merge
    if sys.argv[1] == "merge": merge()
    else: one(sys.argv[1], sys.argv[2])
