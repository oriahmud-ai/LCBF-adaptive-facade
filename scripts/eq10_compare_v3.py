"""Eq. (10): revised per-actuator smoothness L1 vs the original aggregate-then-difference form L1_agg.

Data (all physics evaluations, no surrogate):
  * dataset_b4_1200.csv  1,200 LHS designs of the adaptive-retrofit sub-space (EC + louvres fixed on) evaluated with the
                         full chain: WLC, LCC, constraints, L1, L1_agg, L2, L2_agg, ec_changes, ec_magnitude, louvre_moves
  * control_records.json per-facade EC switches and louvre moves of the B4 incumbents (hourly records)
Analyses:
  1. agreement of the two forms: Spearman / Kendall rank correlation, share of designs with L1_agg < L1 (cancellation),
     and the cancelled fraction 1 - L1_agg/L1
  2. selection rule (14) applied to the feasible physics designs with each form: selected design, its WLC, L1, switching
     counts, and whether the two forms select the same design, for alpha in {0,1,2,5,10} %
  3. carbon-switching trade-off on the feasible non-dominated set of (WLC, L1)
  4. per-facade EC switching counts / louvre moves of the incumbents; area weights
  5. durability: annual EC cycles x service life against the cycle range reported in laboratory tests (Padilla et al.
     2023, ACS Appl. Opt. Mater.) is NOT converted into a life estimate here, because device-level cycling data for the
     glazing product are not available; the expected cycle count over the service life is reported instead.
Usage: python3 eq10_compare_v3.py CASE   ->  outputs/<case>/optimisation_v3/eq10_compare.json"""
import sys, os, json, numpy as np, pandas as pd
from scipy.stats import spearmanr, kendalltau
sys.path.insert(0, os.path.dirname(__file__))
CASE = sys.argv[1]; sys.argv = [sys.argv[0], CASE]
import optimise_v3 as O

OD = O.OD


def nondom(F):
    keep = np.ones(len(F), bool)
    for i in range(len(F)):
        if keep[i]:
            dom = (F <= F[i]).all(1) & (F < F[i]).any(1)
            if dom.any(): keep[i] = False
    return keep


def main():
    df = pd.read_csv(os.path.join(OD, "dataset_b4_1200.csv")); x0, r0, ra = O.ref(); lim = O.limits(r0, ra["LCC"])
    feas = np.array([O.feasible(df.iloc[i].to_dict(), lim) for i in range(len(df))])
    out = dict(case=CASE, n=len(df), n_feasible=int(feas.sum()))
    L1, La = df["L1"].values, df["L1_agg"].values
    rho = spearmanr(L1, La); tau = kendalltau(L1, La)
    canc = 1 - La / np.where(L1 > 0, L1, np.nan)
    out["agreement"] = dict(spearman=float(rho.correlation), spearman_p=float(rho.pvalue), kendall=float(tau.correlation),
                            share_agg_below_revised=float(np.mean(La < L1 - 1e-9)), cancelled_fraction_mean=float(np.nanmean(canc)),
                            cancelled_fraction_p95=float(np.nanpercentile(canc, 95)), L1_mean=float(L1.mean()), L1_agg_mean=float(La.mean()))
    for k in ("ec_changes", "louvre_moves", "ec_magnitude"):
        if k in df: out["agreement"][f"spearman_L1_{k}"] = float(spearmanr(L1, df[k]).correlation); out["agreement"][f"spearman_L1agg_{k}"] = float(spearmanr(La, df[k]).correlation)
    sel = {}
    D = df[feas].reset_index(drop=True)
    if len(D):
        wmin = D["WLC"].min()
        for a in (0.0, 0.01, 0.02, 0.05, 0.10):
            S = D[D["WLC"] <= (1 + a) * wmin]
            ir, ia = int(S["L1"].idxmin()), int(S["L1_agg"].idxmin())
            pick = lambda i: dict(WLC=float(D.at[i, "WLC"]), L1=float(D.at[i, "L1"]), L1_agg=float(D.at[i, "L1_agg"]), ec_changes=int(D.at[i, "ec_changes"]),
                                  louvre_moves=int(D.at[i, "louvre_moves"]), ec_magnitude=float(D.at[i, "ec_magnitude"]) if "ec_magnitude" in D else None)
            sel[str(a)] = dict(n_candidates=len(S), revised=pick(ir), original=pick(ia), same_design=bool(ir == ia),
                               L1_penalty_of_original_pct=float(100 * (D.at[ia, "L1"] / max(D.at[ir, "L1"], 1e-12) - 1)),
                               ec_changes_diff=int(D.at[ia, "ec_changes"] - D.at[ir, "ec_changes"]))
        F = D[["WLC", "L1"]].values; nd = nondom(F); P = D[nd].sort_values("WLC")
        out["front"] = dict(n=int(nd.sum()), WLC=P["WLC"].tolist(), L1=P["L1"].tolist(), ec_changes=P["ec_changes"].tolist(), louvre_moves=P["louvre_moves"].tolist())
        if len(P) > 1:
            out["front"]["L1_reduction_pct_at_WLC_plus_1pct"] = float(100 * (1 - P[P.WLC <= 1.01 * P.WLC.min()]["L1"].min() / P.iloc[0]["L1"]))
            out["front"]["L1_reduction_pct_at_WLC_plus_5pct"] = float(100 * (1 - P[P.WLC <= 1.05 * P.WLC.min()]["L1"].min() / P.iloc[0]["L1"]))
    out["selection"] = sel
    fn = os.path.join(OD, "control_records.json")
    if os.path.exists(fn):
        cr = json.load(open(fn))["designs"]
        out["incumbents"] = {a: dict(feasible=d["feasible"], WLC=d["phys"]["WLC"], L1=d["phys"].get("L1"), L1_agg=d["phys"].get("L1_agg"),
                                     ec_switches_per_facade=d["switches"], louvre_moves_per_facade=d["louvre_moves"]) for a, d in cr.items()}
        # expected EC cycles over the service life of the glazing (one cycle = clear -> tinted -> clear, i.e. 2 changes)
        out["ec_cycles_30a"] = {a: {f: n * 30 / 2 for f, n in d["switches"].items()} for a, d in cr.items()}
    json.dump(out, open(os.path.join(OD, "eq10_compare.json"), "w"), indent=1, default=float)
    print(json.dumps(dict(agreement=out["agreement"], selection={k: (v["same_design"], round(v["L1_penalty_of_original_pct"], 1)) for k, v in sel.items()}), indent=1))


if __name__ == "__main__":
    main()
