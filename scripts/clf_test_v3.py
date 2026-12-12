"""Independent feasibility testing of the frozen classifiers and UA constraints on a large new physics sample.

The 200-design test partition holds only 5-61 feasible designs, too few for stable recall/precision. Here 5,000 new
Latin-hypercube designs (seed 2027, never used for training, selection or calibration) are evaluated with the full
physics chain and labelled by the constraints of Eq. (12). Reported for the original and the revised classifier:
ROC-AUC, PR-AUC, Brier score, precision, recall, F1, confusion matrix, threshold sweep, bootstrap 95 % CIs; and for the
constraint screens (plain, conformal margins only, margins + classifier): violation rate, missed-feasible rate and the
WLC of the best feasible design that each screen would exclude (does uncertainty-awareness exclude low-carbon designs?).
Usage: python3 clf_test_v3.py CASE [N]  ->  outputs/<case>/optimisation_v3/clf_independent_test.json"""
import sys, os, json, time, pickle, numpy as np
CASE = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
sys.argv = [sys.argv[0], CASE]
sys.path.insert(0, os.path.dirname(__file__))
import optimise_v3 as O
import __main__; __main__.RS = O.RS
from scipy.stats import qmc
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, confusion_matrix


def main():
    b = O.ctx().b; lo, hi = O.M.bounds(b); names, _ = O.names_types(); x0, r0, ra = O.ref(); lim = O.limits(r0)
    fn = os.path.join(O.OD, "clf_test_designs.json")
    if os.path.exists(fn): D = json.load(open(fn)); V = np.array(D["V"]); R = D["R"]
    else:
        V = lo + qmc.LatinHypercube(d=len(lo), seed=2027).random(N) * (hi - lo); t0 = time.time()
        R = [{k: r[k] for k in ("WLC", "LCC", "fglare", "overheat_h", "UDI")} for r in O.pmap(O.phys, list(V))]
        json.dump(dict(V=V.tolist(), R=R, t_s=time.time() - t0), open(fn, "w"))
    y = np.array([O.feasible(r, lim) for r in R]).astype(int); W = np.array([r["WLC"] for r in R])
    su = pickle.load(open(os.path.join(O.OD, "surrogates.pkl"), "rb")); rng = np.random.default_rng(5)
    out = dict(case=CASE, n=len(y), n_feasible=int(y.sum()), feasible_share=float(y.mean()))

    def met(p, thr):
        yh = (p >= thr).astype(int); cm = confusion_matrix(y, yh, labels=[0, 1]); bs = []
        for _ in range(1000):
            i = rng.integers(0, len(y), len(y))
            if 0 < y[i].sum() < len(i): bs.append([precision_score(y[i], yh[i], zero_division=0), recall_score(y[i], yh[i], zero_division=0), f1_score(y[i], yh[i], zero_division=0), roc_auc_score(y[i], p[i])])
        ci = np.percentile(np.array(bs), [2.5, 97.5], axis=0).T.tolist() if bs else None
        return dict(threshold=float(thr), AUC=float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None, PR_AUC=float(average_precision_score(y, p)) if y.sum() else None,
                    brier=float(brier_score_loss(y, p)), precision=float(precision_score(y, yh, zero_division=0)), recall=float(recall_score(y, yh, zero_division=0)),
                    F1=float(f1_score(y, yh, zero_division=0)), confusion=dict(TN=int(cm[0, 0]), FP=int(cm[0, 1]), FN=int(cm[1, 0]), TP=int(cm[1, 1])),
                    ci95=dict(zip(["precision", "recall", "F1", "AUC"], ci)) if ci else None,
                    sweep=[dict(thr=float(t), precision=float(precision_score(y, (p >= t).astype(int), zero_division=0)), recall=float(recall_score(y, (p >= t).astype(int), zero_division=0)),
                                F1=float(f1_score(y, (p >= t).astype(int), zero_division=0)), predicted_feasible=float((p >= t).mean())) for t in np.round(np.arange(0.05, 0.96, 0.05), 2)])
    p0 = su["clf_original"].predict_proba(V)[:, 1] if su.get("clf_original") is not None else None
    p1 = su["clf"].predict_proba(V)[:, 1] if su.get("clf") is not None else None
    np.savez(os.path.join(O.OD, "clf_test_scores.npz"), y=y, W=W, p_original=(p0 if p0 is not None else np.array([])), p_used=(p1 if p1 is not None else np.array([])), thr_used=su.get("clf_thr", np.nan))
    if p0 is not None: out["original"] = met(p0, 0.5)
    if p1 is not None: out["used_classifier"] = met(p1, su["clf_thr"])
    cons = ["fglare", "overheat_h", "LCC"]; P = {c: su["models"][c].predict(V) for c in cons}; mg = su["margins"]
    G = {c: np.array([r[c] for r in R]) for c in cons}
    out["conformal_marginal_coverage"] = {c: float((G[c] <= P[c] + mg[c]).mean()) for c in cons}
    out["conformal_joint_coverage"] = float(np.all([G[c] <= P[c] + mg[c] for c in cons], axis=0).mean())
    scr = dict(plain=np.all([P[c] <= lim[c] for c in cons], axis=0), margins=np.all([P[c] + mg[c] <= lim[c] for c in cons], axis=0))
    if p1 is not None: scr["margins_and_classifier"] = scr["margins"] & (p1 >= su["clf_thr"]); scr["classifier_only"] = p1 >= su["clf_thr"]
    best_true = float(W[y == 1].min()) if y.any() else None
    out["screens"] = {}
    for k, ok in scr.items():
        acc = ok & (y == 1)
        out["screens"][k] = dict(accepted=int(ok.sum()), violation_rate=float((ok & (y == 0)).sum() / max(ok.sum(), 1)), missed_feasible_rate=float(((~ok) & (y == 1)).sum() / max(y.sum(), 1)),
                                 best_feasible_WLC_accepted=float(W[acc].min()) if acc.any() else None, best_feasible_WLC_all=best_true,
                                 WLC_penalty_of_screen_pct=float(100 * (W[acc].min() / best_true - 1)) if acc.any() and best_true else None)
    json.dump(out, open(os.path.join(O.OD, "clf_independent_test.json"), "w"), indent=1, default=float)
    print(CASE, out["n_feasible"], {k: (round(v.get("AUC") or 0, 3), round(v["PR_AUC"] or 0, 3), round(v["recall"], 2), round(v["precision"], 2)) for k, v in out.items() if isinstance(v, dict) and "AUC" in v},
          {k: (v["accepted"], round(v["violation_rate"], 3), round(v["missed_feasible_rate"], 3), v["WLC_penalty_of_screen_pct"]) for k, v in out["screens"].items()})


if __name__ == "__main__":
    main()
