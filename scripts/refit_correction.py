"""Refit the correction from the stored EnergyPlus runs, selecting the learner per output by 5-fold CV (GP / ridge / boosted
trees), as stated in the original framework; the hold-out designs are only used after the learners are frozen."""
import sys, os, json, pickle, warnings, numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from lcbf_mc import stats, OUT
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as Ck
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_predict, KFold
CASE = sys.argv[1]; OD = os.path.join(OUT, CASE.lower(), "correction")
R = json.load(open(os.path.join(OD, "correction_runs.json"))); TR, TE = R["train"], R["test"]
X = np.array([r["feat"] for r in TR]); sx = StandardScaler().fit(X); Xt = sx.transform(np.array([r["feat"] for r in TE]))
def cands(d):
    return {"GP_Matern52_ARD": GaussianProcessRegressor(Ck(1.0) * Matern(length_scale=np.ones(d), nu=2.5) + WhiteKernel(1e-2), normalize_y=True, n_restarts_optimizer=3, random_state=0),
            "Ridge": Ridge(alpha=1.0), "GBT": GradientBoostingRegressor(random_state=0)}
gp = dict(sx=sx); cv = {}; res = {}
for k in ("heat", "cool"):
    y = np.array([r[f"ep_{k}"] - r[f"rc_{k}"] for r in TR]); ytrue = np.array([r[f"ep_{k}"] for r in TR]); rc = np.array([r[f"rc_{k}"] for r in TR])
    sc = {n: stats.gof(rc + cross_val_predict(m, sx.transform(X), y, cv=KFold(5, shuffle=True, random_state=0)), ytrue)["CVRMSE"] for n, m in cands(X.shape[1]).items()}
    best = min(sc, key=sc.get); cv[k] = dict(sc, selected=best)
    gp[k] = cands(X.shape[1])[best].fit(sx.transform(X), y)
    ep = np.array([r[f"ep_{k}"] for r in TE]); rct = np.array([r[f"rc_{k}"] for r in TE]); corr = rct + gp[k].predict(Xt)
    res[k] = dict(rc=stats.gof(rct, ep), corrected=stats.gof(corr, ep), kendall_rc=stats.kendall(rct, ep), kendall_corr=stats.kendall(corr, ep), ep_mean=float(ep.mean()))
ep = np.array([r["ep_heat"] + r["ep_cool"] for r in TE]); rct = np.array([r["rc_heat"] + r["rc_cool"] for r in TE])
corr = rct + gp["heat"].predict(Xt) + gp["cool"].predict(Xt)
res["total"] = dict(rc=stats.gof(rct, ep), corrected=stats.gof(corr, ep), kendall_rc=stats.kendall(rct, ep), kendall_corr=stats.kendall(corr, ep), ep_mean=float(ep.mean()))
gp["cv"] = cv; pickle.dump(gp, open(os.path.join(OD, "gp_correction.pkl"), "wb"))
d = json.load(open(os.path.join(OD, "correction_results.json"))); d.update(cv=cv, holdout=res); json.dump(d, open(os.path.join(OD, "correction_results.json"), "w"), indent=1, default=float)
print(CASE, {k: v["selected"] for k, v in cv.items()}, {k: (round(v["rc"]["CVRMSE"], 2), round(v["rc"]["NMBE"], 2), round(v["corrected"]["CVRMSE"], 2), round(v["corrected"]["NMBE"], 2), round(v["kendall_corr"], 3)) for k, v in res.items()})
