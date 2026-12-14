"""R2: energy-comfort-carbon interaction analysis on the archived full-physics design datasets (typical-year weather):
outputs/<case>/optimisation_v3/dataset_1200.csv (1,200 Latin-hypercube designs, each evaluated with Eqs. 2-10).
(a) Spearman rank correlations between the performance indicators, oriented so that a positive value means the two
    indicators improve together (complementary) and a negative value that one improves while the other worsens (competing);
(b) variance-based (Sobol) first-order, total and second-order indices of every indicator with respect to the design and
    control variables, computed on a gradient-boosted surrogate fitted to the 1,200 physics designs (5-fold CV R2 reported);
    Saltelli sampling (N = 2,048), binary variables thresholded at 0.5 of a uniform input. ST - S1 measures interaction.
Note: lighting power follows a fixed schedule in the physics chain (no daylight-linked dimming), so lighting electricity is
constant across designs; its daylight dependence is examined separately in R5."""
from common import *
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_score, KFold
from SALib.sample import sobol as saltelli  # Saltelli scheme (SALib >= 1.5 name)
from SALib.analyze import sobol
IND = [("heat_kwh_m2", "Heating load", -1), ("cool_kwh_m2", "Cooling load", -1), ("eui_kwh_m2", "Delivered electricity (EUI)", -1),
       ("pv_kwh_m2", "PV generation", 1), ("solar_gain_proxy", "Solar gain proxy", 0), ("EMB", "Embodied (A1-A5+B4+C)", -1), ("B6", "Operational carbon B6", -1),
       ("WLC", "Whole-life carbon", -1), ("UDI", "Daylight (UDI)", 1), ("fglare", "Glare exposure", -1), ("overheat_h", "Overheating hours", -1), ("L1", "Actuator movement L1", -1)]
res = {}
for case in CASES:
    CS.EPW[case] = HIST[case]; b, _, _ = CS.setup(case); spec = M.var_spec(b)
    names = [s[0] for s in spec]; bounds = [[s[1], s[2]] for s in spec]; types = [s[3] for s in spec]
    d = pd.read_csv(f"{OUT}/{case.lower()}/optimisation_v3/dataset_1200.csv")
    d["EMB"] = d["upfront"] + d["B4"] + d["C"]
    # solar gains are not archived; the cooling-minus-heating load balance is used only as an ordering proxy and is
    # excluded from the correlation matrix (kept for transparency as 0-direction)
    d["solar_gain_proxy"] = d["cool_kwh_m2"] - d["heat_kwh_m2"]
    inds = [i for i in IND if i[2] != 0]
    n = len(inds); R = np.zeros((n, n)); Pv = np.zeros((n, n))
    for i, (a, _, sa) in enumerate(inds):
        for j, (bb, _, sb) in enumerate(inds):
            if d[a].std() < 1e-12 or d[bb].std() < 1e-12: R[i, j] = np.nan; continue
            rho, p = spearmanr(d[a] * sa, d[bb] * sb); R[i, j] = rho; Pv[i, j] = p
    # Sobol on surrogates
    X = d[names].values
    prob = dict(num_vars=len(names), names=names, bounds=[[0, 1]] * len(names))
    U = saltelli.sample(prob, 2048, calc_second_order=True, seed=1, scramble=False)
    Xs = np.array([[ (bounds[k][0] + u[k] * (bounds[k][1] - bounds[k][0])) if types[k] == "r" else float(u[k] >= 0.5) for k in range(len(names))] for u in U])
    sob = {}
    for col, lab, _ in inds:
        y = d[col].values
        if np.std(y) < 1e-9: continue
        m = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=31, random_state=0)
        r2 = cross_val_score(m, X, y, cv=KFold(5, shuffle=True, random_state=0), scoring="r2").mean()
        m.fit(X, y); Y = m.predict(Xs)
        Si = sobol.analyze(prob, Y, calc_second_order=True, seed=1, print_to_console=False)
        S2 = np.nan_to_num(Si["S2"]); pairs = [(names[i], names[j], float(S2[i, j]), float(Si["S2_conf"][i, j])) for i in range(len(names)) for j in range(i + 1, len(names))]
        pairs.sort(key=lambda t: -t[2])
        sob[col] = dict(label=lab, cv_R2=float(r2), S1=dict(zip(names, map(float, Si["S1"]))), ST=dict(zip(names, map(float, Si["ST"]))),
                        S1_conf=dict(zip(names, map(float, Si["S1_conf"]))), ST_conf=dict(zip(names, map(float, Si["ST_conf"]))),
                        sum_S1=float(np.sum(Si["S1"])), interaction_share=float(1 - np.sum(Si["S1"])), top_S2=pairs[:5],
                        S2_matrix=S2.tolist())
        print(case, col, "R2=%.3f sumS1=%.2f" % (r2, np.sum(Si["S1"])), "top ST:", sorted(sob[col]["ST"].items(), key=lambda t: -t[1])[:3], "top S2:", pairs[:2], flush=True)
    res[case] = dict(indicators=[(a, l) for a, l, _ in inds], spearman=R.tolist(), spearman_p=Pv.tolist(), names=names, sobol=sob, n=len(d))
json.dump(res, open("results/r2_interactions.json", "w"), indent=1, default=float)
