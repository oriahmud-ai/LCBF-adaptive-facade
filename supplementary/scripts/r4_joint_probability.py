"""R4: joint probability of simultaneous improvement (Eq. 22), from the archived Monte Carlo samples
(outputs/<case>/uncertainty_v3/mc_samples.npz; N = 10,000 joint draws, common random numbers across designs).
Events for design x against D0 in the SAME sample s:
  E : B6(x) < B6(D0)      reduction of carbon-weighted net imported electricity (all buildings are all-electric and both
                          designs share the sample's grid pathway, so the sign equals that of sum_t EF_t dE_t)
  C : WLC(x) < WLC(D0)    whole-life carbon reduction (reported scope)
  D : UDI(x) >= 0.50      acceptable daylight availability (also reported: UDI(x) >= UDI(D0), daylight not reduced)
  G : fglare(x) <= max(0.05, fglare(D0))   glare limit of Eq. (12)
  O : H_oh(x) <= H_oh(D0) overheating limit of Eq. (12)
  S : beta >= 3.8         holds in every sample by construction (the frame is redesigned for the sample's wind/model draws)
P_joint is the share of samples in which all events hold; it is compared with the product of the marginals, which would
be correct only under independence. Bootstrap 95% CIs (2,000 resamples). Dependence: phi coefficients between events and
Spearman correlations between the continuous margins."""
from common import *
from scipy.stats import spearmanr
rng = np.random.default_rng(7)
UDI_MIN = 0.50   # acceptable daylight availability: UDI(100-2000 lx) in at least half of the occupied daylit hours (A)
res = {}
for case in CASES:
    d = np.load(f"{OUT}/{case.lower()}/uncertainty_v3/mc_samples.npz", allow_pickle=True)
    designs = sorted({k.split("__")[0] for k in d.files if "__" in k} - {"D0", "theta"})
    r = {}
    for k in designs:
        ev = {"E": d[f"{k}__B6"] < d["D0__B6"], "C": d[f"{k}__WLC"] < d["D0__WLC"], "D": d[f"{k}__UDI"] >= UDI_MIN,
              "G": d[f"{k}__fglare"] <= np.maximum(0.05, d["D0__fglare"]), "O": d[f"{k}__overheat_h"] <= d["D0__overheat_h"] + 1e-9}
        ev["S"] = np.ones_like(ev["E"])
        D_rel = d[f"{k}__UDI"] >= d["D0__UDI"] - 1e-12
        J = np.all(np.vstack(list(ev.values())), 0); marg = {e: float(v.mean()) for e, v in ev.items()}
        prod = float(np.prod(list(marg.values())))
        boots = [J[rng.integers(0, len(J), len(J))].mean() for _ in range(2000)]
        # energy+carbon only, and comfort only
        JEC = ev["E"] & ev["C"]; JIEQ = ev["D"] & ev["G"] & ev["O"]
        names = list(ev)
        phi = {}
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b_ = ev[names[i]].astype(float), ev[names[j]].astype(float)
                if a.std() > 0 and b_.std() > 0: phi[names[i] + names[j]] = float(np.corrcoef(a, b_)[0, 1])
        cont = {"dB6": d[f"{k}__B6"] - d["D0__B6"], "dWLC": d[f"{k}__WLC"] - d["D0__WLC"], "dUDI": d[f"{k}__UDI"] - d["D0__UDI"],
                "dfglare": d[f"{k}__fglare"] - d["D0__fglare"], "dHoh": d[f"{k}__overheat_h"] - d["D0__overheat_h"]}
        sp = {}
        cn = list(cont)
        for i in range(len(cn)):
            for j in range(i + 1, len(cn)):
                if np.std(cont[cn[i]]) > 0 and np.std(cont[cn[j]]) > 0: sp[cn[i] + "~" + cn[j]] = float(spearmanr(cont[cn[i]], cont[cn[j]])[0])
        J_rel = J & D_rel
        by_scen = {str(s): float(J[d["scen"] == s].mean()) for s in np.unique(d["scen"])}
        by_scen_C = {str(s): float(ev["C"][d["scen"] == s].mean()) for s in np.unique(d["scen"])}
        r[k] = dict(marginals=marg, P_joint=float(J.mean()), P_joint_CI=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                    product_of_marginals=prod, ratio_joint_to_product=float(J.mean() / prod) if prod > 0 else None,
                    P_joint_daylight_not_reduced=float(J_rel.mean()), P_UDI_not_reduced=float(D_rel.mean()), P_energy_and_carbon=float(JEC.mean()), P_indoor_environment=float(JIEQ.mean()), phi=phi, spearman=sp,
                    P_joint_by_grid=by_scen, P_C_by_grid=by_scen_C,
                    dWLC_pct_quantiles=[float(q) for q in np.percentile(100 * cont["dWLC"] / d["D0__WLC"], [5, 25, 50, 75, 95])])
        print(case, k, "marg", {e: round(v, 3) for e, v in marg.items()}, "Pjoint %.3f [%.3f,%.3f] prod %.3f  P(E&C) %.3f P(IEQ) %.3f" % (
            J.mean(), *r[k]["P_joint_CI"], prod, JEC.mean(), JIEQ.mean()), "byGrid", by_scen)
    res[case] = r
json.dump(res, open("results/r4_joint_probability.json", "w"), indent=1, default=float)
