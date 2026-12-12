import os as _os; LCBF_ROOT = _os.environ.get("LCBF_ROOT", _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root
"""Statistics of the v3 benchmarks that keep infeasible outcomes (no silent exclusion).

B1 (UA): outcome of a run = re-simulated WLC of the final incumbent if it is feasible (directly or after repair);
         an infeasible final incumbent is ranked behind every feasible run (value +inf). Reported per algorithm:
         feasible share (Wilson 95 % CI), median outcome with percentile-bootstrap 95 % CI (10,000 resamples; the CI
         bound is +inf when the resampled median is infeasible), Kruskal-Wallis across the stochastic algorithms,
         Mann-Whitney U vs NSGA-II with Holm correction, Vargha-Delaney A12 (prob. that NSGA-II is better, i.e. lower),
         Fisher exact test of the feasible share vs NSGA-II (Holm). A sensitivity variant that uses the raw
         re-simulated WLC of infeasible incumbents (v2 convention) is also reported.
B2: HV of a run with no feasible point = 0 (already), IGD of such a run = +inf (ranked last) instead of being dropped.
Output: outputs/<case>/optimisation_v3/stats_v3.json
Usage: python3 stats_v3.py CASE"""
import sys, os, json, numpy as np
from scipy.stats import kruskal, mannwhitneyu, fisher_exact
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

OUT = LCBF_ROOT + "/outputs"; CASE = sys.argv[1]; OD = os.path.join(OUT, CASE.lower(), "optimisation_v3")
RNG = np.random.default_rng(2026)


def a12(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(((a[:, None] < b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (len(a) * len(b)))


def boot_median(x, n=10000):
    x = np.asarray(x, float); idx = RNG.integers(0, len(x), (n, len(x))); m = np.median(x[idx], axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def tests(col, base="NSGA-II"):
    algs = list(col); kw = kruskal(*[col[a] for a in algs]); others = [a for a in algs if a != base]
    p = [mannwhitneyu(col[base], col[a], alternative="two-sided").pvalue for a in others]; h = multipletests(p, method="holm")[1]
    return float(kw.pvalue), {a: dict(p=float(pp), holm_p=float(hh), A12_base_better=a12(col[base], col[a])) for a, pp, hh in zip(others, p, h)}


def main():
    out = {}
    b1 = json.load(open(os.path.join(OD, "b1_results.json"))); runs = b1["UA"]["runs"]
    stoch = [a for a in ("NSGA-II", "GA", "DE", "PSO", "SA", "Random") if a in runs]
    col, raw, feas = {}, {}, {}
    for a in stoch:
        Q = [q for q in runs[a] if "phys" in q]
        col[a] = np.array([q["final_WLC"] if q.get("final_WLC") is not None else np.inf for q in Q])
        raw[a] = np.array([q["final_WLC"] if q.get("final_WLC") is not None else q["phys"]["WLC"] for q in Q])
        feas[a] = np.isfinite(col[a])
    kw, pair = tests(col); kw_raw, pair_raw = tests(raw)
    fis = [fisher_exact([[feas["NSGA-II"].sum(), (~feas["NSGA-II"]).sum()], [feas[a].sum(), (~feas[a]).sum()]])[1] for a in stoch if a != "NSGA-II"]
    fh = multipletests(fis, method="holm")[1] if fis else []
    summ = {}
    for a in stoch:
        f = feas[a]; lo, hi = proportion_confint(f.sum(), len(f), method="wilson")
        summ[a] = dict(n=len(f), feasible=int(f.sum()), feasible_share=float(f.mean()), feasible_ci95=[float(lo), float(hi)],
                       median=float(np.median(col[a])), median_ci95=boot_median(col[a]), best=float(col[a].min()),
                       mean_feasible=float(col[a][f].mean()) if f.any() else None)
    for a, p in zip([a for a in stoch if a != "NSGA-II"], fh): summ[a]["fisher_holm_p_feasible"] = float(p)
    for k in ("DIRECT", "Gurobi_UA", "Gurobi_plain"):
        if k in runs and runs[k] and "phys" in runs[k][0]:
            q = runs[k][0]; v = q.get("final_WLC")
            summ[k] = dict(n=1, feasible=int(v is not None), outcome=float(v) if v is not None else None,
                           rank_among_NSGA_runs=float(np.mean(col["NSGA-II"] < (v if v is not None else np.inf))))
    out["B1"] = dict(kruskal_p=kw, pairwise=pair, summary=summ, sensitivity_raw_WLC=dict(kruskal_p=kw_raw, pairwise=pair_raw),
                     note="infeasible final incumbents ranked last (+inf); sensitivity uses their raw re-simulated WLC")
    fn = os.path.join(OD, "b2_results.json")
    if os.path.exists(fn):
        b2 = json.load(open(fn)); ps = b2["per_seed"]
        hv = {a: np.array(ps[a]["HV"], float) for a in ps}; ig = {a: np.array([np.inf if q is None else q for q in ps[a]["IGD"]], float) for a in ps}
        kh, ph = tests({a: -hv[a] for a in hv}); ki, pi = tests(ig)
        out["B2"] = dict(HV=dict(kruskal_p=kh, pairwise=ph, median={a: float(np.median(hv[a])) for a in hv}, median_ci95={a: boot_median(hv[a]) for a in hv}),
                         IGD=dict(kruskal_p=ki, pairwise=pi, median={a: float(np.median(ig[a])) for a in ig}, n_no_feasible={a: int(np.isinf(ig[a]).sum()) for a in ig}),
                         note="HV pairwise tests on -HV so that A12_base_better is the probability of a larger NSGA-II hypervolume")
    json.dump(out, open(os.path.join(OD, "stats_v3.json"), "w"), indent=1, default=float)
    print(json.dumps({a: (s.get("feasible"), round(s.get("median", 0), 1) if s.get("median") is not None else None) for a, s in summ.items()}))


if __name__ == "__main__":
    main()
