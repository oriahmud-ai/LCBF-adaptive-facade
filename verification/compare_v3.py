"""Compare Stata 18 and MATLAB R2026a v3 verification logs with the Python reference values."""
import re, json, csv
R = json.load(open("stata_v3/python_reference.json"))
L = open("results_v3/results_stata_v3_log.txt").read().split("\n")
rows = []; case = None; order = ["Harare", "Regensburg", "Xian"]; kw_seen = 0
for ln in L:
    m = re.match(r"B1 wlc_inf KW p = ([0-9.eE+-]+)", ln)
    if m:
        case = order[kw_seen]; kw_seen += 1
        rows.append(dict(software="Stata 18", case=case, quantity="B1 Kruskal–Wallis p", stata=float(m.group(1)), python=R[case]["b1"]["kruskal_p"]))
    m = re.match(r"B1 wlc_inf ranksum NSGA-II vs (\S+): p = ([0-9.eE+-]+)", ln)
    if m and case: rows.append(dict(software="Stata 18", case=case, quantity=f"B1 Mann–Whitney p NSGA-II vs {m.group(1)} (unadjusted)", stata=float(m.group(2)), python=R[case]["b1"]["pairwise"][m.group(1)]["p"]))
    m = re.match(r"B4 physics alpha (\d+)%: signrank p = ([0-9.eE+-]+|\.)", ln)
    if m and case:
        k = f"physics_{int(m.group(1)) / 100:g}"; py = R[case]["b4"].get(k, {}).get("p")
        rows.append(dict(software="Stata 18", case=case, quantity=f"B4 Wilcoxon p alpha {m.group(1)}% (Stata normal approx.; Python exact)", stata=None if m.group(2) == "." else float(m.group(2)), python=py))
    m = re.match(r"(S\d_\S+) (heat|cool): NMBE = +(\S+) +CVRMSE = +(\S+)", ln)
    if m:
        ref = R["Regensburg"][f"{m.group(1)}_{m.group(2)}"]
        for q, v in (("NMBE", m.group(3)), ("CVRMSE", m.group(4))): rows.append(dict(software="Stata 18", case="Regensburg", quantity=f"{m.group(1)} {m.group(2)} {q} 2018 (%)", stata=float(v), python=ref[q]))
    m = re.match(r"xian (W\d_C\d) LOMO: NMBE = +(\S+) +CVRMSE = +(\S+)", ln)
    if m:
        ref = R["Xian"][m.group(1)]
        for q, v in (("NMBE", m.group(2)), ("CVRMSE", m.group(3))): rows.append(dict(software="Stata 18", case="Xian", quantity=f"LOMO {m.group(1)} {q} (%)", stata=float(v), python=ref[q]))
for r in rows:
    s, p = r["stata"], r["python"]
    r["abs_diff"] = None if s is None or p is None or p != p else abs(s - p)
    r["agree"] = ("both undefined (no differences)" if (s is None and (p is None or p != p)) else
                  "same decision at 0.05" if "p" in r["quantity"].split()[-3:] or " p " in r["quantity"] else ("yes" if r["abs_diff"] is not None and r["abs_diff"] < 0.05 else "check"))
    if r["agree"] == "same decision at 0.05" and s is not None and p == p: r["agree"] = "yes" if (s < 0.05) == (p < 0.05) else "NO"
with open("results_v3/stata_vs_python_v3.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["software", "case", "quantity", "stata", "python", "abs_diff", "agree"]); w.writeheader(); w.writerows(rows)
M = open("results_v3/results_matlab_v3_log.txt").read().split("\n"); mr = []; case = None
for ln in M:
    m = re.match(r"===== (\w+) =====", ln); case = m.group(1) if m else case
    m = re.match(r"Eq10 (\S+) +MATLAB +(\S+) +Python +(\S+) +rel.err (\S+)", ln)
    if m: mr.append(dict(case=case, quantity=f"Eq. (10) {m.group(1)}", matlab=float(m.group(2)), python=float(m.group(3)), rel_err=float(m.group(4))))
    m = re.match(r"conformal (\S+) +q MATLAB +(\S+) Python +(\S+) \| coverage MATLAB (\S+) Python (\S+)", ln)
    if m:
        mr.append(dict(case=case, quantity=f"conformal margin {m.group(1)}", matlab=float(m.group(2)), python=float(m.group(3)), rel_err=abs(float(m.group(2)) - float(m.group(3))) / max(abs(float(m.group(3))), 1e-12)))
        mr.append(dict(case=case, quantity=f"conformal test coverage {m.group(1)}", matlab=float(m.group(4)), python=float(m.group(5)), rel_err=abs(float(m.group(4)) - float(m.group(5)))))
    m = re.match(r"FORM .* beta MATLAB (\S+) Python (\S+) \| MC pf \S+ beta (\S+) \(Python MC beta (\S+)\)", ln)
    if m:
        mr.append(dict(case=case, quantity="FORM beta", matlab=float(m.group(1)), python=float(m.group(2)), rel_err=abs(float(m.group(1)) / float(m.group(2)) - 1)))
        mr.append(dict(case=case, quantity="crude MC beta (independent samples)", matlab=float(m.group(3)), python=float(m.group(4)), rel_err=abs(float(m.group(3)) / float(m.group(4)) - 1)))
with open("results_v3/matlab_vs_python_v3.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["case", "quantity", "matlab", "python", "rel_err"]); w.writeheader(); w.writerows(mr)
print(len(rows), "stata rows;", sum(r["agree"] not in ("yes", "both undefined (no differences)") for r in rows), "not agreeing;", len(mr), "matlab rows; max rel err", max(r["rel_err"] for r in mr))
for r in rows:
    if r["agree"] not in ("yes", "both undefined (no differences)"): print(r)
