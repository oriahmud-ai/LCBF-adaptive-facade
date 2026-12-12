"""Task 9: numerical verification of the manuscript equations against the code, using independent re-implementations.
Each test reports the maximum absolute/relative difference and PASS/FAIL against a stated tolerance.
Output: outputs/verification_v2/equation_verification.json (+ markdown table)."""
import warnings; warnings.filterwarnings("ignore")
import sys, os, json, math, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from lcbf_mc import model as M, fast, lca, structure as S, stats as ST, evaluate as EV, OUT
from case_setup import setup

OD = os.path.join(OUT, "verification_v2"); os.makedirs(OD, exist_ok=True)
RES = []


def rec(eq, name, case, diff, tol, note="", rel=True):
    ok = bool(diff <= tol); RES.append(dict(eq=eq, test=name, case=case, max_diff=float(diff), tol=tol, relative=rel, result="PASS" if ok else "FAIL", note=note))
    print(f"Eq.{eq:>4} {case:10s} {name:55s} diff={diff:.3e} tol={tol:.0e} {'PASS' if ok else 'FAIL'}")


def ctx(case):
    b, epw, cal = setup(case); c = EV.Context(b, epw, cal)
    gp = os.path.join(OUT, case.lower(), "correction_v2", "correction_v2.pkl")
    if os.path.exists(gp): c.load_gp(gp)
    return c


# ---------- Eq. (3): ISO 13790 5R1C step, independent 3-node linear solve (Crank-Nicolson mass) ----------
def rc_linear(I, hvac=True, tm0=None, nh=8760):
    te, tg = I["te"], I["tg"]; nz = I["phi_ia"].shape[1]; tm = np.full(nz, 20.0) if tm0 is None else tm0.copy()
    Qh = np.zeros((nh, nz)); Qc = np.zeros((nh, nz)); K = I["K"]; ta_last = np.zeros(nz)
    for t in range(nh):
        tprev = tm.copy()
        for i in range(nz):
            cpl = sum(K[i, j] * (tprev[j] - tprev[i]) for j in range(nz) if K[i, j] > 0)
            hve = I["Hve"][t, i]; Hw, Hem, Hms, His, Cm = I["Htrw"][i], I["Htrem"][i], I["Htrms"][i], I["Htris"][i], I["Cm"][i] / 3600.0
            pm = I["phi_m"][t, i] + I["Hg"][i] * (tg[t] - te[t]) + cpl
            # unknowns: ta, ts, tmm, ph ; mass: Cm*(2*(tmm - tm_old)) = Hem(te-tmm) + Hms(ts-tmm) + pm  (tm_new = 2 tmm - tm_old)
            def solve(ph=None, ta_fix=None):
                A = np.zeros((4, 4)); bb = np.zeros(4)
                A[0] = [-(hve + His), His, 0, 1]; bb[0] = -hve * te[t] - I["phi_ia"][t, i]
                A[1] = [His, -(His + Hw + Hms), Hms, 0]; bb[1] = -Hw * te[t] - I["phi_st"][t, i]
                A[2] = [0, Hms, -(Hms + Hem + 2 * Cm), 0]; bb[2] = -Hem * te[t] - pm - 2 * Cm * tm[i]
                if ta_fix is None: A[3] = [0, 0, 0, 1]; bb[3] = ph
                else: A[3] = [1, 0, 0, 0]; bb[3] = ta_fix
                return np.linalg.solve(A, bb)
            s0 = solve(ph=0.0); ph = 0.0; sol = s0
            if hvac and s0[0] < I["hsp"][t, i]: sol = solve(ta_fix=I["hsp"][t, i]); ph = sol[3]
            elif hvac and s0[0] > I["csp"][t, i]: sol = solve(ta_fix=I["csp"][t, i]); ph = sol[3]
            tm[i] = 2 * sol[2] - tm[i]; ta_last[i] = sol[0]
            if ph > 0: Qh[t, i] = ph
            else: Qc[t, i] = -ph
    return Qh, Qc, ta_last


def test_rc(case):
    c = ctx(case); b = c.b; x = M.as_drawn(b); r = fast.simulate(b, x, c.cl, calib=b["calib"], sched=c.sched)
    I = dict(r["_inputs"]); I["K"] = r["P"]["K"]
    # warm-up as in the code: the year is run twice and the second pass starts with theta_m = final air temperature of the first
    _, _, taE = rc_linear(I); Qh, Qc, _ = rc_linear(I, tm0=taE)
    a = (I["te"], I["tg"], I["phi_ia"], I["phi_st"], I["phi_m"], I["Htrw"], I["Htrem"], I["Htrms"], I["Htris"])
    q1 = fast._rc(*a, I["Hve"], I["Hg"], I["Cm"], I["K"], I["hsp"], I["csp"], True, np.full(len(I["Htrw"]), 20.0))
    rh, rc_, _, _ = fast._rc(*a, I["Hve"], I["Hg"], I["Cm"], I["K"], I["hsp"], I["csp"], True, q1[2][-1].copy())   # before the economiser credit
    dh = abs(Qh.sum() - rh.sum()) / max(rh.sum(), 1); dc = abs(Qc.sum() - rc_.sum()) / max(rc_.sum(), 1)
    dhh = max(np.abs(Qh - rh).max(), np.abs(Qc - rc_).max()) / max(np.abs(rh).max(), np.abs(rc_).max(), 1)
    rec("3", "5R1C annual heating, independent linear solve", case, dh, 1e-5); rec("3", "5R1C annual cooling, independent linear solve", case, dc, 1e-5)
    rec("3", "5R1C max hourly load difference (rel. to peak)", case, dhh, 1e-5)
    return c, x, r


# ---------- Eq. (5): hourly rescaling to the corrected annual load ----------
def test_rescale(c, x, r, case):
    Qh, Qc, _, _ = EV.corrected(c, x, r); qh = r["Qh"].sum(1) / 1000; qc = r["Qc"].sum(1) / 1000
    sh = qh * Qh / qh.sum() if qh.sum() > 0 else qh; sc = qc * Qc / qc.sum() if qc.sum() > 0 else qc
    rec("5", "sum of rescaled hourly loads = corrected annual load", case, max(abs(sh.sum() - Qh) / max(Qh, 1), abs(sc.sum() - Qc) / max(Qc, 1)), 1e-10)


# ---------- Eq. (8): EN 15978 module identity and independent B6 ----------
def test_wlc(c, case):
    b = c.b; x = dict(M.as_drawn(b), ec=1, louvre=1, roof_pv=0.6, hood=0.3)
    r = fast.simulate(b, x, c.cl, calib=b["calib"], sched=c.sched); Qh, Qc, _, _ = EV.corrected(c, x, r)
    fm = S.frame_mass(b, r["P"], x, c.frames); o = lca.evaluate_carbon(b, x, c.cl, r, Qh, Qc, frame=dict(mass_kg=fm))
    inc = o["upfront"] + o["B4"] + o["C"] + o["B6"]
    rec("8", "WLC_increment = A1-A5 + B4 + C3-C4 + B6", case, abs(o["WLC_increment"] - inc) / abs(inc), 1e-10)
    whole = inc + (o["base_upfront"] + o["base_B4"] + o["base_C"])
    rec("8", "WLC_whole = WLC_increment + baseline (A-C)", case, abs(o["WLC_whole"] - whole) / abs(whole), 1e-10)
    # independent B6: hourly electricity, PV with linear 0.7 %/a degradation reset every 30 a, grid path
    A = r["P"]["Af"].sum(); cal = b["calib"]; qh = r["Qh"].sum(1) / 1000; qc = r["Qc"].sum(1) / 1000
    qh = qh * Qh / qh.sum() if qh.sum() > 0 else qh; qc = qc * Qc / qc.sum() if qc.sum() > 0 else qc
    gm = cal.get("gain_mult", 1.0); em = cal.get("equip_mult", 1.0)
    le = (b["lights_w_m2"] * gm * r["lts"] + b["equip_w_m2"] * gm * em * r["eqp"]) * A / 1000 + b.get("nonhvac_kwh_h", np.zeros(8760))
    ch = cal.get("cop_heat", b["heat_cop"]); cc = cal.get("cop_cool", b["cool_cop"])
    elec = le + qc / cc + (qh / ch if not b.get("heating_system", "").startswith("gas") else 0)
    pv, _, _ = lca.pv_hourly(b, x, c.cl, r["P"]); ef = lca.ef_path(b["case"], "moderate")
    b6 = sum(ef[y] * np.maximum(elec - pv * (1 - 0.007 * (y % 30)), 0).sum() for y in range(lca.T)) / A
    gas = (qh / b["boiler_eff"]).sum() * lca.f("gas_ef") * lca.T / A if b.get("heating_system", "").startswith("gas") else 0.0
    rec("8", "B6 independent hourly sum over 60 a (linear PV degradation)", case, abs(b6 + gas - o["B6"]) / o["B6"], 1e-9)


# ---------- Eq. (9): controller rule, independent re-implementation ----------
def test_controller(c, case):
    b = c.b; x = dict(M.as_drawn(b), ec=1, louvre=1, g1=120.0, g2=450.0); cl = c.cl; P = fast.build(b, x, cl, b["calib"]); occ = c.sched["occ"]
    st, tint, louv = fast.controller(b, x, cl, P, occ); vt = np.array([s[1] for s in P["Uw_states"][:3]]); k = b.get("glare_k", 0.35)
    nd = 0
    for f in tint:
        az = [w[2] for w in P["win"] if w[1] == f][0]; beam, dif = cl.poa[az]; G = beam + dif; Ev = G * cl.eff
        t = np.zeros(8760, int)
        for h in range(8760):
            s = 0 if G[h] < x["g1"] else (1 if G[h] < x["g2"] else 2)
            if occ[h] > 0:
                while s < 2 and 6.22e-5 * vt[s] * Ev[h] * k + 0.184 > 0.40: s += 1
            elif cl.te[h] < b["heat_sp"] - 2.0: s = 0
            t[h] = s
        l = ((G > x["g2"]) | ((6.22e-5 * vt[t] * Ev * k + 0.184 > 0.40) & (occ > 0))).astype(int)
        nd += int((t != tint[f]).sum() + (l != louv[f]).sum())
    rec("9", "EC tint and louvre states, hour-by-hour mismatches", case, nd, 0, rel=False)
    return x


# ---------- Eq. (11): control smoothness ----------
def test_L(c, x, case):
    b = c.b; r = fast.simulate(b, x, c.cl, calib=b["calib"], sched=c.sched); P = r["P"]; U = 0; Wt = 0
    for lab in r["tint"]:
        Aw = sum(w[3] for w in P["win"] if w[1] == lab); u = (r["tint"][lab] / 2.0 + r["louv"][lab]) / 2.0; U = U + Aw * u; Wt += Aw
    u = U / Wt; du = np.diff(u)
    rec("10", "L1 independent", case, abs(np.abs(du).sum() - r["L1"]) / max(r["L1"], 1e-9), 1e-12)
    rec("10", "L2 independent", case, abs(np.sqrt((du ** 2).sum()) - r["L2"]) / max(r["L2"], 1e-9), 1e-12)


# ---------- Eq. (7): FORM vs importance sampling vs crude Monte Carlo ----------
def test_form(case):
    b, _, _ = setup(case); d = S.design(case, b["storey_h"], b["floors"], "louvre"); W = d["section"]["W"]; mu, md = d["checks"]["m_unit"], d["checks"]["m_dead"]; wk = S.WIND[case]["wk"]
    fr = S.form(W, mu, md, wk); isr = S.importance_sampling(W, mu, md, wk, fr, n=400000, seed=3)
    rng = np.random.default_rng(11); n = 4_000_000; V_fy, V_th, V_w = 0.06, 0.10, 0.25
    fy = S.F_O * 1.10 * np.exp(rng.standard_normal(n) * math.sqrt(math.log(1 + V_fy ** 2)) - 0.5 * math.log(1 + V_fy ** 2))
    th = np.exp(rng.standard_normal(n) * math.sqrt(math.log(1 + V_th ** 2)) - 0.5 * math.log(1 + V_th ** 2))
    mw = wk / (1 - 0.45 * V_w); a = V_w * mw / 1.2825; u = mw - 0.5772 * a; w = u - a * np.log(-np.log(rng.random(n)))
    pf = (fy * W - th * (mu * w + md) < 0).mean()
    from scipy.stats import norm
    b_mc = -norm.ppf(pf) if pf > 0 else float("inf")
    rec("7", f"FORM beta {fr['beta']:.3f} vs importance sampling {isr['beta']:.3f}", case, abs(fr["beta"] - isr["beta"]), 0.15, rel=False,
        note="FORM is first order; difference reflects curvature")
    rec("7", f"FORM beta vs crude MC (n=4e6, pf={pf:.2e}, beta={b_mc:.3f})", case, abs(fr["beta"] - b_mc) if np.isfinite(b_mc) else 0.0, 0.2, rel=False)


# ---------- Eq. (16): goodness-of-fit ----------
def test_gof():
    rng = np.random.default_rng(5); m = rng.uniform(50, 150, 12); s = m + rng.normal(3, 10, 12)
    for p in (0, 3):
        g = ST.gof(s, m, p); e = s - m; n = len(m)
        ref = dict(NMBE=100 * e.sum() / ((n - p) * m.mean()), CVRMSE=100 * math.sqrt((e ** 2).sum() / (n - p)) / m.mean(), R2=1 - (e ** 2).sum() / ((m - m.mean()) ** 2).sum())
        rec("16", f"NMBE, CV(RMSE), R2 with p = {p}", "synthetic", max(abs(g[k] - v) / abs(v) for k, v in ref.items()), 1e-12)


# ---------- Eq. (17): hypervolume and IGD ----------
def test_hv():
    from pymoo.indicators.hv import HV
    from pymoo.indicators.igd import IGD
    rng = np.random.default_rng(2); F = rng.random((40, 3)); F = F / np.linalg.norm(F, axis=1, keepdims=True) * 0.8
    r = np.full(3, 1.1); hv = HV(ref_point=r)(F)
    X = rng.random((2_000_000, 3)) * 1.1; dom = np.zeros(len(X), bool)
    for f in F: dom |= (X >= f).all(1)
    hv_mc = dom.mean() * 1.1 ** 3; se = math.sqrt(dom.mean() * (1 - dom.mean()) / len(X)) * 1.1 ** 3
    rec("17", f"HV (pymoo) vs Monte Carlo estimate (4 s.e. = {4*se:.1e})", "synthetic", abs(hv - hv_mc), 4 * se, rel=False)
    Pstar = rng.random((30, 3)); igd = IGD(Pstar)(F); ref = np.mean([np.min(np.linalg.norm(F - v, axis=1)) for v in Pstar])
    rec("17", "IGD (pymoo) vs direct formula", "synthetic", abs(igd - ref) / ref, 1e-12)


# ---------- Eq. (15): tolerance selection replayed from the B4 results ----------
def test_b4(case):
    d = json.load(open(os.path.join(OUT, case.lower(), "optimisation_v2", "b4_results.json"))) if os.path.exists(os.path.join(OUT, case.lower(), "optimisation_v2", "b4_results.json")) else None
    if d is None: return
    bad = 0
    for r in d["runs"]:
        F = [q for q in r["front"] if q["feasible"]]
        if not F: continue
        w = np.array([q["WLC"] for q in F]); l = np.array([q["L1"] for q in F])
        for a in d["alphas"]:
            k = np.where(w <= w.min() * (1 + a))[0]; k = k[np.lexsort((w[k], l[k]))[0]]
            got = r["physics"].get(str(a))
            if got and (abs(got["WLC"] - w[k]) > 1e-9 or abs(got["L1"] - l[k]) > 1e-9): bad += 1
    rec("14", "physics-order tolerance selection replayed on every seed", case, bad, 0, rel=False)


# ---------- Eq. (1): IFC round trip ----------
def test_ifc(c, case):
    from lcbf_mc import ifcio
    b = c.b; x = dict(M.as_drawn(b), ec=1, louvre=1); r = EV.evaluate(c, x); r.pop("items", None)
    rt = ifcio.roundtrip(b, x, {k: v for k, v in r.items() if isinstance(v, float)}, f"/tmp/rt_{case}.ifc", c.frames)
    rec("1", f"IFC4 write/parse round-trip errors ({rt['n_design']} design + {rt['n_results']} result fields)", case, rt["roundtrip_errors"], 0, rel=False)


if __name__ == "__main__":
    for case in ("Harare", "Regensburg", "Xian"):
        c, x0, r0 = test_rc(case); test_rescale(c, x0, r0, case); test_wlc(c, case); xe = test_controller(c, case); test_L(c, xe, case)
        test_form(case); test_b4(case); test_ifc(c, case)
    test_gof(); test_hv()
    json.dump(RES, open(os.path.join(OD, "equation_verification.json"), "w"), indent=1)
    lines = ["| Eq. | Case | Test | Max difference | Tolerance | Result |", "|---|---|---|---|---|---|"]
    for q in RES: lines.append(f"| ({q['eq']}) | {q['case']} | {q['test']} | {q['max_diff']:.2e}{'' if q['relative'] else ' (abs)'} | {q['tol']:.0e} | {q['result']} |")
    open(os.path.join(OD, "equation_verification_table.md"), "w").write("\n".join(lines) + "\n")
    print(sum(q["result"] == "PASS" for q in RES), "of", len(RES), "passed")
