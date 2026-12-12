"""Structural verification of the facade support frame (v3).
 (a) analytical benchmarks of the OpenSeesPy post model (single span and two-span continuous beam with mid-span point
     loads; closed-form moment and deflection coefficients, e.g. Roark's Formulas for Stress and Strain, Table 8.1);
 (b) reliability: FORM (HL-RF) vs importance sampling around the design point vs crude Monte Carlo (2e6 samples) for the
     designed sections of every case and load type;
 (c) load combinations (EN 1990): ULS 1.35G+1.5W, ULS 1.0G+1.5W, SLS characteristic G+W; wind pressure and suction;
     utilisation, deflection against the EN 13830-type limit, anchor reactions per slab anchor (demand only);
 (d) quantities: frame aluminium mass per facade metre and per storey.
Output: outputs/structure_v3/struct_results.json"""
import warnings; warnings.filterwarnings("ignore")
import sys, os, json, math, time, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import openseespy.opensees as ops
from scipy import stats as st
from lcbf_mc import structure as S, OUT
from case_setup import setup

OD = os.path.join(OUT, "structure_v3"); os.makedirs(OD, exist_ok=True)


def post_line(L, n_span, P, sec, n_sub=2):
    """Single continuous post (n_span spans of length L) pinned at every support, one point load P at each mid-span.
    Same element formulation and orientation as structure.opensees_frame. Returns max |M| (Nm), max |delta| (m), support reactions."""
    ops.wipe(); ops.model("basic", "-ndm", 3, "-ndf", 6)
    nodes = [k * L / n_sub for k in range(n_span * n_sub + 1)]
    for k, z in enumerate(nodes):
        ops.node(k + 1, 0.0, 0.0, z)
        if k % n_sub == 0: ops.fix(k + 1, 1, 1, 1 if k == 0 else 0, 0, 0, 1)
        else: ops.fix(k + 1, 1, 0, 0, 0, 1, 1)   # out-of-plane only (planar beam behaviour)
    ops.geomTransf("Linear", 1, 1.0, 0.0, 0.0)
    for k in range(len(nodes) - 1):
        ops.element("elasticBeamColumn", k + 1, k + 1, k + 2, sec["A"], S.E_AL, S.G_AL, sec["J"], sec["Iz"], sec["Iy"], 1)
    ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1)
    for k in range(len(nodes)):
        if k % n_sub == n_sub // 2 and n_sub % 2 == 0: ops.load(k + 1, 0, P, 0, 0, 0, 0)
    ops.system("BandGen"); ops.numberer("RCM"); ops.constraints("Plain"); ops.integrator("LoadControl", 1.0); ops.algorithm("Linear"); ops.analysis("Static"); ops.analyze(1)
    ops.reactions()
    d = max(abs(ops.nodeDisp(k + 1, 2)) for k in range(len(nodes)))
    M = max(max(abs(v) for v in ops.eleForce(e)[3:6] + ops.eleForce(e)[9:12]) for e in range(1, len(nodes)))
    R = [ops.nodeReaction(k + 1, 2) for k in range(0, len(nodes), n_sub)]
    ops.wipe(); return M, d, R


def benchmarks():
    sec = [s for s in S.catalogue() if s["name"] == "RHS120x50x2"][0]; EI = S.E_AL * sec["Iy"]; L, P = 3.0, 1000.0   # strong axis: element Iz argument = section Iy; L, P = 3.0, 1000.0
    out = []
    M1, d1, R1 = post_line(L, 1, P, sec)
    out.append(dict(case="simply supported, central point load", M_ops=M1, M_exact=P * L / 4, d_ops=d1, d_exact=P * L**3 / (48 * EI),
                    R_ops=R1, R_exact=[-P / 2, -P / 2]))
    M2, d2, R2 = post_line(L, 2, P, sec, n_sub=8)
    # two equal spans, central point load in each span: M_support = 3PL/16, R_mid = 11P/8, R_end = 5P/16, max deflection 7PL^3/(768EI)
    out.append(dict(case="two-span continuous, central point load in each span", M_ops=M2, M_exact=3 * P * L / 16, d_ops=d2, d_exact=7 * P * L**3 / (768 * EI),
                    R_ops=R2, R_exact=[-5 * P / 16, -11 * P / 8, -5 * P / 16]))
    for r in out:
        r["M_rel_err"] = abs(r["M_ops"] - r["M_exact"]) / r["M_exact"]; r["d_rel_err"] = abs(r["d_ops"] - r["d_exact"]) / r["d_exact"]
        r["R_max_abs_err_N"] = float(max(abs(a - b) for a, b in zip(r["R_ops"], r["R_exact"])))
    return dict(section=sec["name"], E=S.E_AL, L=L, P=P, results=out)


def crude_mc(W, m_unit, m_dead, wk, n=2_000_000, seed=11, V_w=0.25, mu_theta=1.0, V_theta=0.10, V_fy=0.06, fy_ratio=1.10, chunks=10):
    rng = np.random.default_rng(seed); mu_fy = S.F_O * fy_ratio; s_fy = math.sqrt(math.log(1 + V_fy**2)); m_fy = math.log(mu_fy) - 0.5 * s_fy**2
    s_th = math.sqrt(math.log(1 + V_theta**2)); m_th = math.log(mu_theta) - 0.5 * s_th**2
    mu_w = wk / (1 - 0.45 * V_w); uw, aw = S._gumbel_params(mu_w, V_w); nf = 0
    for _ in range(chunks):
        m = n // chunks
        fy = np.exp(m_fy + s_fy * rng.standard_normal(m)); th = np.exp(m_th + s_th * rng.standard_normal(m))
        w = uw - aw * np.log(-np.log(rng.uniform(1e-16, 1 - 1e-16, m)))
        nf += int((fy * W - th * (m_unit * w + m_dead) < 0).sum())
    pf = nf / n; cov = math.sqrt((1 - pf) / (n * pf)) if pf > 0 else float("inf")
    return dict(n=n, n_fail=nf, pf=pf, cov_pf=cov, beta=float(-st.norm.ppf(pf)) if pf > 0 else float("inf"),
                beta_ci95=[float(-st.norm.ppf(min(1, pf * (1 + 1.96 * cov)))), float(-st.norm.ppf(max(1e-300, pf * (1 - 1.96 * cov))))] if pf > 0 else None)


def frame_resp(H, n, sec, pw, qg, n_posts=5):
    """Full 3D frame (structure.opensees_frame topology): max moment, deflection and anchor reactions."""
    r = S.opensees_frame(H, n, n_posts, sec, pw, qg)
    # anchor reactions: re-run with reactions (opensees_frame wipes the model)
    ops.wipe(); ops.model("basic", "-ndm", 3, "-ndf", 6); rp = 2
    levels = [k * H / rp for k in range(n * rp + 1)]; nid = lambda i, k: 1 + i * 1000 + k
    for i in range(n_posts):
        for k, z in enumerate(levels):
            ops.node(nid(i, k), i * S.SPACING, 0.0, z)
            if k % rp == 0: ops.fix(nid(i, k), 1, 1, 1 if k == 0 else 0, 0, 0, 1)
    ops.geomTransf("Linear", 1, 1.0, 0.0, 0.0); ops.geomTransf("Linear", 2, 0.0, 0.0, 1.0); e = 1
    for i in range(n_posts):
        for k in range(len(levels) - 1):
            ops.element("elasticBeamColumn", e, nid(i, k), nid(i, k + 1), sec["A"], S.E_AL, S.G_AL, sec["J"], sec["Iz"], sec["Iy"], 1); e += 1
    for k in range(1, len(levels)):
        for i in range(n_posts - 1):
            R_ = S.RAIL; ops.element("elasticBeamColumn", e, nid(i, k), nid(i + 1, k), R_["A"], S.E_AL, S.G_AL, R_["J"], R_["Iy"], R_["Iz"], 2); e += 1
    ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1); th_ = H / rp
    for i in range(n_posts):
        tw = S.SPACING if 0 < i < n_posts - 1 else S.SPACING / 2
        for k in range(len(levels)):
            th = th_ if 0 < k < len(levels) - 1 else th_ / 2; Fw = pw * tw * th; Fg = qg * tw * th
            ops.load(nid(i, k), 0.0, Fw, -Fg, Fg * 0.10, 0.0, 0.0)
    ops.system("BandGen"); ops.numberer("RCM"); ops.constraints("Plain"); ops.integrator("LoadControl", 1.0); ops.algorithm("Linear"); ops.analysis("Static"); ops.analyze(1)
    ops.reactions()
    anc = [(abs(ops.nodeReaction(nid(i, k), 2)), abs(ops.nodeReaction(nid(i, k), 3)), abs(ops.nodeReaction(nid(i, k), 1))) for i in range(n_posts) for k in range(0, len(levels), rp)]
    ops.wipe()
    r.update(anchor_out_of_plane_N=max(a[0] for a in anc), anchor_vertical_N=max(a[1] for a in anc), anchor_in_plane_N=max(a[2] for a in anc))
    return r


def main():
    t0 = time.time(); res = dict(benchmarks=benchmarks(), cases={})
    for r in res["benchmarks"]["results"]: print(r["case"], "M err", round(r["M_rel_err"], 6), "d err", round(r["d_rel_err"], 6), "R err N", round(r["R_max_abs_err_N"], 4))
    for case in ("Harare", "Regensburg", "Xian"):
        b, _, _ = setup(case); H, n = b["storey_h"], b["floors"]; wk = S.WIND[case]["wk"]; res["cases"][case] = {}
        for load in ("louvre", "bipv"):
            d = S.design(case, H, n, load); sec = d["section"]; c = d["checks"]; qd = S.DEAD[load]
            fr = d["form"]; isr = S.importance_sampling(sec["W"], c["m_unit"], c["m_dead"], wk, fr, n=400000)
            mc = crude_mc(sec["W"], c["m_unit"], c["m_dead"], wk)
            comb = {}
            for nm, (gw, gg, lim) in {"ULS 1.35G+1.5W": (1.5, 1.35, "uls"), "ULS 1.0G+1.5W": (1.5, 1.0, "uls"), "SLS G+W": (1.0, 1.0, "sls")}.items():
                for sgn, sname in ((1, "pressure"), (-1, "suction")):
                    r = frame_resp(H, n, sec, sgn * gw * wk, gg * qd)
                    comb[f"{nm} {sname}"] = dict(Mmax_Nm=r["Mmax"], dmax_mm=r["dmax"] * 1000, util_uls=r["Mmax"] / (sec["W"] * S.F_O / S.GM1) if lim == "uls" else None,
                                                 util_sls=r["dmax"] / c["d_lim"] if lim == "sls" else None, anchor_out_of_plane_kN=r["anchor_out_of_plane_N"] / 1000,
                                                 anchor_vertical_kN=r["anchor_vertical_N"] / 1000)
            res["cases"][case][load] = dict(section=sec["name"], mass_kg_per_m=sec["mass"], wk_Pa=wk, wind_basis=S.WIND[case]["basis"], dead_Pa=qd,
                                            d_lim_mm=c["d_lim"] * 1000, util_uls=c["util_uls"], util_sls=c["util_sls"],
                                            FORM=dict(beta=fr["beta"], iterations=fr["iterations"], x_star=fr["x_star"]),
                                            IS=dict(beta=isr["beta"], pf=isr["pf"], cov_pf=isr["cov_pf"], n=400000), MC=mc, combinations=comb,
                                            frame_kg_per_facade_m_per_storey=(H * sec["mass"] / S.SPACING + 2 * S.RAIL["A"] * S.RHO_AL))
            print(case, load, sec["name"], "beta FORM", round(fr["beta"], 3), "IS", round(isr["beta"], 3), "MC", round(mc["beta"], 3), mc["n_fail"], flush=True)
    res["basis"] = dict(target="beta_t = 3.8 for a 50-year reference period, EN 1990 Annex C, consequence class CC2 / RC2 (facade element whose failure can injure people)",
                        note="the 60-year service life of the LCA exceeds the 50-year reference period; beta for 60 a is reported from the Gumbel extension (annual maxima scaled to 60 a)",
                        anchorage="anchor demand only (characteristic geometry, ULS reactions); anchor resistance requires a product ETA and EN 1992-4 check (not available here)")
    # 60-year reference period: Gumbel maxima over 60 a have the same scale and a location shifted by a*ln(60/50)
    for case in res["cases"]:
        for load, r in res["cases"][case].items():
            b, _, _ = setup(case); d = S.design(case, b["storey_h"], b["floors"], load); c = d["checks"]
            wk = S.WIND[case]["wk"]; mu50 = wk / (1 - 0.45 * 0.25); u50, a = S._gumbel_params(mu50, 0.25); mu60 = u50 + a * math.log(60 / 50) + 0.5772 * a
            fr60 = S.form(d["section"]["W"], c["m_unit"], c["m_dead"], wk * (mu60 / mu50))   # same COV approximation, mean scaled
            r["FORM_60a_approx"] = fr60["beta"]
    res["time_s"] = time.time() - t0
    json.dump(res, open(os.path.join(OD, "struct_results.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
