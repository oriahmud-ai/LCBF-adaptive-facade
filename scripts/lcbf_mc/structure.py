"""Facade support frame (aluminium posts + rails) for louvres/BIPV: OpenSeesPy 3.8 3D elastic frame,
EN 1999-1-1 / EN 13830-type ULS and SLS checks, and FORM reliability with beta >= 3.8 sizing (EN 1990 RC2, 50 a)."""
import math, itertools, numpy as np
from scipy import stats as st

E_AL, G_AL, RHO_AL = 70e9, 27e9, 2700.0
F_O = 160e6        # EN AW-6063 T6 0.2% proof strength (code value, EN 1999-1-1 Table 3.2b), Pa
GM1 = 1.10         # EN 1999-1-1 partial factor
SPACING = 1.5      # post spacing (A)
DEAD = {"louvre": 150.0, "bipv": 200.0}  # N/m2 (A)
WIND = {  # characteristic peak net pressure on cladding (Pa) and basis
    "Regensburg": dict(wk=600.0, basis="EN 1991-1-4 + DE NA: wind zone 1, simplified q_p = 0.50 kN/m2 (h <= 10 m); c_p,net = 1.2 (A)"),
    "Harare": dict(wk=600.0, basis="assumed characteristic net wind pressure 0.60 kN/m2 for a single-storey facade (q_p 0.50 kN/m2 x c_p,net 1.2) (A)"),
 "Xian": dict(wk=820.0, basis="GB 50009-2012: w0 = 0.35 kN/m2 (50 a), terrain B, z = 18 m: mu_z = 1.19, beta_gz = 1.64, mu_sl = 1.2 (A)"),
}

def catalogue():
    out = []
    for h, b, t in itertools.product([60, 80, 100, 120, 140, 160, 180, 200, 220, 250], [40, 50, 60, 80], [2, 3, 4, 5, 6]):
        if b > h: continue
        h_, b_, t_ = h / 1000, b / 1000, t / 1000
        A = h_ * b_ - (h_ - 2 * t_) * (b_ - 2 * t_)
        Iy = (b_ * h_**3 - (b_ - 2 * t_) * (h_ - 2 * t_)**3) / 12   # strong axis (out-of-plane bending)
        Iz = (h_ * b_**3 - (h_ - 2 * t_) * (b_ - 2 * t_)**3) / 12
        J = 2 * t_ * (h_ - t_)**2 * (b_ - t_)**2 / ((h_ - t_) + (b_ - t_))
        out.append(dict(name=f"RHS{h}x{b}x{t}", A=A, Iy=Iy, Iz=Iz, J=J, W=Iy / (h_ / 2), mass=A * RHO_AL))
    return sorted(out, key=lambda s: s["A"])

RAIL = dict(name="RHS60x40x3", A=0.06*0.04-0.054*0.034, Iy=(0.04*0.06**3-0.034*0.054**3)/12, Iz=(0.06*0.04**3-0.054*0.034**3)/12, J=1.2e-7)

def opensees_frame(H, n_storeys, n_posts, sec, p_wind, q_dead, rails_per_storey=2, ecc=0.10):
    """3D frame of n_posts posts (x direction, spacing SPACING) continuous over n_storeys, anchored at each slab level.
    y = out-of-plane (wind), z = vertical. Returns max post moment (Nm), max out-of-plane deflection (m), reactions."""
    import openseespy.opensees as ops
    ops.wipe(); ops.model("basic", "-ndm", 3, "-ndf", 6)
    levels = [k * H / rails_per_storey for k in range(n_storeys * rails_per_storey + 1)]
    nid = lambda i, k: 1 + i * 1000 + k
    for i in range(n_posts):
        for k, z in enumerate(levels):
            ops.node(nid(i, k), i * SPACING, 0.0, z)
            if k % rails_per_storey == 0:  # slab anchor: restrain x, y; vertical only at base; torsion restrained
                ops.fix(nid(i, k), 1, 1, 1 if k == 0 else 0, 0, 0, 1)
    ops.geomTransf("Linear", 1, 1.0, 0.0, 0.0)   # posts (local z = global x)
    ops.geomTransf("Linear", 2, 0.0, 0.0, 1.0)   # rails
    e = 1
    for i in range(n_posts):
        for k in range(len(levels) - 1):
            # strong axis bending resists out-of-plane (y) load: local y axis = global y for transf 1 -> Iz for bending in y
            ops.element("elasticBeamColumn", e, nid(i, k), nid(i, k + 1), sec["A"], E_AL, G_AL, sec["J"], sec["Iz"], sec["Iy"], 1); e += 1
    for k in range(1, len(levels)):
        for i in range(n_posts - 1):
            ops.element("elasticBeamColumn", e, nid(i, k), nid(i + 1, k), RAIL["A"], E_AL, G_AL, RAIL["J"], RAIL["Iy"], RAIL["Iz"], 2); e += 1
    ops.timeSeries("Linear", 1); ops.pattern("Plain", 1, 1)
    trib_h = H / rails_per_storey
    for i in range(n_posts):
        trib_w = SPACING if 0 < i < n_posts - 1 else SPACING / 2
        for k in range(len(levels)):
            th = trib_h if 0 < k < len(levels) - 1 else trib_h / 2
            Fw = p_wind * trib_w * th; Fg = q_dead * trib_w * th
            ops.load(nid(i, k), 0.0, Fw, -Fg, Fg * ecc, 0.0, 0.0)
    ops.system("BandGen"); ops.numberer("RCM"); ops.constraints("Plain"); ops.integrator("LoadControl", 1.0)
    ops.algorithm("Linear"); ops.analysis("Static"); ops.analyze(1)
    dmax = max(abs(ops.nodeDisp(nid(i, k), 2)) for i in range(n_posts) for k in range(len(levels)))
    mmax = 0.0
    for el in range(1, n_posts * (len(levels) - 1) + 1):
        f = ops.eleForce(el)  # [Fx Fy Fz Mx My Mz] at i and j
        mmax = max(mmax, abs(f[3]), abs(f[4]), abs(f[9]), abs(f[10]))
    n_nodes = len(ops.getNodeTags()); n_ele = len(ops.getEleTags())
    ops.wipe()
    return dict(Mmax=mmax, dmax=dmax, nodes=n_nodes, elements=n_ele)

def beam_check(case, H, n_storeys, sec, load="louvre"):
    wk = WIND[case]["wk"]; qd = DEAD[load]
    sls = opensees_frame(H, n_storeys, 5, sec, wk, qd)
    uls = opensees_frame(H, n_storeys, 5, sec, 1.5 * wk, 1.35 * qd)
    m_unit = opensees_frame(H, n_storeys, 5, sec, 1.0, 0.0)["Mmax"]   # Nm per Pa
    m_dead = opensees_frame(H, n_storeys, 5, sec, 0.0, qd)["Mmax"]
    lim = H / 200 if H <= 3.0 else 0.005 + H / 300   # EN 13830-type deflection limit
    return dict(MEd=uls["Mmax"], MRd=sec["W"] * F_O / GM1, util_uls=uls["Mmax"] / (sec["W"] * F_O / GM1),
                d_sls=sls["dmax"], d_lim=lim, util_sls=sls["dmax"] / lim, m_unit=m_unit, m_dead=m_dead,
                nodes=sls["nodes"], elements=sls["elements"])

# ---------------- FORM ----------------
def _gumbel_params(mean, cov):
    a = cov * mean / 1.2825; u = mean - 0.5772 * a; return u, a

def form(W, m_unit, m_dead, wk, V_w=0.25, mu_theta=1.0, V_theta=0.10, V_fy=0.06, fy_ratio=1.10):
    """HL-RF FORM. g = fy*W - theta*(m_unit*w + m_dead); fy LN, theta LN, w Gumbel (50-a maxima, mean = wk/(1-0.45V))."""
    mu_fy = F_O * fy_ratio; s_fy = math.sqrt(math.log(1 + V_fy**2)); m_fy = math.log(mu_fy) - 0.5 * s_fy**2
    s_th = math.sqrt(math.log(1 + V_theta**2)); m_th = math.log(mu_theta) - 0.5 * s_th**2
    mu_w = wk / (1 - 0.45 * V_w); uw, aw = _gumbel_params(mu_w, V_w)
    def T(u):
        fy = math.exp(m_fy + s_fy * u[0]); th = math.exp(m_th + s_th * u[1])
        p = st.norm.cdf(u[2]); p = min(max(p, 1e-300), 1 - 1e-16)
        w = uw - aw * math.log(-math.log(p))
        return fy, th, w
    def g(u):
        fy, th, w = T(u); return fy * W - th * (m_unit * w + m_dead)
    u = np.zeros(3)
    for it in range(100):
        g0 = g(u); h = 1e-6
        grad = np.array([(g(u + h * np.eye(3)[k]) - g0) / h for k in range(3)])
        un = (grad @ u - g0) / (grad @ grad) * grad
        if np.linalg.norm(un - u) < 1e-8:
            u = un; break
        u = un
    beta = float(np.linalg.norm(u)) * (1 if g(np.zeros(3)) > 0 else -1)
    return dict(beta=beta, u_star=u.tolist(), x_star=list(T(u)), iterations=it + 1, mu_w=mu_w)

def importance_sampling(W, m_unit, m_dead, wk, res, n=200000, seed=0, **kw):
    """Importance sampling centred on the FORM design point (independent check of beta)."""
    V_w = kw.get("V_w", 0.25); mu_theta = kw.get("mu_theta", 1.0); V_theta = kw.get("V_theta", 0.10); V_fy = kw.get("V_fy", 0.06); fy_ratio = kw.get("fy_ratio", 1.10)
    rng = np.random.default_rng(seed); us = np.array(res["u_star"])
    U = rng.standard_normal((n, 3)) + us
    mu_fy = F_O * fy_ratio; s_fy = math.sqrt(math.log(1 + V_fy**2)); m_fy = math.log(mu_fy) - 0.5 * s_fy**2
    s_th = math.sqrt(math.log(1 + V_theta**2)); m_th = math.log(mu_theta) - 0.5 * s_th**2
    mu_w = wk / (1 - 0.45 * V_w); uw, aw = _gumbel_params(mu_w, V_w)
    fy = np.exp(m_fy + s_fy * U[:, 0]); th = np.exp(m_th + s_th * U[:, 1])
    p = np.clip(st.norm.cdf(U[:, 2]), 1e-300, 1 - 1e-16); w = uw - aw * np.log(-np.log(p))
    fail = fy * W - th * (m_unit * w + m_dead) < 0
    wgt = np.exp(-0.5 * (U**2).sum(1) + 0.5 * ((U - us)**2).sum(1))
    pf = (fail * wgt).mean(); cov = (fail * wgt).std() / math.sqrt(n) / max(pf, 1e-300)
    return dict(pf=pf, beta=float(-st.norm.ppf(pf)) if pf > 0 else float("inf"), cov_pf=cov)

def design(case, H, n_storeys, load="louvre", V_w=0.25, mu_theta=1.0, beta_t=3.8, reliability=True):
    wk = WIND[case]["wk"]
    for sec in catalogue():
        c = beam_check(case, H, n_storeys, sec, load)
        if c["util_uls"] > 1 or c["util_sls"] > 1:
            continue
        fr = form(sec["W"], c["m_unit"], c["m_dead"], wk, V_w=V_w, mu_theta=mu_theta)
        if reliability and fr["beta"] < beta_t:
            continue
        return dict(section=sec, checks=c, form=fr)
    raise RuntimeError("no section")

def frame_mass(b, P, x, designs):
    """Aluminium mass (kg) of support frames for louvres (windowed facades) and BIPV (equator-facing facade)."""
    H = b["storey_h"]; n = b["floors"]; m = 0.0
    lens = {}
    for z in P["zs"]:
        for p1, p2, lab, az in z["ext"]:
            if z["floor"] == 0:
                lens[lab] = lens.get(lab, 0) + math.dist(p1, p2)
    cover = set()
    if x.get("louvre"): cover |= set(lens)
    EQ = b.get("equator", "S")
    if x.get("bipv", 0) > 0.01: cover |= {EQ}
    for lab in cover:
        d = designs["bipv" if (lab == EQ and x.get("bipv", 0) > 0.01) else "louvre"]
        frac = x["bipv"] if (lab == EQ and x.get("bipv", 0) > 0.01 and not x.get("louvre")) else 1.0
        npost = int(math.ceil(lens[lab] * frac / SPACING)) + 1
        m += npost * n * H * d["section"]["mass"] + (n * 2) * lens[lab] * frac * RAIL["A"] * RHO_AL
    return m
