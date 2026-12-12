"""Annual Radiance daylight and glare for representative zones (two-phase daylight-coefficient method).

For each zone and louvre state (retracted / deployed) a daylight-coefficient matrix is computed with rcontrib
(Reinhart MF:1, 146 patches incl. ground) for a work-plane grid (0.8 m, 0.6 m spacing, 0.5 m edge offset) and one
vertical eye-point sensor (1.2 m, zone centre, facing the main window). The sky matrix comes from gendaymtx on the
same EPW. Electrochromic tint states are applied by scaling the clear-state result by the ratio of visible
transmittances (a single glazing layer is crossed once by all daylight; verified explicitly for one zone against a
dark-state run). Direct-only coefficients (-ab 0 with gendaymtx -d) give ASE.
Metrics on occupied daylit hours: UDI(100-2000 lx), sDA(300 lx, 50 %), ASE(1000 lx, 250 h, clear and retracted),
DGPs = 6.22e-5 Ev + 0.184 and the fraction of hours with DGPs > 0.40; evalglare DGP for sampled hours.
Interior reflectances (A): floor 0.2, walls 0.5, ceiling 0.7; louvre slats 0.5 (80 mm, 70 mm pitch, 45 deg).
"""
import os, math, subprocess, numpy as np
import pyradiance
from . import model as M, fast
from .idf import window_states

BIN = os.path.join(os.path.dirname(pyradiance.__file__), "bin")
LIB = os.path.join(os.path.dirname(pyradiance.__file__), "lib")
ENV = dict(os.environ, PATH=BIN + ":" + os.environ.get("PATH", ""), RAYPATH=".:" + LIB)


def sh(cmd, cwd, stdin=None, out=None):
    r = subprocess.run(cmd, shell=True, cwd=cwd, env=ENV, input=stdin, stdout=subprocess.PIPE if out is None else open(os.path.join(cwd, out), "wb"),
                       stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd}: {r.stderr.decode()[:500]}")
    return r.stdout


def tn_from_T(T):
    """Radiance 'glass' transmissivity for normal-incidence visible transmittance T."""
    T = max(T, 1e-4)
    return (math.sqrt(0.8402528435 + 0.0072522239 * T * T) - 0.9166530661) / 0.0036261119 / T


def poly(name, mat, pts):
    s = f"{mat} polygon {name}\n0\n0\n{3 * len(pts)}\n"
    return s + "\n".join(f"  {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}" for p in pts) + "\n"


def zone_scene(b, x, zone, P, louvre=False, vt=None):
    """Radiance description of one zone (local coordinates as in the model; z = 0 at the zone floor)."""
    H = b["storey_h"]; out = []
    out.append("void plastic floor_m 0 0 5 .2 .2 .2 0 0\nvoid plastic wall_m 0 0 5 .5 .5 .5 0 0\nvoid plastic ceil_m 0 0 5 .7 .7 .7 0 0\n")
    out.append("void plastic ext_m 0 0 5 .3 .3 .3 0 0\nvoid plastic slat_m 0 0 5 .5 .5 .5 0 0\n")
    tn = tn_from_T(vt)
    out.append(f"void glass glaz_m 0 0 3 {tn:.4f} {tn:.4f} {tn:.4f}\n")
    pg = zone["poly"]
    out.append(poly("floor", "floor_m", [(p[0], p[1], 0) for p in pg[::-1]]))
    out.append(poly("ceiling", "ceil_m", [(p[0], p[1], H) for p in pg]))
    wins = []
    for k in range(len(pg)):
        p1, p2 = pg[k], pg[(k + 1) % len(pg)]
        ext = [e for e in zone["ext"] if (tuple(e[0]), tuple(e[1])) == (tuple(p1), tuple(p2))]
        Lw = math.dist(p1, p2); ux, uy = (p2[0] - p1[0]) / Lw, (p2[1] - p1[1]) / Lw
        nx, ny = uy, -ux  # outward normal
        wall = [(p1[0], p1[1], 0), (p2[0], p2[1], 0), (p2[0], p2[1], H), (p1[0], p1[1], H)]
        if not ext:
            out.append(poly(f"iw{k}", "wall_m", wall)); continue
        lab = ext[0][2]; wwr = M.wwr_of(b, x, lab)
        if wwr <= 0:
            out.append(poly(f"w{k}", "wall_m", wall)); continue
        ww = Lw - 0.4; wh = min(H - 0.3, wwr * Lw * H / ww)
        sill = min(0.9, H - 0.3 - wh); top = sill + wh
        a = 0.2
        def P3(s, z): return (p1[0] + ux * s, p1[1] + uy * s, z)
        # wall with a hole: four pieces around the window
        out.append(poly(f"w{k}a", "wall_m", [P3(0, 0), P3(Lw, 0), P3(Lw, sill), P3(0, sill)]))
        out.append(poly(f"w{k}b", "wall_m", [P3(0, top), P3(Lw, top), P3(Lw, H), P3(0, H)]))
        out.append(poly(f"w{k}c", "wall_m", [P3(0, sill), P3(a, sill), P3(a, top), P3(0, top)]))
        out.append(poly(f"w{k}d", "wall_m", [P3(a + ww, sill), P3(Lw, sill), P3(Lw, top), P3(a + ww, top)]))
        out.append(poly(f"win{k}", "glaz_m", [P3(a, sill), P3(a + ww, sill), P3(a + ww, top), P3(a, top)]))
        wins.append(dict(k=k, lab=lab, c=((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2, (sill + top) / 2), n=(nx, ny), w=ww, h=wh, area=ww * wh))
        # exterior reveal/obstruction: hood (overhang) above the window
        hd = x.get("hood", 0.0)
        if hd > 0.01:
            out.append(poly(f"hood{k}", "ext_m", [(p1[0] + ux * a, p1[1] + uy * a, top + 0.05), (p1[0] + ux * (a + ww), p1[1] + uy * (a + ww), top + 0.05),
                                                   (p1[0] + ux * (a + ww) + nx * hd, p1[1] + uy * (a + ww) + ny * hd, top + 0.05),
                                                   (p1[0] + ux * a + nx * hd, p1[1] + uy * a + ny * hd, top + 0.05)]))
        if louvre:
            n_sl = int(wh / 0.07); dep = 0.08; off = 0.10
            for j in range(n_sl):
                z = sill + (j + 0.5) * 0.07; dz = dep * math.sin(math.radians(45)) / 2; dh = dep * math.cos(math.radians(45)) / 2
                o = off + dh
                q = [(p1[0] + ux * a + nx * (o - dh), p1[1] + uy * a + ny * (o - dh), z + dz), (p1[0] + ux * (a + ww) + nx * (o - dh), p1[1] + uy * (a + ww) + ny * (o - dh), z + dz),
                     (p1[0] + ux * (a + ww) + nx * (o + dh), p1[1] + uy * (a + ww) + ny * (o + dh), z - dz), (p1[0] + ux * a + nx * (o + dh), p1[1] + uy * a + ny * (o + dh), z - dz)]
                out.append(poly(f"sl{k}_{j}", "slat_m", q))
    # ground plane outside (reflectance 0.2) for diffuse ground reflection is represented by the ground patch of the sky
    return "".join(out), wins


def sensors(zone, wins, H):
    from matplotlib.path import Path
    pg = np.array(zone["poly"]); pth = Path(pg)
    xs = np.arange(pg[:, 0].min() + 0.5, pg[:, 0].max() - 0.5 + 1e-9, 0.6); ys = np.arange(pg[:, 1].min() + 0.5, pg[:, 1].max() - 0.5 + 1e-9, 0.6)
    pts = [(X, Y) for X in xs for Y in ys if pth.contains_point((X, Y), radius=-0.5) or pth.contains_point((X, Y))]
    # keep points >= 0.5 m from every edge
    def dseg(p, a, b_):
        a, b_, p = np.array(a), np.array(b_), np.array(p); t = np.clip(np.dot(p - a, b_ - a) / np.dot(b_ - a, b_ - a), 0, 1); return np.linalg.norm(p - (a + t * (b_ - a)))
    pts = [p for p in pts if pth.contains_point(p) and min(dseg(p, pg[i], pg[(i + 1) % len(pg)]) for i in range(len(pg))) >= 0.5]
    grid = [f"{p[0]:.3f} {p[1]:.3f} 0.8 0 0 1" for p in pts]
    w = max(wins, key=lambda w: w["area"]); cx, cy = np.mean(pg[:, 0]), np.mean(pg[:, 1])
    # eye: zone centroid, 1.2 m, looking towards the main window
    eye = f"{cx:.3f} {cy:.3f} 1.2 {w['n'][0]:.4f} {w['n'][1]:.4f} 0"
    return grid, eye, (cx, cy, w)


SKY = ("#@rfluxmtx h=u\nvoid glow groundglow 0 0 4 1 1 1 0\ngroundglow source ground 0 0 4 0 0 -1 180\n"
       "#@rfluxmtx h=r1 u=+Y\nvoid glow skyglow 0 0 4 1 1 1 0\nskyglow source skydome 0 0 4 0 0 1 180\n")


def dc_matrix(wd, scene, pts, ab=5, ad=4096, tag="dc"):
    open(os.path.join(wd, f"{tag}.rad"), "w").write(scene)
    open(os.path.join(wd, "sky.rad"), "w").write(SKY)
    open(os.path.join(wd, f"{tag}.pts"), "w").write("\n".join(pts) + "\n")
    opt = f"-ab {ab} -ad {ad} -as {ad // 4} -lw {1.0 / ad / 2:.2e} -dj 0" if ab > 0 else "-ab 0"
    sh(f"rfluxmtx -I+ {opt} -n 1 -faf - sky.rad {tag}.rad < {tag}.pts > {tag}.mtx", wd)
    return f"{tag}.mtx"


def illum(wd, mtx, smx, npts):
    raw = sh(f"dctimestep -of {mtx} {smx}", wd)  # binary floats, RGB per point per time step
    a = np.frombuffer(raw[raw.index(b"\n\n") + 2:] if raw.startswith(b"#?") else raw, dtype=np.float32)
    hdr = raw[:raw.index(b"\n\n")].decode(errors="ignore") if raw.startswith(b"#?") else ""
    nrows = int([l for l in hdr.split("\n") if "NROWS=" in l][0].split("=")[1]) if "NROWS=" in hdr else npts
    assert nrows == npts, (nrows, npts)
    a = a.reshape(npts, -1, 3).transpose(1, 0, 2)      # dctimestep: one row per sensor, one column per time step
    return 179.0 * (0.265 * a[..., 0] + 0.670 * a[..., 1] + 0.065 * a[..., 2])  # (hours, points) lux


def sky_matrices(wd, epw):
    if not os.path.exists(os.path.join(wd, "sky_full.smx")):
        sh(f"epw2wea {epw} weather.wea", wd)
        sh("gendaymtx -m 1 -of -O0 weather.wea > sky_full.smx", wd)
        sh("gendaymtx -m 1 -of -O0 -d weather.wea > sky_direct.smx", wd)
    return "sky_full.smx", "sky_direct.smx"
