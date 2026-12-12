"""Task 6: annual Radiance daylight and glare for all three buildings.
Usage: python3 run_radiance.py CASE [design_json_key ...]
Designs: 'D0' (as drawn) and any design stored in outputs/<case>/optimisation_v2/designs.json.
Outputs: outputs/<case>/radiance/<design>/<zone>.npz (per-facade daylight-coefficient results) and radiance_results.json.
"""
import warnings; warnings.filterwarnings("ignore")
import sys, os, json, time, math, numpy as np, multiprocessing as mp
sys.path.insert(0, os.path.dirname(__file__))
from lcbf_mc import model as M, fast, radiance as R, OUT
from lcbf_mc.idf import window_states
from case_setup import setup

CASE = sys.argv[1]; DES = sys.argv[2:] or ["D0"]
ZONES = {"Regensburg": ["F2_S", "F2_E", "F2_N", "F2_W"], "Xian": ["F3_Z1", "F3_Z2", "F3_Z3", "F3_Z4"], "Harare": ["F1_N", "F1_S"]}
OD = os.path.join(OUT, CASE.lower(), "radiance"); os.makedirs(OD, exist_ok=True)
AB, AD = 5, 4096


def design(name):
    b, epw, cal = setup(CASE)
    if name == "D0":
        return M.as_drawn(b)
    if name == "D0_ECL":   # as drawn + EC glazing + louvres at the reference thresholds (adaptive retrofit of the drawn openings)
        return dict(M.as_drawn(b), ec=1, louvre=1)
    d = json.load(open(os.path.join(OUT, CASE.lower(), "optimisation_v2", "designs.json")))
    return M.vec_to_x(b, d[name]["v"])


def scene_for(b, x, z, P, only_fac, louvre):
    """Zone scene in which only the windows of facade `only_fac` transmit (clear state); other windows are black."""
    vt0 = window_states(b, x)[0][1]
    sc, wins = R.zone_scene(b, x, z, P, louvre, vt0)
    if only_fac is not None:
        out = []; blk = False
        for line_block in sc.split("glaz_m polygon "):
            out.append(line_block)
        # rename glazing of other facades to a black absorber
        lines = sc.split("\n"); res = []; i = 0
        labs = {f"win{w['k']}": w["lab"] for w in wins}
        while i < len(lines):
            L = lines[i]
            if L.startswith("glaz_m polygon "):
                nm = L.split()[2]
                if labs.get(nm) != only_fac:
                    L = L.replace("glaz_m", "black_m", 1)
            res.append(L); i += 1
        sc = "void plastic black_m 0 0 5 0 0 0 0 0\n" + "\n".join(res)
    return sc, wins


def job(args):
    name, zname, fac, lv, direct = args
    b, epw, cal = setup(CASE); x = design(name)
    z = [z for z in M.zones(b) if z["name"] == zname][0]
    cl = fast.Climate(b, epw); P = fast.build(b, x, cl, cal)
    wd = os.path.join("/tmp", f"rad_{CASE}_{name}_{zname}_{fac}_{lv}_{int(direct)}"); os.makedirs(wd, exist_ok=True)
    sc, wins = scene_for(b, x, z, P, fac, bool(lv))
    grid, eye, _ = R.sensors(z, wins, b["storey_h"])
    t0 = time.time()
    m = R.dc_matrix(wd, sc, grid + [eye], ab=0 if direct else AB, ad=AD)
    full, dirm = R.sky_matrices(wd, epw)
    E = R.illum(wd, m, dirm if direct else full, len(grid) + 1).astype(np.float32)
    return (name, zname, fac, lv, direct, E, time.time() - t0, len(grid))


def metrics(b, x, cl, P, occ, Ezone, states, vt_states, fac_list):
    """Ezone[(fac, lv)] = (8760, npts+1) clear-state illuminance contribution of facade fac with louvre state lv."""
    st, tint, louv = states
    n = next(iter(Ezone.values())).shape[1]
    E = np.zeros((8760, n), np.float32)
    for f in fac_list:
        t = np.asarray(st[f]) if f in st else np.zeros(8760, int)
        lv = np.asarray(louv[f]) if (isinstance(louv, dict) and f in louv) else np.zeros(8760, int)
        ratio = np.array([vt_states[int(k)] / vt_states[0] for k in t])
        E += (np.where(lv[:, None] > 0, Ezone[(f, 1)], Ezone[(f, 0)]) * ratio[:, None]).astype(np.float32)
    return E


if __name__ == "__main__":
    b, epw, cal = setup(CASE); res = {}
    for name in DES:
        x = design(name)
        cl = fast.Climate(b, epw); P = fast.build(b, x, cl, cal)
        zs = {z["name"]: z for z in M.zones(b)}
        jobs = []
        for zn in ZONES[CASE]:
            facs = sorted({e[2] for e in zs[zn]["ext"] if M.wwr_of(b, x, e[2]) > 0})
            for f in facs:
                for lv in (0, 1):
                    jobs.append((name, zn, f, lv, False))
            jobs.append((name, zn, None, 0, True))  # direct-only, all windows clear, louvres retracted (ASE)
        t0 = time.time()
        with mp.Pool(4) as pool:
            out = pool.map(job, jobs, chunksize=1)
        dd = os.path.join(OD, name); os.makedirs(dd, exist_ok=True)
        for zn in ZONES[CASE]:
            arrs = {f"E_{f}_{lv}": E for (nm, z_, f, lv, di, E, t, npt) in out if z_ == zn and not di}
            arrs["Edirect"] = [E for (nm, z_, f, lv, di, E, t, npt) in out if z_ == zn and di][0]
            np.savez_compressed(os.path.join(dd, f"{zn}.npz"), **arrs)
        res[name] = dict(jobs=len(jobs), seconds=time.time() - t0, rcontrib=dict(ab=AB, ad=AD), zones=ZONES[CASE],
                         n_points={zn: [npt for (nm, z_, f, lv, di, E, t, npt) in out if z_ == zn][0] for zn in ZONES[CASE]})
        print(name, res[name])
    fn = os.path.join(OD, "radiance_runs.json")
    old = json.load(open(fn)) if os.path.exists(fn) else {}
    old.update(res); json.dump(old, open(fn, "w"), indent=1)
