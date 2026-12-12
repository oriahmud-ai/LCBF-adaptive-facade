"""ASE1000,250 with a sun-source (5-phase style) direct matrix. Replaces the -ab 0 rfluxmtx 'Edirect' of run_radiance.py,
which is zero because sky patches modelled as glow are not sampled as light sources at -ab 0 (bug found 2026-12-11).
Suns: 5185 Reinhart MF:6 patches as 'light' sources (reinsrc.cal), rcontrib -ab 0 (direct only, clear glazing,
louvres retracted, per LM-83), sun matrix gendaymtx -5 0.533 -d -m 6. Output radiance/ase_v2.json
Usage: python3 radiance_ase.py CASE [design ...]"""
import warnings; warnings.filterwarnings("ignore")
import sys, os, json, time, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
CASE = sys.argv[1]; DES = sys.argv[2:] or ["D0", "D0_ECL", "O1", "O2", "B1_best", "B4_a0", "B4_a0.05"]
sys.argv = [sys.argv[0], CASE]
from lcbf_mc import model as M, fast, radiance as R, OUT
from lcbf_mc.idf import window_states
from case_setup import setup
from run_radiance import ZONES, design
import radiance_metrics as RM

OD = os.path.join(OUT, CASE.lower(), "radiance")


def sun_dc(wd, scene, pts):
    open(os.path.join(wd, "room.rad"), "w").write(scene)
    if not os.path.exists(os.path.join(wd, "suns.rad")):
        R.sh("cnt 5185 | rcalc -e MF:6 -f reinsrc.cal -e Rbin=recno -o 'solar${recno} source sun 0 0 4 ${Dx} ${Dy} ${Dz} 0.533' > suns0.rad", wd)
        mats = "".join(f"void light solar{i} 0 0 3 1e6 1e6 1e6\n" for i in range(1, 5186))
        open(os.path.join(wd, "suns.rad"), "w").write(mats + open(os.path.join(wd, "suns0.rad")).read())
        open(os.path.join(wd, "suns.mod"), "w").write("".join(f"solar{i}\n" for i in range(1, 5186)))
    R.sh("oconv suns.rad room.rad > s.oct", wd)
    open(os.path.join(wd, "g.pts"), "w").write("\n".join(pts) + "\n")
    R.sh("rcontrib -I+ -ab 0 -dc 1 -dt 0 -dj 0 -ds 0 -faf -n 1 -M suns.mod s.oct < g.pts > sun.mtx", wd)
    return "sun.mtx"


def sun_smx(wd, epw):
    wd = f"/tmp/ase_sky_{CASE}"; os.makedirs(wd, exist_ok=True)
    if not os.path.exists(os.path.join(wd, "sun_full.smx")):
        R.sh(f"epw2wea {epw} weather.wea", wd)
        R.sh("gendaymtx -5 0.533 -d -m 6 -of -O0 weather.wea > sun_full.smx", wd)
    return os.path.join(wd, "sun_full.smx")


if __name__ == "__main__":
    b, epw, cal = setup(CASE); res = {}
    fn = os.path.join(OD, "ase_v2.json"); res = json.load(open(fn)) if os.path.exists(fn) else {}
    for name in DES:
        t0 = time.time(); x = design(name); cl = fast.Climate(b, epw); P = fast.build(b, x, cl, cal)
        ctxs = M.xian_schedules(cl.start_day) if b["use"] == "residential" else M.office_schedules(b, cl.start_day)
        r = fast.simulate(b, x, cl, calib=cal, sched=ctxs); occh = r["occh"]
        vt0 = window_states(b, x)[0][1]; zr = {}
        for zn in ZONES[CASE]:
            z = [z for z in M.zones(b) if z["name"] == zn][0]
            sc, wins = R.zone_scene(b, x, z, P, False, vt0)
            grid, eye, _ = R.sensors(z, wins, b["storey_h"])
            wd = f"/tmp/ase_{CASE}_{name}_{zn}"; os.makedirs(wd, exist_ok=True)
            m = sun_dc(wd, sc, grid); s = sun_smx(wd, epw)
            s2 = os.path.join(os.path.dirname(s), "sun.smx")
            if not os.path.exists(s2):   # ground row first in gendaymtx output: remove it once per case
                hdr = R.sh(f"getinfo {s}", wd).decode()
                nr = int([l for l in hdr.split("\n") if "NROWS=" in l][0].split("=")[1])
                ncol = int([l for l in hdr.split("\n") if "NCOLS=" in l][0].split("=")[1])
                raw = open(s, "rb").read(); h = raw.index(b"\n\n") + 2
                a = np.frombuffer(raw[h:], dtype=np.float32).reshape(nr, ncol, 3)[nr - 5185:]
                hd = "#?RADIANCE\nNROWS=5185\nNCOLS=%d\nNCOMP=3\nFORMAT=float\n\n" % ncol
                open(s2, "wb").write(hd.encode() + a.astype(np.float32).tobytes()); del raw, a
            Ed = R.illum(wd, m, s2, len(grid))   # (8760, npts) lux, direct sun only
            for f in ("sun.mtx", "s.oct"): 
                try: os.remove(os.path.join(wd, f))
                except OSError: pass
            Eo = Ed[occh]
            ase = float(((Eo > 1000).sum(0) > 250).mean())
            zr[zn] = dict(ASE1000_250=ase, max_hours_over_1000=int((Eo > 1000).sum(0).max()), mean_hours_over_1000=float((Eo > 1000).sum(0).mean()),
                          peak_direct_lux=float(Ed.max()))
        res[name] = dict(zones=zr, mean_over_zones=dict(ASE1000_250=float(np.mean([v["ASE1000_250"] for v in zr.values()]))), seconds=time.time() - t0)
        print(CASE, name, round(res[name]["mean_over_zones"]["ASE1000_250"], 3), {k: (round(v["ASE1000_250"], 2), v["max_hours_over_1000"]) for k, v in zr.items()}, flush=True)
        json.dump(res, open(fn, "w"), indent=1)
