"""R8: quality control of the direct-normal irradiance (DNI) in the design-year Xi'an weather file (CSWD) and the sensitivity
of the reported Xi'an results to it.
Check: QCRad limits for DNI (Long and Shi 2008, Open Atmos. Sci. J. 2, 23-37): the extraterrestrial DNI Sa (pvlib) as the
physically possible maximum, and the configurable second-level (climatological) maximum Sa*D3*cos(z)^0.2 + 15 W/m2 with D3 = 0.95. Closure GHI = DHI + DNI*cos(z) is checked as well.
Correction for the sensitivity run only: in hours that fail the climatological limit, DNI is re-derived from the file's own GHI with
the Erbs decomposition (pvlib) and DHI is set to GHI - DNI*cos(z), so that GHI (and the closure) are preserved. All other hours and
fields are unchanged. The corrected file is written to wx/ (it does not replace the author's file).
Then the seven reported Xi'an designs are re-evaluated with the unchanged model (5R1C + EnergyPlus-trained correction) on the
original and on the corrected file. Outputs: results/r8_xian_dni_qc.json, wx/Xian_CSWD_DNIqc.epw"""
from common import *
import pvlib, pandas as pd, hashlib
SRC = CS.EPW["Xian"]; os.makedirs("wx", exist_ok=True); DST = os.path.abspath("wx/Xian_CSWD_DNIqc.epw")
b, _, cal = CS.setup("Xian"); cl = fast.Climate(b, SRC)
cz = np.cos(np.radians(cl.zen)); S0a = cl.dni_extra
lim_pp = S0a; lim_er = 0.95 * S0a * np.clip(cz, 0, None) ** 0.2 + 15
day = cl.zen < 90
fail_pp = day & (cl.dni > lim_pp); fail_er = day & (cl.dni > lim_er)
clos = day & (cl.ghi > 50); cres = (cl.dhi + cl.dni * np.clip(cz, 0, None) - cl.ghi)[clos]
tz = "Etc/GMT%+d" % (-int(b["tz"])); idx = pd.date_range("2001-01-01 00:30", periods=8760, freq="h", tz=tz)
erbs = pvlib.irradiance.erbs(cl.ghi, cl.zen, idx)
dni_new = cl.dni.copy(); dni_new[fail_er] = np.nan_to_num(np.asarray(erbs["dni"]))[fail_er]
dni_new = np.minimum(dni_new, np.where(day, lim_er, 0))
dhi_new = cl.dhi.copy(); dhi_new[fail_er] = np.clip(cl.ghi - dni_new * np.clip(cz, 0, None), 0, None)[fail_er]
lines = open(SRC, encoding="latin-1").read().splitlines(); hdr = lines[:8]; body = lines[8:]
assert len(body) == 8760
out = []
for i, ln in enumerate(body):
    f = ln.split(",")
    if fail_er[i]:
        f[14] = f"{dni_new[i]:.0f}"; f[15] = f"{dhi_new[i]:.0f}"
    out.append(",".join(f))
open(DST, "w", encoding="latin-1", newline="\r\n").write("\n".join(hdr + out) + "\n")
cl2 = fast.Climate(b, DST)
assert np.allclose(cl2.ghi, cl.ghi) and np.allclose(cl2.te, cl.te)
mon = lambda a: [float(a[cl.month == m].sum() / 1000) for m in range(1, 13)]
fac = {}
for az in sorted(cl.poa):
    fac[str(az)] = dict(original=float(sum(cl.poa[az]) .sum() / 1000), corrected=float(sum(cl2.poa[az]).sum() / 1000),
                        original_monthly=mon(sum(cl.poa[az])), corrected_monthly=mon(sum(cl2.poa[az])))
qc = dict(source=SRC, sha256=hashlib.sha256(open(SRC, "rb").read()).hexdigest(), corrected_file=DST,
          sha256_corrected=hashlib.sha256(open(DST, "rb").read()).hexdigest(),
          hours_fail_physically_possible=int(fail_pp.sum()), hours_fail_climatological=int(fail_er.sum()), max_dni=float(cl.dni.max()),
          dni_annual_kwh_m2=float(cl.dni.sum() / 1000), dni_in_failed_hours_kwh_m2=float(cl.dni[fail_er].sum() / 1000),
          dni_annual_corrected_kwh_m2=float(dni_new.sum() / 1000), ghi_annual_kwh_m2=float(cl.ghi.sum() / 1000),
          closure_median_abs_w_m2=float(np.median(np.abs(cres))), closure_p95_abs_w_m2=float(np.percentile(np.abs(cres), 95)),
          failed_by_hour=np.bincount((np.arange(8760) % 24)[fail_er], minlength=24).tolist(),
          failed_by_month=np.bincount(cl.month[fail_er] - 1, minlength=12).tolist(), facade_irradiation=fac)
# other two cases: same checks (no correction)
for case in ("Harare", "Regensburg"):
    bb, _, _ = CS.setup(case); c_ = fast.Climate(bb, CS.EPW[case]); z_ = np.cos(np.radians(c_.zen)); d_ = c_.zen < 90
    qc[f"{case}_hours_fail_climatological"] = int((d_ & (c_.dni > 0.95 * c_.dni_extra * np.clip(z_, 0, None) ** 0.2 + 15)).sum())
    qc[f"{case}_max_dni"] = float(c_.dni.max())
print({k: v for k, v in qc.items() if not isinstance(v, (dict, list))}, flush=True)
KEYS = ["WLC", "B6", "heat_kwh_m2", "cool_kwh_m2", "eui_kwh_m2", "pv_kwh_m2", "UDI", "fglare", "overheat_h", "ec_changes"]
res = {}
for lab, epw in (("original", SRC), ("corrected", DST)):
    c = context("Xian", epw); fd = final_designs("Xian"); res[lab] = {}
    for k in DESIGNS:
        o = EV.evaluate(c, fd[k]["x"]); res[lab][k] = {q: float(o[q]) for q in KEYS}
    print(lab, {k: round(res[lab][k]["WLC"], 1) for k in DESIGNS}, flush=True)
CS.EPW["Xian"] = SRC
for lab in res:
    for k in DESIGNS:
        res[lab][k]["dWLC_pct_vs_D0"] = 100 * (res[lab][k]["WLC"] - res[lab]["D0"]["WLC"]) / res[lab]["D0"]["WLC"]
json.dump(dict(qc=qc, designs=res), open("results/r8_xian_dni_qc.json", "w"), indent=1)
