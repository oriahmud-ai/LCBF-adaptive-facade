"""Run EnergyPlus 25.2 through its Python API (pyenergyplus-lbnl wheel) and read hourly results from SQLite."""
import os, sqlite3, subprocess, sys, json, numpy as np, pandas as pd

RUNNER = r'''
import sys
from pyenergyplus.api import EnergyPlusAPI
api = EnergyPlusAPI(); s = api.state_manager.new_state()
api.runtime.set_console_output_status(s, False)
sys.exit(api.runtime.run_energyplus(s, sys.argv[1:]))
'''

def run(idf, epw, outdir, timeout=900):
    rp = os.path.join(outdir, "_run.py")
    open(rp, "w").write(RUNNER)
    r = subprocess.run([sys.executable, rp, "-w", epw, "-d", outdir, idf], capture_output=True, text=True, timeout=timeout)
    err = open(os.path.join(outdir, "eplusout.err")).read() if os.path.exists(os.path.join(outdir, "eplusout.err")) else ""
    ok = "EnergyPlus Completed Successfully" in err
    if not ok:
        sev = [l for l in err.splitlines() if "** Severe" in l or "**  Fatal" in l][:10]
        raise RuntimeError("EnergyPlus failed: " + "\n".join(sev))
    return err

def hourly(outdir, var):
    con = sqlite3.connect(os.path.join(outdir, "eplusout.sql"))
    q = """SELECT d.KeyValue, t.Month, t.Day, t.Hour, r.Value FROM ReportData r
           JOIN ReportDataDictionary d ON r.ReportDataDictionaryIndex=d.ReportDataDictionaryIndex
           JOIN Time t ON r.TimeIndex=t.TimeIndex WHERE d.Name=? AND (t.EnvironmentPeriodIndex IN
           (SELECT EnvironmentPeriodIndex FROM EnvironmentPeriods WHERE EnvironmentType=3))"""
    df = pd.read_sql_query(q, con, params=(var,)); con.close()
    if df.empty:
        return df
    return df.pivot_table(index=["Month", "Day", "Hour"], columns="KeyValue", values="Value").sort_index()

def warnings(err):
    import re
    m = re.search(r"Completed Successfully-- (\d+) Warning; (\d+) Severe", err)
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)
