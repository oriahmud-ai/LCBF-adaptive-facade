"""Shared helpers for the revision analyses (R1-R7). Uses the unchanged LCBF library from the public repository."""
import sys, os, json, warnings; warnings.filterwarnings("ignore")
REPO = os.environ.get("LCBF_ROOT", "/home/user/oriahmud-ai/lcbf-adaptive-facade")
sys.path.insert(0, os.path.join(REPO, "scripts"))
import numpy as np
import case_setup as CS
from lcbf_mc import evaluate as EV, fast, model as M, lca, structure as S, OUT
WD = os.path.join(REPO, "data", "derived", "weather")
CASES = ["Harare", "Regensburg", "Xian"]
HIST = {"Harare": os.path.join(WD, "Harare_ISD-POWER_2022.epw"),
        "Regensburg": os.path.join(WD, "DEU_Regensburg_DWD_2018.epw"),
        "Xian": os.path.join(WD, "Xian_ISD-POWERbc_2022.epw")}
DESIGNS = ["D0", "D0_ECL", "O1", "O2", "B1_best", "B4_a0", "B4_a0.05"]

def final_designs(case):
    return json.load(open(os.path.join(OUT, case.lower(), "optimisation_v3", "final_designs.json")))

def wlc_results(case):
    return json.load(open(os.path.join(OUT, case.lower(), "wlc_v3", "wlc_results.json")))

def context(case, epw):
    """Case context (calibrated parameters, glare k, EnergyPlus correction) driven by weather file epw."""
    CS.EPW[case] = epw                      # typical-year file not redistributed: substitute the given weather
    b, _, cal = CS.setup(case)
    c = EV.Context(b, epw, cal)
    c.load_gp(os.path.join(OUT, case.lower(), "correction_v2", "correction_v2.pkl"))
    return c
