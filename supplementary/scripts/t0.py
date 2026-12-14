from common import *
import time
for case in CASES:
    c = context(case, HIST[case]); fd = final_designs(case)
    for k in ["D0", "D0_ECL", "B1_best"]:
        t = time.time(); o = EV.evaluate(c, fd[k]["x"])
        r = fd[k]["r"]
        print(case, k, "WLC %.1f (TMY %.1f) upfront %.2f (TMY %.2f) B4 %.2f (%.2f) heat %.1f (%.1f) cool %.1f (%.1f) UDI %.3f (%.3f) oh %.0f (%.0f) %.2fs" % (
            o["WLC"], r["WLC"], o["upfront"], r["upfront"], o["B4"], r["B4"], o["heat_kwh_m2"], r["heat_kwh_m2"], o["cool_kwh_m2"], r["cool_kwh_m2"], o["UDI"], r["UDI"], o["overheat_h"], r["overheat_h"], time.time() - t))
