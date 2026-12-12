* LCBF-MC v2: independent statistical verification in Stata 18 (three buildings, 30 seeds).
* Run from the folder LCBF_verification_v2:  do verify_stats_v2.do
version 18
clear all
set more off
capture log close
log using "results_stata_v2_log.txt", text replace
display "Stata " c(stata_version) "  " c(current_date) " " c(current_time)
foreach cs in harare regensburg xian {
    display _n "===== `cs' ====="
    capture confirm file "`cs'/b1_runs.csv"
    if _rc == 0 {
        import delimited using "`cs'/b1_runs.csv", clear varnames(1)
        kwallis wlc, by(alg)
        display "B1 KW p = " chi2tail(r(df), r(chi2_adj))
        levelsof alg, local(algs)
        foreach a of local algs {
            if "`a'" != "NSGA-II" {
                preserve
                keep if alg == "NSGA-II" | alg == "`a'"
                quietly ranksum wlc, by(alg)
                display "B1 ranksum NSGA-II vs `a': p = " 2*normprob(-abs(r(z)))
                restore
            }
        }
    }
    capture confirm file "`cs'/b4_runs.csv"
    if _rc == 0 {
        foreach ord in physics surrogate {
            foreach al in 1 2 5 10 {
                import delimited using "`cs'/b4_runs.csv", clear varnames(1)
                keep if order == "`ord'"
                generate a = round(alpha*100)
                keep if a == 0 | a == `al'
                keep seed a l1
                reshape wide l1, i(seed) j(a)
                capture noisily quietly signrank l10 = l1`al'
                if _rc == 0 display "B4 `ord' alpha `al'%: signrank p = " 2*normprob(-abs(r(z))) "  n = " r(N)
            }
        }
    }
}
* calibration goodness of fit (Eq. 16), Regensburg monthly, p = 0
import delimited using "regensburg/calib_monthly.csv", clear varnames(1)
levelsof set, local(sets)
foreach s of local sets {
    foreach o in heat cool {
        preserve
        keep if set == "`s'" & out == "`o'"
        generate e = sim - meas
        quietly summarize meas
        local mb = r(mean)
        local n = r(N)
        generate e2 = e^2
        quietly summarize e
        local nmbe = 100*r(sum)/(`n'*`mb')
        quietly summarize e2
        local sse = r(sum)
        local cv = 100*sqrt(`sse'/`n')/`mb'
        generate d2 = (meas-`mb')^2
        quietly summarize d2
        display "`s' `o': NMBE = " %7.2f `nmbe' "  CVRMSE = " %7.2f `cv' "  R2(Eq.16) = " %6.3f 1-`sse'/r(sum)
        restore
    }
}
import delimited using "xian/calib_monthly.csv", clear varnames(1)
foreach v in cal loo {
    generate e_`v' = `v' - meas
    generate e2_`v' = e_`v'^2
    quietly summarize meas
    local mb = r(mean)
    local n = r(N)
    generate d2_`v' = (meas-`mb')^2
    quietly summarize e_`v'
    local nmbe = 100*r(sum)/(`n'*`mb')
    quietly summarize e2_`v'
    local sse = r(sum)
    quietly summarize d2_`v'
    display "xian `v': NMBE = " %7.2f `nmbe' "  CVRMSE = " %7.2f 100*sqrt(`sse'/`n')/`mb' "  R2(Eq.16) = " %6.3f 1-`sse'/r(sum)
}
log close
