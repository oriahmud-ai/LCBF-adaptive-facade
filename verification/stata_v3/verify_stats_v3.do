* LCBF v3: independent statistical verification in Stata 18 (three buildings, 30 seeds, infeasible runs kept).
* Run from the folder LCBF_verification_v3:  do verify_stats_v3.do
version 18
clear all
set more off
capture log close
log using "results_stata_v3_log.txt", text replace
display "Stata " c(stata_version) "  " c(current_date) " " c(current_time)
foreach cs in harare regensburg xian {
    display _n "===== `cs' ====="
    capture confirm file "`cs'/b1_runs.csv"
    if _rc == 0 {
        foreach v in wlc_inf wlc_raw {
            import delimited using "`cs'/b1_runs.csv", clear varnames(1)
            kwallis `v', by(alg)
            display "B1 `v' KW p = " chi2tail(r(df), r(chi2_adj))
            levelsof alg, local(algs)
            foreach a of local algs {
                if "`a'" != "NSGA-II" {
                    preserve
                    keep if alg == "NSGA-II" | alg == "`a'"
                    quietly ranksum `v', by(alg)
                    display "B1 `v' ranksum NSGA-II vs `a': p = " 2*normprob(-abs(r(z)))
                    restore
                }
            }
        }
        import delimited using "`cs'/b1_runs.csv", clear varnames(1)
        tabulate alg feasible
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
        import delimited using "`cs'/b4_runs.csv", clear varnames(1)
        keep if order == "physics"
        spearman l1 l1agg
        display "B4 Spearman L1 vs L1_agg (physics incumbents) rho = " r(rho)
    }
}
* Regensburg 2018 out-of-sample goodness of fit (Eq. 16, p = 0) for every structure
import delimited using "regensburg/recal_2018.csv", clear varnames(1)
levelsof set, local(sets)
foreach s of local sets {
    foreach o in heat cool {
        preserve
        keep if set == "`s'" & out == "`o'"
        generate e = sim - meas
        generate e2 = e^2
        quietly summarize meas
        local mb = r(mean)
        local n = r(N)
        generate d2 = (meas-`mb')^2
        quietly summarize e
        local nmbe = 100*r(sum)/(`n'*`mb')
        quietly summarize e2
        local sse = r(sum)
        quietly summarize d2
        display "`s' `o': NMBE = " %7.2f `nmbe' "  CVRMSE = " %7.2f 100*sqrt(`sse'/`n')/`mb' "  R2(Eq.16) = " %6.3f 1-`sse'/r(sum)
        restore
    }
}
* Xi'an leave-one-month-out (each variant)
import delimited using "xian/lomo.csv", clear varnames(1)
levelsof variant, local(vs)
foreach v of local vs {
    preserve
    keep if variant == "`v'"
    generate e = loo - meas
    generate e2 = e^2
    quietly summarize meas
    local mb = r(mean)
    local n = r(N)
    generate d2 = (meas-`mb')^2
    quietly summarize e
    local nmbe = 100*r(sum)/(`n'*`mb')
    quietly summarize e2
    local sse = r(sum)
    quietly summarize d2
    display "xian `v' LOMO: NMBE = " %7.2f `nmbe' "  CVRMSE = " %7.2f 100*sqrt(`sse'/`n')/`mb' "  R2(Eq.16) = " %6.3f 1-`sse'/r(sum)
    restore
}
log close
