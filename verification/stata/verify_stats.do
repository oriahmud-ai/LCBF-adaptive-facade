* LCBF-MC independent statistical verification in Stata 18.
* Run from the folder LCBF_verification:  do stata/verify_stats.do
version 18
clear all
set more off
capture log close
log using "stata/results_stata_log.txt", text replace
display "Stata " c(stata_version) "  " c(current_date) " " c(current_time)
foreach cs in regensburg xian {
    display _n "===== `cs' ====="
    * --- B1: Kruskal-Wallis and Mann-Whitney (NSGA-II vs each algorithm) ---
    import delimited using "`cs'/b1_runs.csv", clear varnames(1)
    kwallis wlc, by(alg)
    display "KW p = " chi2tail(r(df), r(chi2_adj))
    levelsof alg, local(algs)
    foreach a of local algs {
        if "`a'" != "NSGA-II" {
            preserve
            keep if alg == "NSGA-II" | alg == "`a'"
            quietly ranksum wlc, by(alg) exact
            display "ranksum NSGA-II vs `a': p(normal) = " 2*normprob(-abs(r(z))) "  p(exact) = " r(p_exact)
            restore
        }
    }
    * --- B4 (EC required): paired Wilcoxon signed-rank, physics-checked selection, alpha = 5 % vs 0 ---
    import delimited using "`cs'/b4_runs.csv", clear varnames(1)
    keep if order == "physics" & (alpha == 0 | alpha == 0.05)
    generate a = round(alpha*100)
    keep seed a l1 ec wlc
    reshape wide l1 ec wlc, i(seed) j(a)
    capture noisily signrank l10 = l15, exact
    if _rc == 0 display "signrank L1 alpha 0 vs 5%: p(normal) = " 2*normprob(-abs(r(z))) "  p(exact) = " r(p_exact)
    capture noisily signrank ec0 = ec5, exact
    if _rc == 0 display "signrank EC changes: p(normal) = " 2*normprob(-abs(r(z))) "  p(exact) = " r(p_exact)
    generate pen = 100*(wlc5/wlc0 - 1)
    summarize pen
    summarize ec0 ec5 l10 l15
    * --- validation statistics (ASHRAE Guideline 14 definitions, n denominator) ---
    import delimited using "`cs'/monthly_validation.csv", clear varnames(1)
    if "`cs'" == "xian" {
        foreach v in blind calibrated loo trnsys {
            local p = cond("`v'" == "calibrated", 3, 0)
            quietly {
                generate e_`v' = `v' - measured
                summarize measured, meanonly
                local mb = r(mean)
                generate e2_`v' = e_`v'^2
                summarize e_`v', meanonly
                local nmbe = 100*r(sum)/((r(N)-`p')*`mb')
                summarize e2_`v', meanonly
                local cv = 100*sqrt(r(sum)/(r(N)-`p'))/`mb'
                correlate `v' measured
                local r2c = r(rho)^2
                generate d2_`v' = (measured - `mb')^2
                summarize d2_`v', meanonly
                local sst = r(sum)
                summarize e2_`v', meanonly
                local r2 = 1 - r(sum)/`sst'
            }
            display "`v' (p=`p'): NMBE = " %6.2f `nmbe' "  CVRMSE = " %6.2f `cv' "  R2(Eq.16) = " %6.3f `r2' "  r2(corr) = " %6.3f `r2c'
        }
    }
    else {
        levelsof run, local(runs)
        foreach r of local runs {
            foreach q in heat cool {
                quietly {
                    preserve
                    keep if run == "`r'"
                    generate e = sim_`q' - meas_`q'
                    generate e2 = e^2
                    summarize meas_`q', meanonly
                    local mb = r(mean)
                    summarize e, meanonly
                    local nmbe = 100*r(sum)/(r(N)*`mb')
                    summarize e2, meanonly
                    local cv = 100*sqrt(r(mean))/`mb'
                    correlate sim_`q' meas_`q'
                    local r2c = r(rho)^2
                    generate d2 = (meas_`q' - `mb')^2
                    summarize d2, meanonly
                    local sst = r(sum)
                    summarize e2, meanonly
                    local r2 = 1 - r(sum)/`sst'
                    restore
                }
                display "`r' `q': NMBE = " %7.2f `nmbe' "  CVRMSE = " %7.2f `cv' "  R2(Eq.16) = " %6.3f `r2' "  r2(corr) = " %6.3f `r2c'
            }
        }
    }
}
log close
