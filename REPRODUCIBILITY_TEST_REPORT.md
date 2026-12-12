# Reproducibility test report – release v1.0.0

Date: 12 December 2026. The tests were run on a fresh copy of this repository, with the third-party data of `data/SOURCES.md` placed under `data/raw/`, Python 3.13.18 and the package versions in `requirements.txt`, and `OMP_NUM_THREADS=1`. Each re-computed output was compared with the archived output in `outputs/`. Numbers were compared at a relative tolerance of 1e-9, except surrogate metrics (1e-6); run times were excluded.

## Results

| Test | Command | Outcome |
|---|---|---|
| Manuscript values | `check_manuscript_values.py` | **199 of 199** values quoted in the manuscript recomputed from `outputs/` are identical to the submitted manuscript |
| Design datasets, all cases | `optimise_v3.py <Case> data` | **identical**: 1,200 designs and 300 boundary designs per case, all 54-57 numerical columns (EnergyPlus-corrected energy, PV, daylight proxies, structure, WLC, LCC, switching metrics). Harare and Xi'an now also write five extra columns (A1-A3, A4, A5 and baseline modules) added to `lca.py` in a later revision; the published columns are unchanged |
| Surrogates, conformal margins, feasibility classifier (Harare) | `optimise_v3.py Harare surr` | **identical**: 957 of 957 reported metrics (4 min 46 s) |
| Monte Carlo N = 10,000 (Harare) | `mc_v3.py Harare mc` | **identical**: 724 of 724 values (3 min 17 s) |
| Benchmark statistics, all cases | `stats_v3.py <Case>` | **identical** files |
| Smoothness study (Eq. 10), all cases | `eq10_compare_v3.py <Case>` | **identical** on all archived values. The current script adds two diagnostic fields for Harare and Xi'an (`ec_cycles_30a`, `incumbents`) that are not in the archived files |
| Figures | figure scripts in `REPRODUCE.md` §4.1 | all scripts ran without error. Regenerated Figs 1-5, 10-12 and S8 are pixel-identical to the submitted figures; Figs 6-9 and S1-S7 have the same content with differences of a few pixels in the tight bounding box and in 3D anti-aliasing |
| MATLAB and Stata recomputation | `verification/` (run 12 Dec 2026) | 48 of 48 MATLAB and 66 of 66 Stata quantities agree with Python (`verification/results_v3/`) |

## Discrepancies found and resolved during testing

1. **Missing derived inputs.** The first test of the `data` stage did not reproduce the archived datasets. The cause was that `case_setup.py` reads derived inputs that were not yet in the repository: the Xi'an posterior (`outputs/xian/calibration/bayes_results.json`) and the glare calibration (`outputs/<case>/radiance/glare_calibration.json`). Without them the scripts silently fall back to uncalibrated defaults. These files were added (with the first-stage calibration folders `outputs/<case>/calibration/` for completeness), and the datasets were then reproduced exactly.
2. **Superseded equation checker.** `verify_equations.py` (second revision) still tests the earlier aggregate form of Eq. 10, so its Eq. 10 checks fail against the final per-actuator definition. Its Eq. 14 replay also needs second-revision optimisation files that are not archived. The final Eq. 10 is verified by `eq10_compare_v3.py` and independently by MATLAB (`verification/matlab_v3/verify_eq10.m`, agreement to 1e-8). The controller check (Eq. 9) of the same script was used in the third revision (`outputs/register/eq9_check_r3.json`). The script is marked "earlier revision" in `SCRIPT_INVENTORY.csv`.

## Not re-executed for this release

The following steps were not re-run because of their computational cost. The archived outputs are those produced by the scripts in this repository during the study:

* the EnergyPlus training runs (`eplus_dataset.py`) and the EnergyPlus re-simulation of selected designs (`optimise_v3.py eplus`);
* the 30-seed benchmarks B1-B4 and O1/O2 (`optimise_v3.py b1 b4 moo b2 b3`), the landscape and control stages, and the independent classifier test on 5,000 designs;
* Monte Carlo for Regensburg and Xi'an (about 21 and 31 minutes each), Sobol indices, Radiance, OpenSeesPy, IFC and calibration runs.

Spot tests of the stages that feed them (dataset, surrogates, Monte Carlo for one case) reproduced the archived results exactly, which shows that the code, inputs and seeds in this repository are those used.

## Known limitations

* The original Mendeley files of the Regensburg measurements could not be downloaded in the computing environment; see the note in `data/SOURCES.md`.
* Gurobi requires a licence; without it the exact quadratic benchmark entry of stage `b1` is skipped.
* Analyses added in the last revisions (PV validation, Regensburg structures S7-S8, façade irradiance, IFC repair) were verified in Python only, not in MATLAB or Stata.
* The original code package of the first submission (rev7) is not part of this repository. All results of the present manuscript, including Harare, were produced by the scripts included here.
