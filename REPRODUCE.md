# Reproducing the results

This document describes how to regenerate the results, tables and figures of the article *Integrating semantic BIM and physics-checked AI optimisation for verification-gated design of adaptive solar façades in low-carbon buildings* from the scripts in this repository. It also records what was re-executed for release v1.0.0 and what was not (see [REPRODUCIBILITY_TEST_REPORT.md](REPRODUCIBILITY_TEST_REPORT.md)).

## 1. Computational environment

| Item | Version used for the published results |
|---|---|
| Operating system | Linux x86_64 (Ubuntu-based container) |
| Python | 3.13.18 |
| EnergyPlus | 25.2.0 (shared library shipped in the `pyenergyplus_lbnl` 26.1.0 wheel) |
| Radiance | binaries shipped with `pyradiance` 1.3.1 |
| OpenSees | `openseespy` 3.8.0.0 |
| IfcOpenShell | 0.9.0.post1 (with `ifcpatch` 0.9.0) |
| Optimisation | `pymoo` 0.6.2; SciPy 1.18.1 (DIRECT, Latin hypercube); Gurobi 14.0.0 (optional, see below) |
| Machine learning and statistics | scikit-learn 1.10.0, statsmodels 0.15.0, emcee 3.1.6, SALib 1.6.0 |
| PV | pvlib 0.16.1 |
| MATLAB / Stata (independent verification only) | MATLAB R2026a, StataMP 18 |

Install the Python packages with

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Gurobi is used only for the exact global optimum of the quadratic response-surface benchmark in stage `b1`; without a licence that single entry is skipped and every other result is unaffected. MATLAB and Stata are not needed to reproduce the results; they were used only for the independent recomputation in `verification/`.

Set `OMP_NUM_THREADS=1` (as `scripts/run_chain_v3.sh` does). Multi-threaded BLAS changes the last digits of some floating-point sums and is several times slower for the many small problems solved here.

## 2. Input data

The repository contains every derived input that the scripts read: calibrated parameters (`outputs/<case>/calibration/`, `outputs/regensburg/recal_v3/`), EnergyPlus correction models (`outputs/<case>/correction_v2/`), glare calibration (`outputs/<case>/radiance/glare_calibration.json`), derived weather files (`data/derived/weather/`), model input registers (`data/raw/inputs/`) and grid factors (`data/raw/grid/`).

Third-party datasets are not redistributed. Download them from the sources in [`data/SOURCES.md`](data/SOURCES.md) and place them under `data/raw/` with the folder names given there, and check them with `cd data/raw && sha256sum -c ../raw_checksums/third_party_SHA256SUMS`. They are needed for these steps:

| Third-party data | Needed for |
|---|---|
| TMYx / CSWD typical-year weather (`data/raw/regensburg/tmyx`, `data/raw/xian`, `data/raw/harare`) | every design-stage evaluation, optimisation, Monte Carlo |
| Tausendpfund measured energy (Mendeley Data) | Regensburg calibration and validation (Table 4, Fig. 3, Fig. 4a) |
| NREL PVDAQ systems 50 and 11227, NASA POWER | PV validation (Fig. 4, Table S13) |
| University of Burgos façade irradiance | façade irradiance validation (Fig. S8) |
| ÖKOBAUDAT | LCA factor update (`fetch_oekobaudat.py`) |
| Public IFC sample models | IFC interoperability (Table 3, Fig. 12) |

The steps in Section 4.1 (manuscript values, statistics, smoothness study, figures) need none of these datasets.

## 3. Folder layout and script status

```
scripts/            Python workflow; scripts/lcbf_mc/ is the core library
verification/       MATLAB and Stata recomputation scripts, exported inputs and logs (results_v3/)
outputs/<case>/     results per case: optimisation_v3, uncertainty_v3, wlc_v3, radiance_v3, recal_v3, bim_v3, ...
outputs/register/   provenance register, tool register, limitation matrix, manuscript value reference
figures/manuscript/ the exact figure files submitted with the manuscript
data/               derived inputs and third-party source list
```

[`SCRIPT_INVENTORY.csv`](SCRIPT_INVENTORY.csv) lists every script with its purpose and one of three statuses:

* **final**: produced the results reported in the submitted manuscript;
* **library**: imported by final scripts;
* **earlier revision**: produced results of earlier manuscript revisions only. These are kept unchanged for provenance and are not needed to reproduce the submitted results.

All scripts in this repository are the original scripts that were executed; none were reconstructed after the fact. The only edits made for this release are (i) absolute paths of the original working directory were replaced by the repository root (`LCBF_ROOT`), and (ii) `manuscript_values.py` and `check_manuscript_values.py` were added. The first is the original placeholder-value script of the manuscript build; the second is a new checker. The suffix `_v2` to `_v7` names the manuscript revision in which a script was introduced.

## 4. Reproduction procedure

All commands are run from the repository root.

### 4.1 Quick checks from the archived results (minutes, no third-party data)

```bash
python scripts/check_manuscript_values.py                 # recompute all 199 manuscript values from outputs/
for c in Harare Regensburg Xian; do python scripts/stats_v3.py $c; done        # benchmark statistics (Table 6)
for c in Harare Regensburg Xian; do python scripts/eq10_compare_v3.py $c; done # smoothness study (Table 7)
python scripts/fig_v3.py              # Figs 2, 5-9, 11 and S1-S7 (also fig_validation_v3.py, fig_validation_v4.py,
                                      # fig_opensees3d_v3.py, fig_ifc_architecture_v7.py, fig_facade_irradiance_v7.py, fig_framework_v4.py)
```

### 4.2 Full re-execution (hours; needs the third-party data)

| Order | Command | Produces |
|---|---|---|
| 1 | `python scripts/build_weather_hist.py`; `python scripts/build_weather.py` | derived weather files |
| 2 | `python scripts/recal_regensburg_v3.py runs struct exact bayes`; `python scripts/recal_regensburg_v4.py`; `python scripts/recal_regensburg_v6.py`; `python scripts/recal_diag_v3.py` | Regensburg calibration and validation (Table 4, S10) |
| 3 | `python scripts/recal_xian_v3.py`; `python scripts/recal_xian_v5.py <variant> <split>` then `python scripts/recal_xian_v5.py merge` | Xi'an calibration and temporal validation |
| 4 | `python scripts/eplus_dataset.py <Case>` | EnergyPlus training and test runs, thermal correction model |
| 5 | `python scripts/calib_glare.py <Case>` | glare rule calibrated to Radiance |
| 6 | `bash scripts/run_chain_v3.sh <Case>` | stages `data surr b1 b4 moo final ctrl land b2 b3 eplus` of `optimise_v3.py` |
| 7 | `python scripts/clf_test_v3.py <Case>`; `python scripts/stats_v3.py <Case>`; `python scripts/eq10_compare_v3.py <Case>` | classifier test (Fig. 5), statistics (Table 6), smoothness (Table 7) |
| 8 | `python scripts/mc_v3.py <Case> mc sobol` | Monte Carlo N = 10,000 and Sobol indices (Table 10, Fig. 11) |
| 9 | `python scripts/wlc_v3.py <Case>` | WLC by EN 15978 module (Table 9) |
| 10 | `python scripts/run_radiance_v3.py <Case> <designs>`; `python scripts/radiance_ase.py <Case>`; `python scripts/radiance_ec_bound.py <Case>` | daylight metrics (Table 8) |
| 11 | `python scripts/build_ifc_v3.py <Case> D0 B1_best O1`; `python scripts/ifc_interop_v3.py`; `python scripts/ifc_repair_v6.py <ifc files>` | IFC4 decision records, interoperability and repair (Table 3, Fig. 2, Fig. 12) |
| 12 | `python scripts/struct_v3.py`; `python scripts/anchor_v4.py` | structural verification (Fig. 10) |
| 13 | `python scripts/pv_validation_v4.py`; `python scripts/pv_uncertainty_v5.py`; `python scripts/facade_irradiance_v7.py` | PV and façade irradiance validation (Fig. 4, Fig. S8) |
| 14 | `python scripts/efficiency_v4.py`; `python scripts/build_register.py`; `python scripts/make_manifest.py` | efficiency, provenance register, checksums |
| 15 | figure scripts (Section 4.1) and `python scripts/check_manuscript_values.py` | figures and the comparison with the manuscript |

`<Case>` is `Harare`, `Regensburg` or `Xian`. Each stage writes into `outputs/<case>/...` and later stages read those files, so the order matters. `run_chain_v3.sh` skips a stage whose output already exists; delete the output to recompute it.

## 5. Random seeds and fixed settings

| Analysis | Setting |
|---|---|
| Design dataset (`optimise_v3.py data`) | 1,200 Latin-hypercube designs, seed 5; partitions 600 / 200 / 200 / 200 (training / selection / conformal calibration / test), permutation seed 0; boundary candidates seed 77 |
| B4 sub-space dataset | 1,200 Latin-hypercube designs, seed 44 |
| Benchmarks B1-B4 | seeds 0-29 for NSGA-II, GA, DE, PSO and random search; SA chains use `default_rng(1000 + seed)`; 10,000 surrogate evaluations per run (5,000 for B4); DIRECT is deterministic |
| Multi-objective weights | Dirichlet weights, `default_rng(99)` |
| Independent classifier test (`clf_test_v3.py`) | 5,000 new designs, Latin hypercube seed 2027 |
| EnergyPlus correction (`eplus_dataset.py`) | candidate pool seed 777; independent test set 120 designs, seed 4242 |
| Bayesian calibration (`calib_bayes.py`) | `default_rng(7)` |
| Monte Carlo (`mc_v3.py`) | N = 10,000, `default_rng(2026)`, common random numbers across designs |
| Sobol (`mc_v3.py`) | Saltelli sample, base N = 512, seed 7; bootstrap analysis seed 1 |
| Structural crude Monte Carlo (`struct_v3.py`) | n = 2,000,000, seed 11 |
| PV uncertainty bootstrap (`pv_uncertainty_v5.py`) | `default_rng(3)` |

## 6. Mapping of manuscript figures and tables

| Item | Script(s) | Result files |
|---|---|---|
| Fig. 1 | `fig_framework_v4.py` (schematic, no data) | `figures/manuscript/Fig01_framework_v4.png` |
| Fig. 2 | `build_ifc_v3.py`, `rerender_white_v7.py`, `fig_v3.py renders` | `outputs/<case>/bim_v3/` |
| Fig. 3 | `recal_regensburg_v3.py`, `recal_regensburg_v6.py`, `recal_xian_v5.py`, `fig_validation_v3.py` | `outputs/regensburg/recal_v3/`, `outputs/xian/recal_v3/` |
| Fig. 4 | `recal_regensburg_v4.py`, `recal_regensburg_v6.py`, `pv_validation_v4.py`, `fig_validation_v4.py` | `outputs/regensburg/recal_v3/recal_v4.json`, `outputs/pv_validation_v4/` |
| Fig. 5 | `optimise_v3.py surr`, `clf_test_v3.py`, `fig_v3.py classifier` | `outputs/<case>/optimisation_v3/surrogate_results.json`, `clf_independent_test.json` |
| Fig. 6 | `optimise_v3.py b1`, `fig_v3.py b1` | `outputs/<case>/optimisation_v3/b1_results.json` |
| Fig. 7, Figs S6-S7 | `optimise_v3.py land`, `fig_v3.py landscape` | `outputs/<case>/optimisation_v3/landscape.json`, `landscape.npz` |
| Fig. 8 | `optimise_v3.py moo`, `fig_v3.py pareto` | `outputs/<case>/optimisation_v3/moo_results.json` |
| Fig. 9, Figs S1-S5 | `optimise_v3.py ctrl`, `fig_v3.py heatmaps` | `outputs/<case>/optimisation_v3/control_records.json`, `.npz` |
| Fig. 10 | `struct_v3.py`, `fig_opensees3d_v3.py` | `outputs/structure_v3/struct_results.json` |
| Fig. 11 | `mc_v3.py`, `fig_v3.py uncertainty` | `outputs/<case>/uncertainty_v3/` |
| Fig. 12 | `ifc_interop_v3.py`, `ifc_repair_v6.py`, `fig_ifc_architecture_v7.py` | `outputs/ifc_interop_v3/` |
| Fig. S8 | `facade_irradiance_v7.py`, `fig_facade_irradiance_v7.py` | `outputs/facade_irradiance_v7/` |
| Table 1 | literature review (no computation) | none |
| Table 2 | `case_setup.py`, `lcbf_mc/model.py`, `build_register.py` | `data/raw/inputs/`, `outputs/register/` |
| Table 3 | `ifc_interop_v3.py`, `ifc_repair_v6.py` | `outputs/ifc_interop_v3/report.json`, `schema_repair_v6.json` |
| Table 4 | `recal_regensburg_v3.py`, `recal_regensburg_v6.py` | `outputs/regensburg/recal_v3/recal_results.json`, `recal_v6_boundary.json` |
| Table 5 | `optimise_v3.py surr`, `clf_test_v3.py` | `outputs/<case>/optimisation_v3/surrogate_results.json`, `clf_independent_test.json` |
| Table 6 | `optimise_v3.py b1`, `stats_v3.py` | `b1_results.json`, `stats_v3.json` |
| Table 7 | `optimise_v3.py b4 eplus`, `eq10_compare_v3.py` | `b4_results.json`, `eplus_resim.json`, `eq10_compare.json` |
| Table 8 | `run_radiance_v3.py`, `radiance_ase.py`, `radiance_ec_bound.py` | `outputs/<case>/radiance_v3/`, `outputs/<case>/radiance/` |
| Table 9 | `wlc_v3.py` | `outputs/<case>/wlc_v3/wlc_results.json` |
| Table 10 | `mc_v3.py` | `outputs/<case>/uncertainty_v3/mc_results.json`, `sobol_results.json` |
| Values in the text | `manuscript_values.py` | `outputs/register/manuscript_values_reference.json` |

## 7. Independent verification (MATLAB and Stata)

`verification/matlab_v3/run_all_v3.m` and `verification/stata_v3/verify_stats_v3.do` recompute the smoothness metrics (Eq. 10), conformal margins, FORM reliability and the benchmark statistics from exported inputs. The logs of the runs on 12 December 2026 are in `verification/results_v3/`. `verification/compare_v3.py` compares them with Python: 48 MATLAB and 66 Stata quantities agree (`matlab_vs_python_v3.csv`, `stata_vs_python_v3.csv`). Analyses added in later revisions (PV validation, Regensburg structures S7-S8, façade irradiance, IFC repair) were not recomputed in MATLAB or Stata, as also stated in the manuscript.
