# LCBF Adaptive Façade – Research Reproducibility Package

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25125590.svg)](https://doi.org/10.5281/zenodo.25125590)
[![Code licence: MIT](https://img.shields.io/badge/code%20licence-MIT-blue.svg)](LICENSE)
[![Data licence: CC BY 4.0](https://img.shields.io/badge/data%20licence-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA)

Code, derived data and verification records for the article

> **Integrating semantic BIM and physics-checked AI optimisation for verification-gated design of adaptive solar façades in low-carbon buildings**
> Oriah Mudondo, Chunyan Yuan, Chen Nan, Bai Jiayi, Wei Zhaoxuan. Chang'an University, Xi'an, China. Submitted to *Automation in Construction*.

## Overview

The package implements a verification-gated design loop. One semantic IFC4 model generates the thermal, daylight, PV, structural and life-cycle models. Surrogate-based AI optimisation proposes façade designs under split-conformal constraint margins. Every proposed design is re-simulated with the physics chain before it is written back to the IFC model as a decision record. The loop is applied to three case buildings:

| Case | Location | Building | Measured data used |
|---|---|---|---|
| Harare | Zimbabwe | single-storey dwelling | none (published inputs) |
| Regensburg | Germany | three-storey office (Tausendpfund) | monthly heating and cooling 2017-2018 |
| Xi'an | China | six-storey residential building | monthly electricity 2022 |

## Repository structure

| Path | Contents |
|---|---|
| [`scripts/`](scripts) | Python workflow: case set-up, EnergyPlus, surrogate AI optimisation (NSGA-II, GA, DE, PSO, SA, random search, DIRECT), calibration and validation, Monte Carlo and Sobol analysis, Radiance, OpenSeesPy, IFC write-back, repair and interoperability, figures |
| [`scripts/lcbf_mc/`](scripts/lcbf_mc) | core library: 5R1C building model, façade controller, smoothness metrics, PV, EN 15978 life-cycle carbon, structure, IFC I/O |
| [`verification/`](verification) | independent MATLAB and Stata recomputation, with logs |
| [`outputs/`](outputs) | results per case (`harare/`, `regensburg/`, `xian/`) and cross-case analyses (IFC interoperability, structure, PV and façade irradiance validation, provenance register) |
| [`figures/manuscript/`](figures/manuscript) | the exact figure files of the submitted manuscript (Figs 1-12, S1-S8) |
| [`data/`](data) | derived inputs (weather files, model input registers, grid factors) and the list of third-party sources |
| [`SCRIPT_INVENTORY.csv`](SCRIPT_INVENTORY.csv) | every script with its purpose and status (final, library, earlier revision) |
| [`MANIFEST_SHA256.txt`](MANIFEST_SHA256.txt) | SHA-256 checksums of all files |

## Installation

```bash
git clone https://github.com/oriahmud-ai/LCBF-adaptive-facade.git
cd LCBF-adaptive-facade
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
sha256sum -c MANIFEST_SHA256.txt        # verify file integrity
```

The scripts find the repository root automatically. Set the environment variable `LCBF_ROOT` to run them from another location.

## Computational workflow

1. **Inputs**: weather (TMYx, CSWD, DWD, NOAA ISD, NASA POWER), measured energy, LCA factors (ÖKOBAUDAT), IFC models.
2. **Calibration and validation**: Bayesian calibration on one period and validation on unseen data, plus PV yield and façade irradiance validation against measurements.
3. **Physics chain**: EnergyPlus-trained thermal correction, Radiance daylight, PV, OpenSeesPy structure and EN 15978 whole-life carbon.
4. **AI optimisation**: 1,200-design dataset; surrogates with conformal margins and a feasibility classifier; benchmarks B1-B4 over 30 seeds; multi-objective O1/O2.
5. **Physics gate**: re-simulation of every selected design and write-back to IFC4 as a decision record.
6. **Uncertainty**: Monte Carlo (N = 10,000) and Sobol indices.
7. **Verification**: equation checks and independent MATLAB and Stata recomputation.

## Reproducing the results

See **[REPRODUCE.md](REPRODUCE.md)**. It gives software versions, the execution order, random seeds, and a mapping of every manuscript figure and table to its script and result files. A quick check that needs no third-party data recomputes all numerical values quoted in the manuscript from `outputs/`:

```bash
python scripts/check_manuscript_values.py
```

The results of the reproduction tests for this release are in [REPRODUCIBILITY_TEST_REPORT.md](REPRODUCIBILITY_TEST_REPORT.md).

## Third-party data

Measured energy, weather, PV, irradiance, LCA and external IFC datasets are not redistributed. They remain under their original licences and are available from the sources listed in [`data/SOURCES.md`](data/SOURCES.md).

## Licence

* Source code (`scripts/`, `verification/`): [MIT](LICENSE)
* Derived data and results (`outputs/`, `data/derived/`, `data/raw/inputs/`): [CC BY 4.0](LICENSE-DATA)
* Third-party data: original licences

Details: [LICENSING.md](LICENSING.md).

## Citation

Archived on Zenodo: **https://doi.org/10.5281/zenodo.25125590** (release v1.0.0).

Please cite this repository using the metadata in [`CITATION.cff`](CITATION.cff); GitHub shows it under "Cite this repository".
