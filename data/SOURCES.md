# Third-party data (not redistributed)

Download the datasets from their original sources and place them under `data/raw/` in the folders named below. The scripts read these paths. Checksums of third-party files used for the published results are in `data/raw_checksums/`.

| Folder under `data/raw/` | Dataset | Source | Used by |
|---|---|---|---|
| `regensburg/tmyx/` | TMYx typical year, Regensburg-Oberhub 107760 (2011-2025) | Climate.OneBuilding.Org | `case_setup.py` (design-stage evaluations) |
| `regensburg/` | Tausendpfund office, measured monthly heating and cooling 2017-2018, and model files | Singh, Mendeley Data, doi:10.17632/x6xwvb2r9r.1 and doi:10.17632/5kskbt6w2s.1 | calibration and validation (`calibrate_regensburg.py`, `recal_regensburg_v*.py`; the monthly values used are listed in `calibrate_regensburg.py`) |
| `xian/` | CSWD typical year, Xi'an 570360 | Climate.OneBuilding.Org | `case_setup.py` |
| `harare/` | TMYx typical year, Harare Intl. AP 677750 (2011-2025) | Climate.OneBuilding.Org | `case_setup.py` |
| `weather_hist/` | historical hourly weather: DWD station data (Regensburg); NOAA ISD 57036 (Xi'an) and 67775 (Harare); NASA POWER | DWD Open Data; NOAA NCEI ISD; NASA POWER | `build_weather_hist.py`, calibration, weather variability |
| `pvdaq/` | NREL PVDAQ systems 50 (2012) and 11227 (2020-2025), NASA POWER hourly weather at the sites | OEDI data lake (NREL PVDAQ); NASA POWER | `pv_validation_v4.py`, `pv_uncertainty_v5.py` |
| `burgos_gvi/` | measured global vertical irradiance on four façades, Burgos 2014-2017 | University of Burgos, doi:10.71486/1MSA-DR94 (CC BY 4.0) | `facade_irradiance_v7.py` |
| `oekobaudat/` | ÖKOBAUDAT datastock OBD_2024_III | oekobaudat.de (download with `scripts/fetch_oekobaudat.py`) | LCA factors |
| `ifc_external/` | public IFC samples: Xbim SampleHouse (IFC4), Revit 2021 ARC (IFC4), Revit 2011 Duplex (IFC2X3) | github.com/youshengCode/IfcSampleFiles (retrieved 2026-12-11; checksums in `data/raw_checksums/`) | `ifc_interop_v3.py` |
| `mendeley/`, `regensburg/md_*.json` (included) | dataset metadata of the Mendeley records (file lists and SHA-256) | Mendeley Data public API | `verify_mendeley_v6.py` |

Included in this repository (redistributable): `data/raw/grid/` (Our World in Data grid carbon intensity, CC BY 4.0), `data/raw/inputs/` (model input registers compiled by the authors) and `data/derived/weather/` (weather files derived by the scripts).

**Note on the Regensburg measured data.** The original Mendeley files could not be downloaded in the computing environment (the repository's bot protection returned an access page, which was not circumvented). The monthly measured heating and cooling values used for calibration and validation were taken from the authors' input register (`data/raw/inputs/*Tausendpfund_Master_Input_Register.xlsx`, sheet "Monthly energy", compiled from the published observations) and are listed in `scripts/calibrate_regensburg.py`. The SHA-256 checksums published for the Mendeley files are recorded in `data/raw/regensburg/md_*.json` (Mendeley public API records); users who download the original files can check them with `python scripts/verify_mendeley_v6.py <file>`. This limitation is also stated in the manuscript.
