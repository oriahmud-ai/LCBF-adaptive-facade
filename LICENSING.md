# Licensing

| Content | Licence | File |
|---|---|---|
| Source code: `scripts/`, `verification/` (Python, shell, MATLAB, Stata) | MIT | [`LICENSE`](LICENSE) |
| Derived research data and results: `outputs/`, `data/derived/`, `data/raw/inputs/` (model input registers compiled by the authors) | CC BY 4.0 | [`LICENSE-DATA`](LICENSE-DATA) |
| `data/raw/grid/` (Our World in Data, grid carbon intensity) | CC BY 4.0, © Our World in Data and its sources | original source |
| Third-party measured, weather, PV, irradiance and LCA datasets | Original licences; **not redistributed** | [`data/SOURCES.md`](data/SOURCES.md) |

Derived weather files in `data/derived/weather/` were produced by the scripts from Deutscher Wetterdienst Open Data (CC BY 4.0), NOAA Integrated Surface Database (public domain) and NASA POWER (public domain) data; please also credit those sources when re-using them.

External IFC sample models used in the interoperability tests are not redistributed; the IFC files in `outputs/ifc_interop_v3/` are outputs of the write-back and repair scripts applied to those public samples and remain subject to the terms of the original samples.

When re-using any part of this repository, please cite it as described in [`CITATION.cff`](CITATION.cff).
