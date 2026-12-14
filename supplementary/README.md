# Supplementary material (online)

Supplementary material for "Integrated Optimisation of Adaptive Solar Façades for Energy Efficiency, Visual Comfort and Whole-Life Carbon Performance in Low-Carbon Buildings".

- `Supplementary_Figures_S9-S20.docx`: Figures S9–S20 and Tables S51–S52 (continuing Figures S1–S8 and Tables S1–S50).
- `scripts/`: analysis scripts of the revision (R0–R11, figure scripts) and `drive.sh`, the driver of the Xi'an rerun with the DNI-corrected weather file. They use the unchanged LCBF library of this repository (`LCBF_ROOT`).
- `data/`: results of the analyses (JSON). `data/xian_rerun/`: break-even, comfort-constrained, joint-probability, uncertainty-aware-penalty and Radiance summaries recomputed on the Xi'an rerun outputs, and the two glare-factor refits.

The design-year weather files (TMYx, CSWD) are not redistributed; they are available from climate.onebuilding.org. The corrected Xi'an file can be regenerated with `scripts/r8_xian_dni_qc.py`.
