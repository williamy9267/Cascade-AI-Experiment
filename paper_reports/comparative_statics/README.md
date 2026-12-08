# Comparative-statics publication report

Open `../02_Comparative_Statics.ipynb` using the **Cascade AI (torch-gpu)** kernel and Run All. The notebook only reads the completed study and regenerates publication exports here. It never trains or changes experiment data.

- `main_table.tex`, `.csv`, `.pdf`, `.png`: two 13-row panels, one for each initial regime; point estimates suitable for the main text.
- `appendix_intervals.tex`, `.csv`: all 182 main-table conditional intervals. The LaTeX longtable requires `booktabs,longtable`; the main table requires `booktabs`.
- `appendix_*.pdf`, `.png`: eight standalone appendix figures; PDFs use embedded vector text and PNGs use 300 dpi. Figures are seven inches wide.
- `captions.md`: copy-ready captions with definitions and statistical scope.
- `interpretation.md`: concise model interpretation, exceptions and optimization caveats.
- Other appendix CSVs: full-precision paired contrasts, decomposition, event alignment, exposure counts, budgets and selection sensitivity.
- `manifest.json`: source hashes, complete protocol and references to the separate baseline cross-grid diagnostic. That diagnostic is displayed but not pooled into the comparative dataset.
- `qa/`: PDF raster previews for visual review.

The report conditions on one trained policy per configuration. Its 90% Monte Carlo intervals do not measure training-seed, selection or numerical-grid uncertainty. The independent cross-grid diagnostic shows that the training plateau is not an optimality certificate. Raw objective levels under changed cost coefficients do not rank policies under a common valuation.

To rebuild without Jupyter, run `build_report.py` with the existing torch-gpu Python environment. To recreate and execute the notebook, run `generate_notebook.py --execute`. All outputs stay in this directory except the requested report notebook at its parent.
