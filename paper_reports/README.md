# Paper reporting notebooks

Open either notebook and use **Run All** to rebuild its report exports from saved results. Neither notebook starts training or GPU evaluation. All figures and tables already have saved outputs in the executed notebooks.

| Notebook | Role in the paper | Primary results |
|---|---|---|
| `01_Original_Comparison.ipynb` | Original method and benchmark comparison | Equal-budget RL comparison; oracle and fixed-regime benchmarks; regime allocation and incidents; selected Hawkes-PPO path |
| `02_Comparative_Statics.ipynb` | Supervision under changing incident dynamics and costs | Compact main-text table; one-factor responses; crossed robustness; incident-aligned behavior; reward/cost decomposition |

## Suggested main-text material

- Original comparison: `original_comparison/tables/main_table.tex` (or `.csv`) and `original_comparison/figures/comparison.pdf`.
- Comparative statics: `comparative_statics/main_table.tex`, `.pdf`, `.png`, or `.csv`. The table has two panels, one per initial regime, with all 13 configurations. Baseline rows are highlighted. Detailed intervals are moved to the appendix to keep the main table compact.
- Copy-ready captions are in each study's `captions.md`; concise interpretation is displayed in the notebooks.

The LaTeX tables use `booktabs`. The comparative main table uses a full-width `table*` float; change it to `table` for a single-column manuscript if appropriate. PDF figures are vector exports; PNG versions are supplied for editors that require raster images. Use the PDF files when the journal supports them.

## Suggested appendix material

Original study:

- `original_comparison/tables/all_methods_performance.tex`: all 20 compatible method/start rows, with 90% intervals.
- `original_comparison/tables/all_methods_regimes.tex`: Human and AI percentages.
- `original_comparison/tables/all_methods_incidents.tex`: state/action/total incidents and switches.
- `original_comparison/figures/regimes_incidents.pdf`: allocation and incident comparison.
- `original_comparison/figures/sample_path.pdf`: the original eight-panel illustrative trajectory, with its selected-path qualification.
- `original_comparison/extension/`: a separate equal-budget extension of both PPO variants, including paired before/after results. It does not replace the matched-budget all-method comparison.

Comparative study:

- `comparative_statics/appendix_oversight_responses.pdf`, `appendix_physical_responses.pdf`, and `appendix_economic_responses.pdf` separate decision, physical and objective responses.
- `comparative_statics/appendix_robustness_controls.pdf` and `appendix_robustness_outcomes.pdf` show paired high-minus-low contrasts under crossed risk/cost settings.
- `comparative_statics/appendix_reward_decomposition.pdf` explains the objective's components.
- `comparative_statics/appendix_baseline_event_alignment.pdf` describes supervision around incidents, clusters and takeovers.
- `comparative_statics/appendix_risk_selection.pdf` describes the risk of periods selected for Human operation.
- `comparative_statics/appendix_intervals.tex` and accompanying CSV files retain full uncertainty and diagnostic detail.

Both notebooks include the shared `protocol_comparison/baseline_grid_diagnostic.pdf`. Its separate held-out evaluation distinguishes deployment-grid effects from differences between the two trained baseline policies. Read `protocol_comparison/interpretation.md` before comparing baseline levels across notebooks.

## Reporting qualifications

The original matched-budget study uses simulation/decision intervals 0.01/0.05 and 15,728,640 transitions per RL variant. The comparative study uses 0.02/0.10 and adaptive training of 4,849,664-6,422,528 cumulative transitions. They use different fitted policies; the two baseline rows are not interchangeable.

The separate PPO extension ran both filtered and unfiltered policies to 19,660,800 transitions and selected checkpoints at 18,874,368. Hawkes-PPO improved its held-out objective modestly, but neither extension passed the full objective-and-behavior stability diagnostic. The appendix reports this residual drift; the original all-method table remains a finite matched-budget comparison.

All RL variants/configurations have one training seed. Main evaluation rows use 4,096 paths per compatible initial regime. Intervals quantify path Monte Carlo uncertainty conditional on selected policies; they are not training-seed error bars. DGM benchmarks are numerical approximations, not certified optima.

The comparative runs passed empirical objective/behavior stabilization checks. A separate common-grid diagnostic nevertheless finds that the original filtered-PPO fit has a higher baseline objective on both grids. Interpret comparative responses as findings from the stated fitted-policy procedure, with optimization and initialization sensitivity still unresolved. Do not present them as proven properties of the globally optimal control.

Human effort is conditional on Human operating time; total effort exposure is a different quantity. Event-aligned behavior is descriptive. When cost coefficients change, raw objective levels use different valuations and cannot rank policies universally. The saved captions state these definitions and qualifications.

## Source preservation and provenance

The original notebooks, frozen checkpoints and primary evaluation files are retained. Each report builder writes only into its own paper-report output directory and records source hashes in `manifest.json`. The training extension and common-grid evaluation have their own receipts. Report notebooks can be rerun without retraining; fresh scientific computation is kept in separate scripts and output directories.
