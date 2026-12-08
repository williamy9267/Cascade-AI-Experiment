"""Write the analysis-only publication notebook; optionally execute it."""
from pathlib import Path
import argparse
import nbformat as nbf

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE.parent / "02_Comparative_Statics.ipynb"


def generate(execute=False):
    md = nbf.v4.new_markdown_cell
    code = nbf.v4.new_code_cell
    cells = [
        md(r"""# Comparative statics of human oversight

**Publication report 路 completed single-seed Hawkes-PPO study**

This notebook packages the 13 completed comparative-statics configurations into a compact main-text table and standalone appendix figures. It reads the immutable results in `detailed_analysis/continuation_study/reports`; **Run All performs reporting only and does not train, select policies, or alter the experiment data**. Use the **Cascade AI (torch-gpu)** kernel. Outputs are confined to `paper_reports/comparative_statics`.

The scientific question is how incident dynamics and oversight costs shape the selected supervision policy. PPO supplies the numerical solver. These selected policies come from training runs that passed empirical stabilization checks under the stated procedure; they are not certified global optima. A separate common-grid diagnostic below demonstrates remaining optimization/initialization sensitivity.

The main table is ready to copy into the paper as LaTeX. Each appendix figure has vector PDF, 300-dpi PNG and a copy-ready caption. Full-precision values, conditional uncertainty, paired contrasts and provenance are exported separately.
"""),
        code("""from pathlib import Path
import importlib.util
import json
import pandas as pd
from IPython.display import display, Markdown, Image

# Locate the repository from the notebook directory or any ancestor.
candidates = [Path.cwd(), *Path.cwd().parents]
REPO = next((p for p in candidates if (p / 'detailed_analysis/continuation_study/reports/metrics.csv').is_file()), None)
if REPO is None:
    raise FileNotFoundError('Open this notebook from inside the Cascade AI Experiment folder.')
OUT = REPO / 'paper_reports/comparative_statics'
spec = importlib.util.spec_from_file_location('paper_comparative_report', OUT / 'build_report.py')
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)
manifest = report.build()
display(Markdown(f\"Rebuilt **{manifest['pdf_count']} PDF/PNG pairs**, a 26-row main table and 182 conditional intervals. Source checksums are unchanged.\"))

def show(stem):
    display(Image(filename=str(OUT / f'{stem}.png'), width=950))
    display(Markdown(report.CAPTIONS[stem]))
    display(Markdown(f'[Vector PDF](comparative_statics/{stem}.pdf) 路 [300-dpi PNG](comparative_statics/{stem}.png)'))
"""),
        md(r"""## Design and statistical scope

The intensity is $\lambda_i(t)=\mu_i+(1-\widetilde e_t)H_i(t)$ with fixed, effort-independent $\mu=(0.35,0.25)$. Effort affects excitation only. The one-factor study multiplies excitation by $\{0.5,1,1.5\}$, uses normalized timescales $\tau\in\{0.5,1,2\}$ with $K_\tau(u)=K_0(u/\tau)/\tau$, multiplies Human fixed operating cost by $\{0.75,1,1.25\}$, and multiplies the per-switch fee by $\{0.5,1,2\}$. Human action/effort costs and the quadratic switching-rate penalty retain their baseline coefficients. Four additional configurations cross excitation $\{0.5,1.5\}$ with Human cost $\{0.75,1.25\}$; all other physical settings are held fixed.

Each configuration uses the same filtered Hawkes-PPO architecture and one training seed. The selected policy maximizes the balanced development objective among saved checkpoints. Actual cumulative training ranges from **4,849,664 to 6,422,528 transitions**, with adaptive continuation. All 13 runs satisfy the declared two-consecutive-window objective/behavior stabilization heuristic. Two selected checkpoints precede the final stable window. These checks measure stability of this training path, not global optimality.

The horizon is 8, the simulation step is 0.02, and the decision step is 0.1. Each policy is evaluated on **4,096 held-out paths per initial regime**, with common random numbers across configurations. Intervals are **pointwise 90% evaluation-path Monte Carlo intervals conditional on the selected policies**. They exclude training-seed, checkpoint-selection and discretization uncertainty and have no multiple-comparison adjustment. Conditional effort uses a pooled exposure ratio and a path-level delta-method interval; burst proportions use Wilson intervals. Endpoint contrasts use paired paths and paired ratio influence functions.

This protocol differs from the original method-comparison notebook's simulation/decision steps of 0.01/0.05 and 15,728,640-transition training budget. Do not pool their baseline levels as if they represented one fitted policy, or interpret their differences as controlled estimates of a training-budget effect. The dedicated cross-grid appendix evaluates both frozen baseline policies under each grid and shows that numerical resolution alone does not explain the difference.
"""),
        md("""## Main-text table

The two initial regimes are retained because switching fees and initial control can produce different policy responses. Table 1 uses compact point estimates; Appendix Table A1 supplies all conditional intervals. All exported CSVs retain full precision.
"""),
        code("""show('main_table')
display(Markdown('[Copy-ready LaTeX table](comparative_statics/main_table.tex) 路 [Full-precision main table CSV](comparative_statics/main_table.csv) 路 [All copy-ready captions](comparative_statics/captions.md)'))
"""),
        md("## Model interpretation and exceptions"),
        code("display(Markdown((OUT / 'interpretation.md').read_text(encoding='utf-8')))"),
        md("""## Appendix figures: one-factor responses

Figures A1鈥揂3 separate supervision, physical outcomes and economic outcomes so individual panels remain readable at a seven-inch publication width. Lines connect the three evaluated settings; they do not imply a fitted functional response. Small Monte Carlo bars do not imply that optimization uncertainty is small.
"""),
        code("show('appendix_oversight_responses')"),
        code("show('appendix_physical_responses')"),
        code("show('appendix_economic_responses')"),
        md("""## Appendix figures: crossed robustness

Figures A4鈥揂5 compare endpoint changes at each setting of the other factor. They preserve both initial regimes and display paired uncertainty. The crossed cases test whether the single-factor patterns persist when risk and cost change together. They do not establish robustness to training seed or initialization.

In the low-excitation/high-cost configuration, Human control occupies only about 0.89% of AI-start time and 6.41% of Human-start time. Conditional effort therefore deserves extra caution: the selected and final development checkpoints differ by approximately 0.037 in this metric. This checkpoint sensitivity is not included in the plotted confidence intervals.
"""),
        code("show('appendix_robustness_controls')"),
        code("show('appendix_robustness_outcomes')"),
        md("""## Appendix figure: reward and cost accounting

The objective is reconstructed from signed project benefits, operating costs, switching costs and quadratic-variation penalties. A negative objective reflects its cost/penalty scale; it is not itself evidence of a failed policy. When a cost coefficient changes, compare decisions and physical outcomes directly instead of treating raw objective levels as a universal performance ranking.
"""),
        code("show('appendix_reward_decomposition')"),
        md("""## Appendix figures: interpreting interventions

The baseline event-aligned plots reuse the same evaluation trajectories. Cluster onsets are identified using future incidents, so these selected windows are descriptive. The risk-selection diagnostic examines which periods receive Human control as its fixed operating cost increases. Neither analysis identifies a causal intervention effect or an optimal intervention threshold.
"""),
        code("show('appendix_baseline_event_alignment')"),
        code("show('appendix_risk_selection')"),
        md("""## Appendix: numerical grid and optimization sensitivity

The separate diagnostic below deploys both frozen baseline policies on both numerical grids. It uses an independent evaluation seed and the original native baseline simulator, without retraining. Policy contrasts are paired **within** a grid; paths are not coupled across grids. These samples are additional diagnostics and are not pooled with Table 1.
"""),
        code("""BRIDGE = REPO / 'paper_reports/protocol_comparison'
bridge = pd.read_csv(BRIDGE / 'compact_table.csv')
display(bridge.style.format({c: '{:.3f}' for c in ['Objective', 'Human (%)', 'Incidents', 'Quality']}))
display(Image(filename=str(BRIDGE / 'baseline_grid_diagnostic.png'), width=950))
display(Markdown((BRIDGE / 'interpretation.md').read_text(encoding='utf-8')))
display(Markdown('[Vector PDF](protocol_comparison/baseline_grid_diagnostic.pdf) 路 [Full-precision diagnostic table](protocol_comparison/compact_table.csv) 路 [LaTeX table](protocol_comparison/compact_table.tex)'))
"""),
        md("""## Appendix tables and provenance

Appendix Table A1 contains all seven main-table outcomes, 13 configurations and two initial regimes (182 rows). The remaining CSVs retain the paired contrasts, signed decomposition, event-window estimates, exposure counts and exclusions, actual/selected training budgets, checkpoint sensitivity, and within-configuration improvement over the shorter pilot. Human time percentages and burst percentages in the interval appendix are in percent units; paired-contrast and original decomposition exports retain the source units documented by their metric names.
"""),
        code("""intervals = pd.read_csv(OUT / 'appendix_intervals.csv')
display(Markdown('**Appendix Table A1: baseline excerpt.** The linked files contain all 182 rows.'))
display(intervals.loc[intervals.scenario.eq('baseline'), ['initial_regime', 'metric_label', 'mean', 'lower', 'upper', 'n']].style.format({'mean':'{:.3f}', 'lower':'{:.3f}', 'upper':'{:.3f}'}))
display(Markdown('[All intervals: CSV](comparative_statics/appendix_intervals.csv) 路 [LaTeX longtable](comparative_statics/appendix_intervals.tex)'))
training = pd.read_csv(OUT / 'appendix_training.csv')
display(Markdown('**Training and checkpoint selection.** Actual transitions and selected checkpoint transitions are different quantities.'))
display(training[['scenario', 'actual_transitions', 'best_checkpoint_transitions', 'stabilized']])
links = {
    'Paired endpoint contrasts': 'appendix_paired_contrasts.csv',
    'Signed reward decomposition with intervals': 'appendix_decomposition.csv',
    'Baseline event alignment with intervals and counts': 'appendix_baseline_event_alignment.csv',
    'Risk selection with exposure counts and exclusions': 'appendix_risk_selection.csv',
    'Training and checkpoint selection': 'appendix_training.csv',
    'Checkpoint sensitivity': 'appendix_selection_sensitivity.csv',
    'Paired objective improvement over the pilot': 'appendix_pilot_improvement.csv',
    'Source checksums and protocol manifest': 'manifest.json',
}
display(Markdown('\\n'.join(f'- [{label}](comparative_statics/{name})' for label, name in links.items())))
"""),
        md("""## Reproduction check

The final cell checks the dimensions, numerical agreement of the main table with its immutable source, generated files, and source/reference hashes. Re-running this notebook regenerates publication exports only. It performs no new statistical fitting or experiment selection.
"""),
        code("""import hashlib
import numpy as np
main = pd.read_csv(OUT / 'main_table.csv').set_index(['scenario', 'initial_regime'])
source = pd.read_csv(report.SOURCE / 'metrics.csv').set_index(['scenario', 'initial_regime'])
assert len(main) == 26 and len(intervals) == 182
assert np.allclose(main[report.METRICS], source.loc[main.index, report.METRICS], rtol=1e-12, atol=1e-12)
for filename, expected in manifest['source_sha256'].items():
    assert hashlib.sha256((report.SOURCE / filename).read_bytes()).hexdigest() == expected
for filename, expected in manifest['external_appendix_references'].items():
    assert hashlib.sha256(Path(filename).read_bytes()).hexdigest() == expected
for pair in manifest['artifacts'].values():
    for filename in pair.values():
        assert Path(filename).stat().st_size > 1000
display(Markdown('**Verified:** 26 main-table rows, 182 conditional intervals, nine PDF/PNG pairs, and unchanged source and cross-grid diagnostic files.'))
"""),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb.metadata = {
        "kernelspec": {"display_name":"Cascade AI (torch-gpu)", "language":"python", "name":"cascade-torch-gpu"},
        "language_info": {"name":"python", "version":"3.11"},
    }
    nbf.write(nb, NOTEBOOK)
    if execute:
        from nbclient import NotebookClient
        client = NotebookClient(nb, timeout=240, kernel_name="cascade-torch-gpu", resources={"metadata":{"path":str(HERE.parent)}})
        client.execute()
        nbf.write(nb, NOTEBOOK)
    print(NOTEBOOK)
    return NOTEBOOK


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--execute", action="store_true")
    generate(p.parse_args().execute)
