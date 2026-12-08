"""Build the original-protocol study notebook without executing any cells."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import textwrap

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "Matched Protocol Comparative Analysis.ipynb"
CELLS = []


def add(kind, source):
    source = textwrap.dedent(source).strip() + "\n"
    item = dict(cell_type=kind,
                id=hashlib.sha256((str(len(CELLS)) + source).encode()).hexdigest()[:12],
                metadata={}, source=source.splitlines(keepends=True))
    if kind == "code":
        compile(source, f"<matched notebook cell {len(CELLS) + 1}>", "exec")
        item.update(execution_count=None, outputs=[])
    CELLS.append(item)


def md(source):
    add("markdown", source)


def code(source):
    add("code", source)


md(r"""
# Comparative statics under the original experiment protocol

**Ready to run: select `Cascade AI (torch-gpu)` and click Run All. No settings
need changing.** This notebook trains the **12 changed configurations** from
fresh weights and reuses the original **Hawkes-PPO baseline with filters**.
It then evaluates all 13 policies and builds new tables, figures and a
data-driven interpretation.

Every new fit uses the original **simulation step 0.01**, **decision interval
0.05**, **15,728,640 transitions**, **training seed 1**, policy architecture,
PPO hyperparameters and learning-rate schedule. The first training cell also
benchmarks GPU concurrency, so Run All starts real computation. This delivered
notebook is unexecuted; its result cells show newly generated results only.

Outputs go to `detailed_analysis/matched_protocol_study`. Original checkpoints,
the original experiment and earlier coarse-grid study outputs remain available.
""")

code("""
# Execution controls only; the scientific training protocol is fixed in matched_study.py.
MAX_PARALLEL = "auto"
MAX_AUTO_JOBS = 12
PROFILE_ROLLOUTS = 8

from pathlib import Path
from dataclasses import asdict
import json
import sys

_cwd = Path.cwd().resolve()
_candidates = [_cwd, *_cwd.parents]
_candidates += [p / "Cascade AI Experiment" for p in (_cwd, *_cwd.parents)]
_candidates.append(Path(r"D:\\ChatGPT\\Cascade AI Experiment"))
REPO_ROOT = next((p for p in _candidates if (p / "cascade_ai").is_dir()
                  and (p / "detailed_analysis" / "matched_study.py").is_file()), None)
if REPO_ROOT is None:
    raise RuntimeError("Cannot find the Cascade AI Experiment repository. Open this notebook from its detailed_analysis folder.")
REPO_ROOT = REPO_ROOT.resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pandas as pd
from IPython.display import display, Markdown, Image, FileLink, JSON
from detailed_analysis import matched_study as study
import importlib
study = importlib.reload(study)  # Load installed fixes when rerunning this setup cell.

OUTPUT_ROOT = study.OUTPUT_ROOT
REPORT_ROOT = OUTPUT_ROOT / "reports"
PAPER_ROOT = OUTPUT_ROOT / "paper_exports"
print(f"Repository: {REPO_ROOT}")
print(f"New study outputs: {OUTPUT_ROOT}")
print(f"Python: {sys.executable}")
""")

md(r"""
## Model, configurations and units

The physical model remains
\[
\lambda_i(t)=\mu_i+(1-\widetilde e_t)H_i(t),
\]
with fixed, effort-independent \(\mu\). Effort changes excitation only. The
policy keeps the original 40 public history filters and observation restrictions.
For changed timescales, a separate physical filter bank implements
\(K_\tau(u)=K_0(u/\tau)/\tau\), preserving integrated excitation. That private
physical bank is not added to the policy inputs.

The study varies excitation \(\{0.5,1,1.5\}\), timescale
\(\{0.5,1,2\}\), Human fixed cost \(\{0.75,1,1.25\}\), and per-switch
fee \(\{0.5,1,2\}\), one factor at a time, plus the four low/high excitation
by low/high Human-cost combinations. All other model coefficients stay fixed.

A transition is **one environment's advance through one decision interval**.
With 1,024 environments and 32 rollout decisions, each PPO cycle collects
32,768 transitions. Thus each fit has **480 PPO cycles**. One complete
eight-unit project has 160 decisions and 800 simulation microsteps. The four
optimization epochs per cycle reuse samples and do not add transitions.
""")

code("""
display(JSON(study.preflight(), expanded=False))
display(pd.Series(asdict(study.training_config()), name="Original training protocol").to_frame())
display(study.plan())
""")

md("""
## Check the baseline and training protocol

These setup checks verify the original checkpoint and nominal recommender,
the stored original training settings, and baseline simulator parity before
training begins. The reused baseline is the original 15,728,640-transition
Hawkes-PPO checkpoint, not the separately trained coarse-grid baseline.

Final evaluation uses **one batch of 4,096 paths per initial regime**, seed
**783000000**, the original time grid and **10 proposal slots**. Batch layout
affects the simulation random streams, so it is fixed across all configurations.
The enriched baseline evaluation is checked against the original saved path
results before its table is accepted.
""")

code("""
setup_checks = study.validate_setup()
display(JSON(setup_checks, expanded=False))
display(study.study_status())
""")

md("""
## Benchmark parallelism, train and evaluate

The next cell profiles independent training processes at concurrency levels
**1, 2, 4, 6, 8, 10 and 12**, subject to `MAX_AUTO_JOBS` and available GPU memory.
It chooses concurrency from measured aggregate throughput. More workers can
slow training when CPU or GPU scheduling becomes the bottleneck; the maximum
worker count is a limit, not a requirement. The profiler uses the real original
rollout shape, without changing training batches, environments or learning rates.
Profiling runs are separate from the scientific fits.

Training runs in isolated processes with one CPU math thread per worker.
Final evaluations run one at a time because full fine-grid traces consume RAM.
Progress and logs are saved under the new study directory. NVIDIA's reported
compute utilization is more informative here than Task Manager's default 3D graph.

Rerunning skips completed, compatible fits and evaluations. **An incomplete fit
restarts from fresh seed-1 weights**; this workflow does not claim exact optimizer
or simulator-state resume. A complete training fit can be reused if only its
evaluation was interrupted. Configuration and source signatures protect against
silently mixing results from different protocols.

The fixed training budget does not guarantee convergence. Check the saved
development objectives and stabilization diagnostics before writing scientific
conclusions. Checkpoint selection uses the original equal-weight AI/Human
development objective, not the final evaluation paths.
""")

code("""
# Run All starts the requested 12 fits here; no manual toggle is required.
completed = study.run_study(
    max_parallel=MAX_PARALLEL,
    max_auto_jobs=MAX_AUTO_JOBS,
    profile_rollouts=PROFILE_ROLLOUTS,
)
display(completed)
display(study.study_status())
""")

md("""
## Generate reports from this study's saved trajectories

All subsequent tables and figures come from `matched_protocol_study` only.
The reporting code does not import results or interpretations from the previous
coarse-grid study. This cell can be rerun after completed training to regenerate
reports without retraining.
""")

code("""
report_result = study.build_reports()
display(JSON(report_result, expanded=False))

def show_file(path, title=None):
    path = Path(path)
    if title:
        display(Markdown(f"### {title}"))
    if not path.is_file():
        raise FileNotFoundError(f"Expected output from this matched study: {path}")
    if path.suffix == ".png":
        display(Image(filename=str(path)))
    elif path.suffix == ".md":
        display(Markdown(path.read_text(encoding="utf-8")))
    elif path.suffix == ".csv":
        table = pd.read_csv(path)
        with pd.option_context("display.max_rows", 60, "display.max_columns", 20):
            display(table)
    display(FileLink(str(path)))

def show_optional(path, title=None):
    if Path(path).is_file():
        show_file(path, title)

print(f"Analysis reports: {REPORT_ROOT}")
print(f"Paper exports: {PAPER_ROOT}")
""")

md("""
## Training diagnostics and baseline agreement

The declared budget, completed transitions and selected checkpoint transitions
are different quantities. All changed fits complete the full declared budget;
the best development checkpoint may have been selected earlier. A flat
development objective is an empirical diagnostic, not proof of optimality or
stability across independent training seeds.
""")

code("""
for _folder in (OUTPUT_ROOT, REPORT_ROOT, PAPER_ROOT):
    for _name in ("training_summary.csv", "convergence_summary.csv", "appendix_training.csv",
                  "training_progress.png", "appendix_training_progress.png",
                  "baseline_agreement.csv", "baseline_parity.csv"):
        show_optional(_folder / _name, _name.replace("_", " ").rsplit(".", 1)[0])

for _name in ("baseline_agreement.json", "baseline_reproduction.json"):
    for _folder in (OUTPUT_ROOT, OUTPUT_ROOT / "validation", REPORT_ROOT, PAPER_ROOT):
        _path = _folder / _name
        if _path.is_file():
            display(JSON(json.loads(_path.read_text(encoding="utf-8")), expanded=False))
            display(FileLink(str(_path)))
""")

md("""
## Main-text table and full confidence intervals

Human time and burst probability are percentages. Effort is pooled Human effort
exposure divided by pooled Human time. Incident counts combine state and action
incidents. A burst is at least three combined incidents in a closed sliding
window of one time unit. Terminal quality is the project state at the horizon.

The compact appendix LaTeX places each mean above its 90% interval and uses
separate AI-start and Human-start panels. These intervals quantify held-out path
Monte Carlo uncertainty **conditional on one fitted policy per configuration**.
They do not measure uncertainty across training seeds. Cost changes alter the
objective's valuation, so raw objective differences across different cost
coefficients are not a universal policy ranking.
""")

code("""
show_file(PAPER_ROOT / "main_table.png", "Compact main-text table")
show_file(PAPER_ROOT / "main_table.csv")
for _name in ("main_table.tex", "appendix_intervals_compact.tex", "appendix_intervals.csv"):
    _path = PAPER_ROOT / _name
    if _path.is_file():
        display(FileLink(str(_path)))
""")

md("""
## Appendix figures and captions

Parameter-response and crossed-configuration plots summarize decisions and
physical outcomes. Event alignment describes patterns around incidents and
takeovers; it does not establish a causal effect. Cluster onsets are selected
retrospectively using subsequent incidents. The reward decomposition separates
oversight costs, project benefits and risk penalties before assigning an
economic explanation to a change in objective.
""")

code("""
_captions_path = PAPER_ROOT / "captions.json"
_captions = json.loads(_captions_path.read_text(encoding="utf-8")) if _captions_path.is_file() else {}
_figures = sorted(PAPER_ROOT.glob("appendix_*.png"))
if not _figures:
    raise FileNotFoundError(f"No appendix figures were generated in {PAPER_ROOT}")
for _path in _figures:
    show_file(_path, _path.stem.replace("appendix_", "").replace("_", " ").capitalize())
    if _path.stem in _captions:
        display(Markdown(str(_captions[_path.stem])))
    if _path.with_suffix(".pdf").is_file():
        display(FileLink(str(_path.with_suffix(".pdf"))))
show_optional(PAPER_ROOT / "captions.md", "Copy-ready captions")
""")

md("""
## Interpretation and export inventory

The generated interpretation uses this run's measured endpoint contrasts.
Report clear trends, unresolved effects and reversals without imposing a
predetermined direction. Check intermediate parameter points as well as endpoint
contrasts. Optimization sensitivity remains a limitation with one training seed,
even when evaluation intervals are narrow.
""")

code("""
show_file(PAPER_ROOT / "interpretation.md", "Interpretation of the matched-protocol results")
show_optional(REPORT_ROOT / "interpretation.md", "Detailed contrasts and robustness checks")
display(pd.DataFrame([
    {"file": p.name, "size_KiB": round(p.stat().st_size / 1024, 1), "path": str(p)}
    for p in sorted(PAPER_ROOT.iterdir()) if p.is_file()
]))
print("Save this executed notebook after Run All to keep its displayed tables and figures.")
print(f"Complete generated study: {OUTPUT_ROOT}")
""")


def build():
    notebook = dict(cells=CELLS, metadata={
        "kernelspec": {"display_name": "Cascade AI (torch-gpu)",
                       "language": "python", "name": "cascade-torch-gpu"},
        "language_info": {"name": "python", "version": "3.12", "file_extension": ".py",
                          "mimetype": "text/x-python", "pygments_lexer": "ipython3",
                          "codemirror_mode": {"name": "ipython", "version": 3},
                          "nbconvert_exporter": "python"},
    }, nbformat=4, nbformat_minor=5)
    import nbformat
    nbformat.validate(nbformat.from_dict(notebook))
    OUTPUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return OUTPUT


if __name__ == "__main__":
    print(build())
