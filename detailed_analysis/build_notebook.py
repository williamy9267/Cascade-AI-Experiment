"""Regenerate the oversight notebook; never execute its study cells."""
from __future__ import annotations

import hashlib
import json
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "Detailed Oversight Analysis.ipynb"
CELLS = []


def add(kind, source):
    source = textwrap.dedent(source).strip() + "\n"
    item = dict(cell_type=kind, id=hashlib.sha256(
        (str(len(CELLS)) + source).encode()).hexdigest()[:12],
        metadata={}, source=source.splitlines(keepends=True))
    if kind == "code":
        compile(source, f"<notebook cell {len(CELLS) + 1}>", "exec")
        item.update(execution_count=None, outputs=[])
    CELLS.append(item)


def md(source):
    add("markdown", source)


def code(source):
    add("code", source)


md("""
# How incident dynamics and costs shape human oversight

This notebook trains and evaluates the original **filtered PPO** solver under
13 configurations, then builds the comparative-statics and oversight report.
The question is how the approximately optimized policy adapts Human involvement,
effort and switching to the model's risks and costs.

**Restart the kernel and reload this notebook before choosing Run All**, so the
updated settings replace any previously imported long-run configuration.
Select the **Cascade AI (torch-gpu)** kernel. **Run All starts the fast exploratory
study**; its training cell is enabled by default. The notebook checks the
environment, profiles GPU concurrency, trains required policies, evaluates them,
and displays the report. It does not install packages automatically. Original
baseline source, checkpoints and published results remain intact. New outputs
go to detailed_analysis/fast_study; existing detailed_analysis/runs and reports
from the longer study are preserved.

The current instruction is **one training seed (seed 1) per configuration**,
superseding the five-seed wording in the preserved historical STUDY_PROMPT.md.
All **13 configurations, including the baseline, receive fresh fits** using
**1,048,576 environment transitions** per policy: 32 rollouts of 32 decisions
across 1,024 environments, with balanced initial regimes. The old 15,728,640-step
baseline checkpoint uses a different time grid and is incompatible.

The simulation microstep is **0.02** and the decision interval is **0.1**,
twice their original values; horizon **8** is unchanged. This shorter budget
and coarser discretization make the study faster and exploratory. Policies may
be less converged, and discretization effects can be larger.
""")

md("""
## Model and experimental construction

The project evolves under either AI or Human control. AI applies a clipped,
corrupted recommendation from the frozen project-only DGM policy. Human control
chooses project action and mitigation effort. Both regimes choose a switching
intensity; actual takeovers remain random events. Mitigation reduces Hawkes
excitation, while baseline incident intensities remain fixed.

The policy retains the original **40 public event-history filters** and
observation restrictions: recommendation error is private, and the raw
recommendation is observed only in AI mode. For changed physical timescale tau,
the hidden physical kernel uses decay beta/tau and amplitude w/tau.
Public observation filters retain their original decays beta, preserving the
policy's architecture and information specification.

| Configuration | Excitation multiplier | Timescale tau | Human fixed-cost multiplier | Switch-fee multiplier |
|---|---:|---:|---:|---:|
| Baseline | 1 | 1 | 1 | 1 |
| Excitation low / high | 0.5 / 1.5 | 1 | 1 | 1 |
| Timescale short / long | 1 | 0.5 / 2 | 1 | 1 |
| Human cost low / high | 1 | 1 | 0.75 / 1.25 | 1 |
| Switch fee low / high | 1 | 1 | 1 | 0.5 / 2 |
| Four crossed robustness cases | 0.5 or 1.5 | 1 | 0.75 or 1.25 | 1 |

Experiment 1 uses nine distinct configurations including the shared baseline.
Experiment 2 interprets the resulting decisions using their evaluation paths.
Experiment 3 adds four crossed excitation / Human-cost configurations.

The transformation K_tau(u) = K_0(u/tau)/tau preserves infinite-horizon kernel
mass; mass realized by horizon T = 8 can change. Human-cost variation changes
only the fixed coefficient 3.25; switch-fee variation changes only the fee 0.20
per realized switch. Action, effort and switching-intensity costs remain fixed.
""")

code("""
from pathlib import Path
import sys
import importlib.util
import platform

# Find the repository from this folder, the repository root, or a descendant.
_cwd = Path.cwd().resolve()
REPO_ROOT = next(
    (p for p in (_cwd, *_cwd.parents) if (p / "cascade_ai").is_dir()), None
)
if REPO_ROOT is None:
    raise RuntimeError(
        "Start the kernel with its working directory inside the "
        "'Cascade AI Experiment' repository."
    )
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
STUDY_ROOT = REPO_ROOT / "detailed_analysis"
_required = ("numpy", "scipy", "pandas", "matplotlib", "torch", "IPython")
_missing = [name for name in _required if importlib.util.find_spec(name) is None]
print(f"Repository: {REPO_ROOT}")
print(f"Python: {sys.executable} ({platform.python_version()})")
if _missing:
    raise RuntimeError(
        "Missing packages: " + ", ".join(_missing) + ". Select the configured "
        "Cascade AI (torch-gpu) kernel or install the repository requirements "
        "into your chosen environment, then restart the kernel. "
        "This notebook does not install packages automatically."
    )

import pandas as pd
from IPython.display import display, Markdown, Image, FileLink
from detailed_analysis import workflow, reporting

# Catch stale modules in an existing notebook kernel before launching workers.
_loaded_protocol = (
    getattr(workflow, "TRAIN_TRANSITIONS", None),
    getattr(workflow, "SIMULATION_DT", None),
    getattr(workflow, "DECISION_DT", None),
)
if _loaded_protocol != (1_048_576, 0.02, 0.1):
    raise RuntimeError(
        "This kernel has an outdated study configuration. Restart the kernel, "
        "reload the updated notebook, and choose Run All."
    )
OUTPUT_ROOT = Path(workflow.OUTPUT_ROOT)
print(f"Fast-study outputs: {OUTPUT_ROOT}")
""")

md("""
## Run settings

Defaults run all 13 configurations with one training seed and 1,048,576
transitions per policy. The unchanged PPO architecture uses 1,024 environments,
32 decisions per rollout and four update epochs. Development checks occur every
131,072 transitions (four rollouts), giving eight checks. Learning-rate decay
starts at 262,144 transitions (rollout 8), ends at 786,432 (rollout 24), and keeps
a minimum multiplier of 0.1. The minimum-transition diagnostic is 786,432.

Automatic concurrency
profiles short PPO jobs at concurrency 1 through 6, subject to available GPU
memory, then selects measured aggregate throughput. Profiling measures actual
environment sampling and PPO updates; it excludes development evaluation and
checkpoint I/O. Automatic profiling stops if free VRAM headroom falls below
768 MiB. Profiling uses the fast configuration and is separate from the study
fits. For manual control, set MAX_PARALLEL to a
positive integer. SCENARIO_IDS may be a list of IDs displayed by the plan cell;
leave it None for the complete study.

Held-out evaluation uses **4,096 paths per configuration and starting regime**,
in batches of 1,024. Batching controls memory use, not statistical sample size.
AI-start and Human-start results remain separate.
""")

code("""
SCENARIO_IDS = None
MAX_PARALLEL = "auto"
MAX_AUTO_JOBS = 6
SEED = 1
EVALUATION_PATHS = 4096
EVALUATION_BATCH = 1024
REUSE_BASELINE = False

# Predeclare the burst definition before comparative results are generated.
BURST_WINDOW = 1.0
BURST_THRESHOLD = 3

print({
    "scenarios": "all 13" if SCENARIO_IDS is None else SCENARIO_IDS,
    "training_seed": SEED,
    "transitions_per_policy": workflow.TRAIN_TRANSITIONS,
    "simulation_dt": workflow.SIMULATION_DT,
    "decision_dt": workflow.DECISION_DT,
    "output_root": str(OUTPUT_ROOT),
    "concurrency": MAX_PARALLEL,
    "maximum_auto_jobs": MAX_AUTO_JOBS,
    "evaluation_paths_per_start": EVALUATION_PATHS,
    "evaluation_batch": EVALUATION_BATCH,
    "reuse_compatible_baseline": REUSE_BASELINE,
    "burst_window": BURST_WINDOW,
    "burst_threshold": BURST_THRESHOLD,
})
""")

code("""
# Diagnostics and numerical checks only; no package installation.
preflight_result = workflow.preflight()
display(preflight_result)
setup_validation = workflow.validate_setup()
display(setup_validation)
""")

code("""
# Exact scenario IDs, requested multipliers, and any existing run status.
study_plan = workflow.plan()
display(study_plan)
display(vars(workflow.training_config()))
display(workflow.study_status())
""")

md("""
## Predeclared measurements and interpretation

- **Human involvement:** fraction of the full path in Human mode, with AI time
  its complement. Keep both initial regimes separate.
- **Effort:** mitigation conditional on Human time together with total
  Human-effort exposure. Paths with no Human exposure do not provide a
  positive-time conditional effort observation.
- **Switching and incidents:** realized switches, state incidents, action
  incidents and their total. Switching intensity is distinct from a takeover.
- **Burst probability:** the fraction of all evaluated paths with at least
  three combined state/action incidents in **any sliding interval of length
  1.0**. Paths with no incidents are non-burst paths. The settings above specify
  this definition before analysis.
- **Outcomes:** terminal project state, path volatility, objective, and each
  benefit/cost component. Components must reconcile with total return.
- **Event-aligned decisions:** incident, cluster and AI-to-Human takeover plots
  reuse the held-out paths. The report records alignment windows, overlap and
  boundary handling. These patterns are descriptive associations, not causal
  intervention effects.

**Uncertainty:** 90% intervals measure Monte Carlo uncertainty across evaluation
paths, conditional on the single selected fitted policy. They do **not** measure
variation across training seeds. Events in the same path are dependent; the
report's event-aligned summaries account for paths rather than treating all
events as independent replications.

For changed cost coefficients, compare actions and physical outcomes alongside
the decomposition. Objectives under different cost functions do not establish
a universal policy ranking. Use the four crossed cases to check persistence,
uncertainty and possible reversals without prescribing a direction in advance.
""")

md("""
## Train and evaluate — exploratory run

**The next cell starts computation when you choose Run All.** It profiles GPU
concurrency, trains all 13 policies including the baseline with 1,048,576
transitions each, and evaluates them on the same 0.02 / 0.1 time grid.
Progress and artifacts are saved under detailed_analysis/fast_study/runs;
the following cells write reports to detailed_analysis/fast_study/reports.
Runtime depends on the GPU and measured concurrency.

Keep the kernel and machine running until this cell returns. A notebook
interrupt stops the workers launched by this run. Before rerunning after a
failure or interruption, inspect status and worker logs. Compatible completed
fast-study fits and evaluations are skipped on rerun. Older long-study results
are kept separately and are not reused. An incomplete training fit restarts
from the same seed; this is not a full optimizer-state resume. Reporting cells
can also be run separately once evaluation artifacts are available.
""")

code("""
study_run = workflow.run_study(
    scenario_ids=SCENARIO_IDS,
    max_parallel=MAX_PARALLEL,
    seed=SEED,
    evaluation_paths=EVALUATION_PATHS,
    evaluation_batch=EVALUATION_BATCH,
    reuse_baseline=REUSE_BASELINE,
    burst_window=BURST_WINDOW,
    burst_threshold=BURST_THRESHOLD,
    max_auto_jobs=MAX_AUTO_JOBS,
)
display(study_run)
display(workflow.study_status())
""")

md("""
## Build the report from held-out paths

This step reads saved evaluation artifacts without retraining. Check coverage
and status before interpreting a subset as the complete 13-configuration study.
Generated tables retain all metrics and their conditional Monte Carlo intervals;
the notebook displays compact views and links the full files.
""")

code("""
artifacts = reporting.build_report(root=workflow.OUTPUT_ROOT)
if not isinstance(artifacts, dict):
    raise TypeError("build_report() must return a dictionary of artifact paths.")

def artifact_path(value):
    if not isinstance(value, (str, Path)):
        return None
    path = Path(value)
    candidates = (path,) if path.is_absolute() else (
        OUTPUT_ROOT / path, STUDY_ROOT / path, REPO_ROOT / path, Path.cwd() / path,
    )
    return next((p.resolve() for p in candidates if p.is_file()), None)

def show_artifact(key, value=None):
    if value is None:
        value = artifacts.get(key)
    path = artifact_path(value)
    if path is None:
        print(f"{key}: no generated file returned ({value!r}).")
        return
    display(Markdown(f"### {key.replace('_', ' ').capitalize()}"))
    suffix = path.suffix.lower()
    if suffix in {".png", ".jpg", ".jpeg", ".gif"}:
        display(Image(filename=str(path)))
    elif suffix in {".md", ".txt"}:
        display(Markdown(path.read_text(encoding="utf-8")))
    elif suffix == ".csv":
        table = pd.read_csv(path)
        preferred = [
            "scenario", "initial_regime", "human_time_pct", "human_effort",
            "effort_exposure", "switches", "state_incidents", "action_incidents",
            "total_incidents", "burst_probability", "terminal_quality", "objective",
        ]
        columns = [name for name in preferred if name in table.columns]
        view = table[columns] if key == "metrics" and columns else table
        with pd.option_context("display.max_rows", 60, "display.max_columns", 16):
            display(view.head(60))
        print(f"Full file: {len(table):,} rows, {len(table.columns)} columns.")
    display(FileLink(str(path)))

show_artifact("metrics")
""")

code("""
# One-factor changes, separately by initial regime.
show_artifact("parameter_response")
show_artifact("parameter_response_outcomes")

# Descriptive responses around incidents/clusters and actual takeovers.
show_artifact("event_aligned")
for index, value in enumerate(artifacts.get("extra_event_figures", []), start=1):
    show_artifact(f"Supplementary event analysis {index}", value=value)
""")

code("""
# Benefits, operating costs, switching costs and continuous/jump risk penalties.
show_artifact("decomposition")

# The four crossed excitation / Human-cost configurations.
show_artifact("robustness")
""")

code("""
show_artifact("interpretation")

def iter_artifact_paths(value, label=""):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from iter_artifact_paths(child, f"{label}/{key}".strip("/"))
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from iter_artifact_paths(child, f"{label}/{index + 1}")
    else:
        path = artifact_path(value)
        if path is not None:
            yield label, path

display(Markdown("### All generated artifacts"))
_seen_paths = set()
for label, path in iter_artifact_paths(artifacts):
    if path not in _seen_paths:
        print(label)
        display(FileLink(str(path)))
        _seen_paths.add(path)
""")

md("""
## Reading the findings

Use the response plots to describe how the fitted policy changes Human time,
effort, switching, incidents and project quality. Use event-aligned plots to
describe when those behaviors occur, and the decomposition to explain the
objective's economic and risk tradeoffs. Check whether the crossed cases
preserve the direction of one-factor patterns or reveal reversals.

Keep Monte Carlo precision separate from optimizer reliability: one training
seed cannot establish stability across independent fits. The shorter budget
may leave policies less converged, and the coarser time grid introduces a
different numerical approximation. Narrow path-level intervals do not remove
these limitations. Saved plans, validation receipts,
run metadata and report tables record what was actually computed.
""")


def build():
    notebook = dict(cells=CELLS, metadata={
        "kernelspec": {
            "display_name": "Cascade AI (torch-gpu)",
            "language": "python", "name": "cascade-torch-gpu",
        },
        "language_info": {
            "name": "python", "version": "3.12", "file_extension": ".py",
            "mimetype": "text/x-python", "pygments_lexer": "ipython3",
            "codemirror_mode": {"name": "ipython", "version": 3},
            "nbconvert_exporter": "python",
        },
    }, nbformat=4, nbformat_minor=5)
    try:
        import nbformat
    except ImportError:
        pass
    else:
        nbformat.validate(nbformat.from_dict(notebook))
    OUTPUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n",
                      encoding="utf-8")
    return OUTPUT


if __name__ == "__main__":
    print(build())
