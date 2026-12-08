"""Build a read-only continuation-results notebook; do not execute its cells."""
from __future__ import annotations

import hashlib
import json
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "Extended Oversight Analysis.ipynb"
CELLS = []


def add(kind, source):
    source = textwrap.dedent(source).strip() + "\n"
    item = {
        "cell_type": kind,
        "id": hashlib.sha256((str(len(CELLS)) + source).encode()).hexdigest()[:12],
        "metadata": {},
        "source": source.splitlines(keepends=True),
    }
    if kind == "code":
        compile(source, f"<continuation notebook cell {len(CELLS) + 1}>", "exec")
        item.update(execution_count=None, outputs=[])
    CELLS.append(item)


def md(source):
    add("markdown", source)


def code(source):
    add("code", source)


md("""
# Extended oversight analysis: continuation results

This notebook inspects the extended Hawkes-PPO study saved under
**detailed_analysis/continuation_study**. **Run All is read-only by default**:
it displays saved training diagnostics, comparisons with the fast pilot, and
oversight analysis without starting workers, retraining, or rebuilding reports.

Select **Cascade AI (torch-gpu)**. Missing outputs are reported as pending and
do not stop the notebook. Rerun display cells as files become available. Existing
fast-study outputs and the original analysis notebook are preserved.

Training is an optional explicit action in the final code cell, disabled by
default. No claim about convergence is made before the diagnostics exist.
""")

code("""
READONLY_RESULTS = True

from pathlib import Path
import sys
import json

_cwd = Path.cwd().resolve()
REPO_ROOT = next(
    (p for p in (_cwd, *_cwd.parents) if (p / "cascade_ai").is_dir()), None
)
if REPO_ROOT is None:
    raise RuntimeError(
        "Start this notebook inside the 'Cascade AI Experiment' repository."
    )
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SOURCE_ROOT = REPO_ROOT / "detailed_analysis"
OUTPUT_ROOT = SOURCE_ROOT / "continuation_study"
REPORT_ROOT = OUTPUT_ROOT / "reports"

import pandas as pd
from IPython.display import display, Markdown, Image, FileLink, JSON

print(f"Results directory: {OUTPUT_ROOT}")
print(f"Read-only results mode: {READONLY_RESULTS}")
if not OUTPUT_ROOT.is_dir():
    print("Continuation results are not available yet; display cells will show pending files.")
""")

md("""
## What is being continued

The solver is **Hawkes-PPO with filters enabled**, using the same 40 public
incident-history features, information restrictions and regime-specific
architecture as the fast study. Private recommendation error and the physical
kernel bank remain outside the policy's observation.

Continuation loads saved policy/value-network weights and Adam optimizer state.
Simulation environments restart because the earlier checkpoints did not include
the private physical filter bank required to reconstruct those environments.
This is a continuation of learning, not an exact replay of the interrupted
simulator and its random streams.

The learning rates restart at the base values **0.0003 for the actor** and
**0.0005 for the critic**, followed by a slower decay schedule. The initial
target is **3,145,728 cumulative transitions per policy**, with adaptive
extension up to **5,242,880 cumulative transitions** before any optional
finishing stage. A budget cap is a computation limit, not evidence that
convergence has been reached. Read the saved configuration and diagnostics for
the actual stopping result.

A third, bounded finishing stage was used for the **timescale tau = 2** case
and the **high-excitation / low-Human-cost** case. It allowed at most
**1,048,576 additional transitions**, with a cumulative ceiling of **6,291,456**,
and constant learning rates **0.00001 for the actor** and **0.00002 for the
critic**. The saved finishing_settings.json records this stage.

Only the high-excitation / low-Human-cost case needed a residual confirmation
stage, with the **same learning rates and unchanged stopping criteria**.
Its ceiling was **8,388,608**, but it stopped at **6,422,528 cumulative
transitions**: one additional scheduled development interval of **131,072**
confirmed the second passing window. The full residual ceiling was not used.

All 13 training trajectories ultimately met the specified empirical
stabilization diagnostic. This does not establish global optimality, and the
overlapping passing windows are not independent confirmations. The notebook
only inspects these saved outcomes; it does not launch finishing stages.

The physical horizon remains **8**, simulation microsteps **0.02**, and decision
intervals **0.1**. Thus the continuation preserves the pilot's time grid while
increasing learning time. There is still **one training seed** per configuration.
Evaluation intervals describe Monte Carlo uncertainty conditional on the fitted
policy; they do not quantify variation across independent training seeds.
""")

code("""
def find_artifact(*names):
    # Diagnostics may live at the study root or beside the analysis reports.
    for name in names:
        for folder in (REPORT_ROOT, OUTPUT_ROOT, OUTPUT_ROOT / "runs"):
            path = folder / name
            if path.is_file():
                return path
    return None

def link_artifact(path):
    if path is not None:
        display(FileLink(str(path)))

def show_table(*names, title=None, limit=60, preferred=None):
    path = find_artifact(*names)
    if title:
        display(Markdown(f"### {title}"))
    if path is None:
        print(f"Pending: {' or '.join(names)}")
        return None
    try:
        if path.suffix.lower() == ".json":
            value = json.loads(path.read_text(encoding="utf-8"))
            display(JSON(value, expanded=False))
        else:
            table = pd.read_csv(path)
            columns = [name for name in (preferred or []) if name in table.columns]
            view = table[columns] if columns else table
            with pd.option_context("display.max_rows", limit, "display.max_columns", 18):
                display(view.head(limit))
            print(f"Saved table: {len(table):,} rows and {len(table.columns)} columns.")
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        print(f"{path.name} is not readable yet: {exc}")
        return None
    link_artifact(path)
    return path

def show_figure(name, title=None):
    path = find_artifact(name)
    if title:
        display(Markdown(f"### {title}"))
    if path is None:
        print(f"Pending: {name}")
        return None
    try:
        display(Image(filename=str(path)))
    except (OSError, ValueError) as exc:
        print(f"{path.name} is not readable yet: {exc}")
        return None
    link_artifact(path)
    return path

def show_text(name, title=None):
    path = find_artifact(name)
    if title:
        display(Markdown(f"### {title}"))
    if path is None:
        print(f"Pending: {name}")
        return None
    try:
        display(Markdown(path.read_text(encoding="utf-8")))
    except OSError as exc:
        print(f"{path.name} is not readable yet: {exc}")
        return None
    link_artifact(path)
    return path

_expected = [
    "convergence_summary.csv", "convergence_summary.json", "training_progress.png",
    "pilot_comparison.csv", "metrics_with_ci.csv", "parameter_response.png",
    "parameter_response_outcomes.png", "event_aligned.png",
    "decomposition.png", "robustness.png",
]
display(pd.DataFrame([
    {"artifact": name, "available": find_artifact(name) is not None}
    for name in _expected
]))
""")

md("""
## Verify the selected Hawkes-PPO checkpoints

This read-only audit loads each completed configuration's selected checkpoint
from its training receipt onto the **CPU**. It verifies the stored algorithm,
enabled Hawkes filters, both regime-specific actor input dimensions, simulation
grid and transition accounting. The 46 actor inputs include **40 public
incident-history columns**; the private physical filter bank is not supplied.
Missing receipts or checkpoints remain pending.

These are trusted local study checkpoints. Loading their saved weights and
metadata does not evaluate a policy, initialize CUDA, or start training.
""")

code("""
import torch

_spec_file = next(
    (p for p in (OUTPUT_ROOT / "configurations.json", SOURCE_ROOT / "configurations.json")
     if p.is_file()),
    None,
)
if _spec_file is not None:
    _scenario_ids = [
        item["id"] for item in json.loads(_spec_file.read_text(encoding="utf-8"))
    ]
else:
    _scenario_ids = sorted(p.name for p in (OUTPUT_ROOT / "runs").glob("*") if p.is_dir())

_audit_rows, _pending = [], []
for _scenario_id in _scenario_ids:
    _receipt_path = OUTPUT_ROOT / "runs" / _scenario_id / "training_receipt.json"
    if not _receipt_path.is_file():
        _pending.append(_scenario_id)
        continue
    _receipt = json.loads(_receipt_path.read_text(encoding="utf-8"))
    if _receipt.get("status") != "complete":
        _pending.append(_scenario_id)
        continue
    _checkpoint = Path(_receipt["checkpoint"])
    if not _checkpoint.is_absolute():
        _checkpoint = OUTPUT_ROOT / _checkpoint
    if not _checkpoint.is_file():
        _pending.append(_scenario_id + " (selected checkpoint pending)")
        continue

    # CPU-only deserialization of trusted checkpoints; no policy or environment.
    _pack = torch.load(_checkpoint, map_location="cpu", weights_only=False)
    _cfg, _weights = _pack["config"], _pack["actor"]
    assert _cfg["method"] == "ppo", f"{_scenario_id}: selected method is not PPO"
    assert _cfg["filters"] is True, f"{_scenario_id}: Hawkes filters are disabled"
    _widths = [
        int(_weights[f"net.heads.{head}.0.weight"].shape[1]) for head in (0, 1)
    ]
    assert _widths == [46, 46], f"{_scenario_id}: actor input widths {_widths}"
    _history_widths = [
        int(_weights[f"net.heads.{head}.0.weight"][:, 3:43].shape[1])
        for head in (0, 1)
    ]
    assert _history_widths == [40, 40], f"{_scenario_id}: history feature dimensions differ"
    assert abs(float(_cfg["dt"]) - 0.02) < 1e-12, f"{_scenario_id}: simulation grid mismatch"
    assert abs(float(_cfg["decision_dt"]) - 0.1) < 1e-12, f"{_scenario_id}: decision grid mismatch"

    _selected = int(_pack["transitions"])
    _completed = int(_receipt["actual_transitions"])
    assert _selected == int(_receipt["best_checkpoint_transitions"]), (
        f"{_scenario_id}: receipt and selected checkpoint transitions differ"
    )
    assert 0 < _selected <= _completed, f"{_scenario_id}: invalid transition accounting"
    _audit_rows.append({
        "scenario": _scenario_id,
        "method": _cfg["method"],
        "filters": _cfg["filters"],
        "actor_inputs_each_regime": _widths[0],
        "public_history_features": _history_widths[0],
        "simulation_dt": _cfg["dt"],
        "decision_dt": _cfg["decision_dt"],
        "selected_transitions": _selected,
        "completed_transitions": _completed,
        "audit": "passed",
    })
    del _pack, _weights

if _audit_rows:
    display(pd.DataFrame(_audit_rows))
    print(f"Verified {len(_audit_rows)} completed selected Hawkes-PPO checkpoints on CPU.")
else:
    print("No completed selected checkpoints are available for audit yet.")
if _pending:
    print("Pending configurations: " + ", ".join(_pending))
""")

md("""
## Training progress and convergence diagnostics

The table and curves record what the continuation actually achieved. Inspect
the cumulative training budget, development-return trajectory, stopping
diagnostic and checkpoint selected for each configuration. A flat development
curve or a reached transition cap is a diagnostic, not a proof of convergence.
The report may contain a mixture of completed and pending configurations while
the study is running.
""")

code("""
show_table(
    "convergence_summary.csv", "convergence_summary.json",
    title="Convergence summary",
)
show_figure("training_progress.png", title="Training progress")
for _filename, _title in (
    ("development_drift.csv", "Development drift across recent checks"),
    ("development_drift_status.csv", "Development-drift diagnostic coverage"),
):
    if find_artifact(_filename) is not None:
        show_table(_filename, title=_title)
if find_artifact("development_drift_notes.md") is not None:
    show_text("development_drift_notes.md", title="Development-drift interpretation")
if find_artifact("finishing_settings.json") is not None:
    show_table("finishing_settings.json", title="Recorded finishing-stage settings")
if find_artifact("residual_terminal_quality_drift.json") is not None:
    show_table(
        "residual_terminal_quality_drift.json",
        title="Residual terminal-quality drift and final confirmation",
    )
""")

code("""
# The reviewed scientific summary is written after the final results are checked.
show_text("reviewed_interpretation.md", title="Reviewed interpretation")
""")

md("""
## Comparison with the fast pilot

Compare the continued policy with its fast-study predecessor using the saved
comparison table. Read its metadata for evaluation pairing and metric
definitions. Improvements in selected development return are distinct from
improvements on held-out evaluation paths. Continue to keep AI-start and
Human-start results separate.
""")

code("""
show_table("pilot_comparison.csv", title="Continuation versus fast study")
if find_artifact("selection_sensitivity.csv") is not None:
    show_table("selection_sensitivity.csv", title="Sensitivity to selected versus final policies")
if find_artifact("pilot_comparison.png") is not None:
    show_figure("pilot_comparison.png", title="Pilot comparison")
""")

md("""
## Oversight outcomes

The metrics table includes Human time, Human-conditional mitigation effort,
effort exposure, switching, incident channels, burst probability, terminal
quality, path volatility and objective. Conditional effort must be read
together with Human exposure. Confidence intervals are conditional path-level
Monte Carlo intervals from one fitted training seed.

Parameter-response and crossed-case plots describe adaptation to modeled risks
and costs. Raw objectives under different cost coefficients do not give a
universal ranking of policies. Use actions, physical outcomes and the
reward/cost decomposition together.
""")

code("""
show_table("metrics_with_ci.csv", "metrics.csv", title="Metrics and conditional intervals")

show_figure("parameter_response.png", title="Parameter responses: oversight decisions")
show_figure(
    "parameter_response_outcomes.png",
    title="Parameter responses: incidents, exposure and project outcomes",
)
""")

md("""
## Incident-aligned decisions and economic tradeoffs

Event-aligned patterns are descriptive associations. Distinguish proposed
switching intensity from actual AI-to-Human takeovers, and consult the report
metadata for alignment windows and handling of overlapping events. Incidents
within one evaluation path are dependent.

The decomposition separates running/terminal benefits from operating,
switching and risk costs. Crossed excitation / Human-cost configurations show
whether one-factor patterns persist, become uncertain, or reverse.
""")

code("""
show_figure("event_aligned.png", title="Oversight around incidents and takeovers")
for path in sorted(REPORT_ROOT.glob("event_aligned_*.png")):
    show_figure(path.name, title=path.stem.replace("_", " ").capitalize())
show_figure("decomposition.png", title="Reward and cost decomposition")
show_figure("robustness.png", title="Crossed robustness configurations")
""")

md("""
## Oversight selection and actual takeover timing

These supplementary results describe the incident conditions in which Human
oversight occurs and the timing of realized takeovers relative to incidents.
They are descriptive associations, not causal effects. Any displayed confidence
intervals concern evaluation paths conditional on the fitted policy, not
variation across training seeds. Pilot and continued policies each use the
same single training seed.
""")

code("""
show_figure(
    "oversight_risk_selection.png",
    title="Human oversight is concentrated in higher-excitation periods as fixed cost rises",
)
show_table("oversight_risk_selection.csv", title="Oversight risk-selection measurements")
show_figure(
    "takeover_incident_timing.png",
    title="Actual takeover timing relative to incidents: pilot and continued policy",
)
show_table("takeover_incident_timing.csv", title="Actual takeover and incident timing measurements")
""")

code("""
show_text("interpretation.md", title="Saved interpretation")
show_table("report_metadata.json", title="Report definitions and coverage")
show_table("study_settings.json", title="Saved continuation settings")

display(Markdown("### Available result files"))
_seen = set()
for folder in (OUTPUT_ROOT, REPORT_ROOT):
    if folder.is_dir():
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in {".csv", ".json", ".md", ".png"}:
                if path not in _seen:
                    print(path.name)
                    link_artifact(path)
                    _seen.add(path)
if not _seen:
    print("No continuation report files yet. Rerun these display cells after outputs are saved.")
""")

md("""
## Optional training — disabled by default

The cell below does nothing during a normal Run All. To intentionally launch
continuation from this notebook, first set **READONLY_RESULTS = False** in the
first code cell and rerun it, then set **RUN_TRAINING = True** below. Restart the
kernel before launching if the continuation implementation has been updated
since you imported it. The runner owns its training/evaluation process and
writes to continuation_study.

After the runner completes, rerun the display cells above to inspect its saved
results. The default read-only path never calls the training runner or report
builder.
""")

code("""
RUN_TRAINING = False

if not RUN_TRAINING:
    print("Training is disabled. This notebook only displays saved results.")
elif READONLY_RESULTS:
    print(
        "Read-only mode is still enabled. To launch continuation intentionally, "
        "set READONLY_RESULTS=False, rerun the first code cell, then rerun this cell."
    )
else:
    from detailed_analysis import continuation
    if Path(continuation.OUTPUT_ROOT).resolve() != OUTPUT_ROOT.resolve():
        raise RuntimeError("The continuation runner output directory differs from this notebook.")
    continuation_result = continuation.run_study()
    display(continuation_result)
""")


def build():
    notebook = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {
                "display_name": "Cascade AI (torch-gpu)",
                "language": "python",
                "name": "cascade-torch-gpu",
            },
            "language_info": {
                "name": "python", "version": "3.12", "file_extension": ".py",
                "mimetype": "text/x-python", "pygments_lexer": "ipython3",
                "codemirror_mode": {"name": "ipython", "version": 3},
                "nbconvert_exporter": "python",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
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
