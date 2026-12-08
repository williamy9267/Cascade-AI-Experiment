"""Publication exports for the fixed-budget, original-grid comparative study.

Call ``build(study_root)`` only after reporting.build_report(study_root) and
risk_selection.build(study_root). This module never trains or evaluates a policy.
It reads the new study's completed results and writes only to its paper_exports
subdirectory. Historical continuation-study figures and conclusions are not used.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


REPOSITORY = Path(__file__).resolve().parents[1]
TRANSITIONS = 15_728_640


def _plot_module():
    """Reuse plotting functions, never the historical module's build or prose."""
    path = REPOSITORY / "paper_reports" / "comparative_statics" / "build_report.py"
    spec = importlib.util.spec_from_file_location("_matched_publication_plotting", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _validate(data, metadata, plots):
    """Reject stale coarse-grid results and partial or mixed-budget studies."""
    metrics, ci = data["metrics.csv"], data["metrics_with_ci.csv"]
    expected = {(scenario, start) for scenario in plots.ORDER for start in ("AI", "Human")}
    actual = set(metrics[["scenario", "initial_regime"]].itertuples(index=False, name=None))
    if actual != expected or len(metrics) != 26:
        raise ValueError("Expected exactly thirteen configurations by two initial regimes.")
    required = set(plots.METRICS) | {"volatility"}
    cells = ci[ci.metric.isin(required)]
    if cells.duplicated(["scenario", "initial_regime", "metric"]).any():
        raise ValueError("Duplicate configuration/initial-regime/metric interval rows.")
    expected_cells = {(scenario, start, metric) for scenario, start in expected for metric in required}
    actual_cells = set(cells[["scenario", "initial_regime", "metric"]].itertuples(index=False, name=None))
    if actual_cells != expected_cells or set(cells.n) != {4096}:
        raise ValueError("Expected 4,096 evaluated paths for every table and response-plot metric.")
    wide = metrics.set_index(["scenario", "initial_regime"])
    for row in cells.itertuples():
        if not np.isclose(row.mean, wide.loc[(row.scenario, row.initial_regime), row.metric],
                          rtol=1e-12, atol=1e-12, equal_nan=True):
            raise ValueError("Point-estimate and interval tables disagree.")
    if metadata.get("training_seeds_per_configuration") != 1 or metadata.get("ci_level") != .9:
        raise ValueError("Expected one fitted seed and conditional 90% evaluation intervals.")
    if set(metadata.get("scenario_ids", [])) != set(plots.ORDER) or metadata.get("horizon") != 8.:
        raise ValueError("Scenario list or project horizon differs from the declared study.")
    protocol = metadata["study_protocol"]
    if (protocol.get("simulation_dt") != .01 or protocol.get("decision_dt") != .05
            or protocol.get("proposal_slots") != 10
            or protocol.get("training_transitions") != TRANSITIONS
            or protocol.get("adaptive_training") or protocol.get("variable_training_budgets")):
        raise ValueError("Expected original .01/.05 grid, ten proposal slots and a fixed 15,728,640-transition budget.")
    for field in ("training_transitions_by_scenario", "actual_training_transitions_by_scenario"):
        counts = protocol.get(field, {})
        if set(counts) != set(plots.ORDER) or set(counts.values()) != {TRANSITIONS}:
            raise ValueError(f"Incomplete or mismatched fixed training budgets: {field}")
    selected = protocol.get("best_checkpoint_transitions_by_scenario", {})
    if set(selected) != set(plots.ORDER) or any(
            not isinstance(value, (int, float)) or not 0 < value <= TRANSITIONS for value in selected.values()):
        raise ValueError("Every selected checkpoint must have a recorded training count within the completed budget.")
    schedule = metadata["evaluation_schedule"]
    expected_schedule = dict(paths_per_start=4096, batch_size=4096,
                             common_evaluation_seed=783000000, simulation_dt=.01,
                             decision_dt=.05, proposal_slots=10)
    if any(schedule.get(key) != value for key, value in expected_schedule.items()):
        raise ValueError("Evaluation must match the original single-batch 4,096-path schedule and seed.")
    if metadata.get("burst", {}).get("window") != 1. or metadata.get("burst", {}).get("threshold") != 3:
        raise ValueError("Caption burst definition does not match the report.")
    event = metadata.get("event_alignment", {})
    if event.get("window") != 1. or event.get("step") != .05:
        raise ValueError("Caption event window or lag grid does not match the report.")


def _interval_frame(ci, plots):
    frame = ci[ci.metric.isin(plots.METRICS)].copy()
    frame["configuration"] = frame.scenario.map(plots.NAME)
    frame["metric_label"] = frame.metric.map(plots.DISPLAY)
    for column in ("mean", "se", "lower", "upper"):
        frame[column] *= frame.metric.map(plots._scale)
    frame["scenario_order"] = frame.scenario.map(dict(zip(plots.ORDER, range(13))))
    frame["metric_order"] = frame.metric.map(dict(zip(plots.METRICS, range(7))))
    return frame.sort_values(["initial_regime", "scenario_order", "metric_order"]).drop(
        columns=["scenario_order", "metric_order"])


def _compact_tex(frame, plots):
    """Twenty-six rows, preserving three-decimal means and interval endpoints."""
    lookup = frame.set_index(["scenario", "initial_regime", "metric"])
    lines = [
        r"% Requires booktabs. Replace the long interval table with this table.",
        r"% Generated from this study only; all seven metrics retain three decimals.",
        r"\begingroup",
        r"\newcommand{\csCI}[3]{\shortstack[c]{#1\\{\fontsize{7}{8}\selectfont [#2,#3]}}}",
        r"\begin{table}[p]", r"\centering",
        r"\caption{Supervision and project outcomes under the original numerical protocol. Means appear above conditional 90\% evaluation-path Monte Carlo intervals.}",
        r"\label{tab:comparative-intervals}", r"\fontsize{8}{9}\selectfont",
        r"\setlength{\tabcolsep}{1.5pt}", r"\renewcommand{\arraystretch}{1.02}",
        r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
        r"Configuration & \shortstack{Human\\time (\%)} & \shortstack{Conditional\\effort} & \shortstack{Switches\\/ path} & \shortstack{Incidents\\/ path} & \shortstack{Burst\\prob. (\%)} & \shortstack{Terminal\\quality} & Objective \\",
    ]
    for start, panel in (("AI", "A"), ("Human", "B")):
        lines += [r"\midrule", rf"\multicolumn{{8}}{{@{{}}l}}{{\textbf{{Panel {panel}: {start} initial regime}}}} \\",
                  r"\addlinespace[2pt]"]
        for index, scenario in enumerate(plots.ORDER):
            label = plots.NAME[scenario]
            if scenario == "baseline":
                label = rf"\textbf{{{label}}}"
            cells = [label]
            for metric in plots.METRICS:
                row = lookup.loc[(scenario, start, metric)]
                values = [f"{row[key]:.3f}" if np.isfinite(row[key]) else r"\textemdash"
                          for key in ("mean", "lower", "upper")]
                cells.append(r"\csCI{" + "}{".join(values) + "}")
            lines.append(" & ".join(cells) + r" \\")
            if index in (0, 2, 4, 6, 8):
                lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
              r"\begin{minipage}{\textwidth}\fontsize{7}{8}\selectfont",
              r"\textit{Notes:} One training seed per configuration; 4,096 held-out paths per initial regime, evaluated in one batch. Simulation/decision steps are 0.01/0.05; every training run completes 15,728,640 transitions, and the selected development checkpoint may occur earlier. The original baseline policy is reused. Intervals are conditional on fitted policies and do not measure training-seed variability. Effort is pooled Human effort divided by pooled Human time. A burst is at least three combined incidents in a closed one-unit window; the horizon is eight. Crossed rows vary excitation $A$ and Human fixed cost. Unlisted multipliers equal one. Cost changes alter the objective's valuation, so raw objective levels are not a universal ranking. An em dash denotes an undefined quantity.",
              r"\end{minipage}", r"\end{table}", r"\endgroup"]
    return "\n".join(lines) + "\n"


def _captions():
    common = ("One training seed per configuration; 4,096 held-out evaluation paths per initial regime in one batch. "
              "Simulation and decision steps are 0.01 and 0.05, with horizon eight. Each fit completes 15,728,640 training "
              "transitions; the selected development checkpoint can occur earlier. The original baseline policy is reused. "
              "Error bars are pointwise 90% evaluation-path Monte Carlo intervals conditional on the fitted policies, "
              "not uncertainty across training seeds, and are not adjusted for multiple comparisons. Blue circles: AI start; "
              "orange squares: Human start.")
    return {
        "main_table": "Table 1. Supervision and project outcomes across model configurations. Separate panels distinguish "
        "AI and Human initial regimes. Human time is a percentage of the horizon; conditional effort is pooled Human effort "
        "divided by pooled Human time. Switches and combined state/action incidents are counts per path. A burst means at least "
        "three combined incidents in a closed sliding one-unit window. Terminal quality is the project state, not its terminal "
        "utility. Cost changes alter valuation, so raw objective levels do not rank policies under a common objective. " + common,
        "appendix_oversight_responses": "Figure A1. Supervision responses to one-factor changes. Each column varies only its "
        "displayed multiplier; the dotted vertical line denotes the baseline. Conditional effort is a pooled exposure ratio. " + common,
        "appendix_physical_responses": "Figure A2. Incident and project outcomes under separately fitted supervision policies. "
        "Excitation effects include the fitted policy's response and are not direct effects with policy held fixed. "
        "Timescale normalization preserves infinite-horizon kernel mass, not mass realized before the finite project horizon. " + common,
        "appendix_economic_responses": "Figure A3. Objective and mean path volatility across one-factor configurations. "
        "Volatility is sqrt([X]_T/T) averaged across paths, with diffusion and incident jumps included in quadratic variation. "
        "Higher objective is preferred within a fixed valuation; cost changes prevent universal rankings across coefficients. " + common,
        "appendix_robustness_controls": "Figure A4. Endpoint changes in supervision across crossed risk and cost settings. "
        "Left: excitation 1.5 minus 0.5 at each Human-cost multiplier. Right: Human cost 1.25 minus 0.75 at each excitation "
        "multiplier. The middle point uses one-factor results and outer points use crossed configurations. Intervals use paired "
        "common-random-number path contrasts, including paired influence functions for conditional effort. Connecting lines "
        "do not establish monotonicity between sampled settings. " + common,
        "appendix_robustness_outcomes": "Figure A5. Endpoint changes in incident burden and terminal quality across crossed "
        "risk and cost settings. Axes and paired contrasts follow Figure A4; pp denotes percentage points. An interval crossing "
        "zero leaves the direction unresolved at this conditional Monte Carlo precision. " + common,
        "appendix_reward_decomposition": "Figure A6. Mean signed objective contributions. Benefits are positive; operating "
        "and switching costs and volatility penalties are negative. Black dots show the reconstructed objective. Human and AI "
        "operating terms include fixed and action costs, with effort costs in the Human term. Switching combines the per-switch "
        "fee and unchanged quadratic switching-rate penalty. A / cost labels denote crossed multipliers. This decomposition "
        "is descriptive; component intervals are in appendix_decomposition.csv. " + common,
        "appendix_baseline_event_alignment": "Figure A7. Baseline supervision around incidents, cluster onsets and takeovers. "
        "An incident is either channel; a cluster onset is the first incident of a forward one-unit window containing at least "
        "three incidents, so identification is retrospective. Only complete [-1,1] windows enter; anchors are separated by at "
        "least two time units within each path. Windows are averaged within paths and eligible paths receive equal weight. "
        "Conditional effort and AI-only takeover intensity use the corresponding exposure denominators. Shading is pointwise "
        "90% conditional path Monte Carlo uncertainty. Microstep values are left-constant on a 0.05-unit lag grid. These selected "
        "event patterns describe behavior and do not identify causal intervention effects. Blue: AI start; orange: Human start.",
        "appendix_risk_selection": "Figure A8. Human-cost changes and periods selected for supervision at baseline excitation. "
        "Human time and effort are pooled across microsteps. Unmitigated excitation is inferred as "
        "H=(lambda_S+lambda_A-0.6)/(1-e) during Human operation, excluding e>=0.999 only for H inference. Exclusion counts "
        "are reported in appendix_risk_selection.csv. The right panel is a Human-time-weighted descriptive mean; dependent "
        "microsteps do not supply independent observations or confidence intervals. Associations do not identify a causal or "
        "optimal takeover threshold. Blue circles: AI start; orange squares: Human start. Each setting uses 4,096 paths per start.",
    }


def _diagnostic_note(root, metadata):
    protocol = metadata["study_protocol"]
    selected = list(protocol["best_checkpoint_transitions_by_scenario"].values())
    text = ("\n\n## Training and baseline provenance\n\n"
            "This study reuses the original filtered Hawkes-PPO baseline policy and fits the other twelve configurations "
            "at the original numerical grid and fixed training budget. Every fit completes 15,728,640 transitions; selected "
            f"checkpoint counts range from {min(selected):,} to {max(selected):,}. "
            "The finite training budget and development-checkpoint selection do not certify convergence or global optimality. "
            "A single training seed cannot quantify optimization variability.\n")
    summary = root / "training_summary.csv"
    if summary.exists():
        frame = pd.read_csv(summary)
        text += (f"\nThe recorded training summary contains {len(frame)} configuration rows; detailed diagnostics and checkpoint "
                 "counts are copied to appendix_training.csv. Stability diagnostics, when present, are descriptive and are not "
                 "a prerequisite for retaining fixed-budget results.\n")
        if "reused_baseline" in frame and "stabilized" in frame:
            reused = frame.reused_baseline.astype(str).str.lower().isin(("true", "1"))
            new_fits = frame.loc[~reused]
            checked = new_fits.stabilized.notna()
            passed = new_fits.loc[checked, "stabilized"].astype(str).str.lower().isin(("true", "1"))
            if checked.any():
                text += (f"\nOf {int(checked.sum())} newly trained fits with a recorded stability flag, "
                         f"{int(passed.sum())} passed that diagnostic and {int((~passed).sum())} did not. "
                         "A passed flag is an empirical plateau diagnostic, not proof of an optimal policy; failed or missing "
                         "flags should be reviewed alongside development trajectories.\n")
    reproduction = root / "baseline_reproduction.json"
    if reproduction.exists():
        record = json.loads(reproduction.read_text(encoding="utf-8-sig"))
        status = record.get("status", record.get("passed", record.get("matches_original", "see receipt")))
        text += f"\nBaseline reproduction receipt status: `{status}`. Full checks and tolerances are saved in baseline_reproduction.json.\n"
    else:
        text += "\nNo baseline reproduction receipt was present when exports were built; numerical agreement with the original report is not asserted here.\n"
    return text


def build(root):
    """Build new-study exports only; return artifact paths and provenance."""
    root = Path(root).resolve()
    source, output = root / "reports", root / "paper_exports"
    # Protect established reports even if this new entry point is miscalled.
    protected = [REPOSITORY / "paper_reports", REPOSITORY / "detailed_analysis" / "continuation_study"]
    if any(root == path or path in root.parents for path in protected):
        raise ValueError("Use the new matched-study directory, not an existing paper or continuation-study folder.")
    if output.resolve().parent != root:
        raise ValueError("Publication output must remain inside the selected study directory.")
    names = ["metrics.csv", "metrics_with_ci.csv", "robustness.csv", "decomposition.csv", "event_aligned.csv",
             "oversight_risk_selection.csv", "oversight_risk_selection_metadata.json", "report_metadata.json", "interpretation.md"]
    paths = {f"reports/{name}": source / name for name in names}
    for name in ("training_summary.csv", "baseline_reproduction.json"):
        if (root / name).exists():
            paths[name] = root / name
    before = {name: _sha(path) for name, path in paths.items()}
    data = {name: pd.read_csv(source / name) for name in names if name.endswith(".csv")}
    metadata = json.loads((source / "report_metadata.json").read_text(encoding="utf-8-sig"))
    risk_metadata = json.loads((source / "oversight_risk_selection_metadata.json").read_text(encoding="utf-8-sig"))
    if risk_metadata.get("baseline_intensity_total") != .6 or risk_metadata.get("effective_effort_cutoff") != .999:
        raise ValueError("Risk-selection caption coefficients do not match the saved calculation.")
    plots = _plot_module()
    _validate(data, metadata, plots)
    output.mkdir(parents=True, exist_ok=True)
    intervals = _interval_frame(data["metrics_with_ci.csv"], plots)
    with plots.plt.rc_context(plots.STYLE):
        table = plots._main_table(data["metrics.csv"], output)
        plots._responses(data["metrics_with_ci.csv"], ["human_time_pct", "human_effort", "switches"], "appendix_oversight_responses", output)
        plots._responses(data["metrics_with_ci.csv"], ["total_incidents", "burst_probability", "terminal_quality"], "appendix_physical_responses", output)
        plots._responses(data["metrics_with_ci.csv"], ["objective", "volatility"], "appendix_economic_responses", output)
        plots._robustness(data["robustness.csv"], ["human_time_pct", "human_effort", "switches"], "appendix_robustness_controls", output)
        plots._robustness(data["robustness.csv"], ["total_incidents", "burst_probability", "terminal_quality"], "appendix_robustness_outcomes", output)
        plots._decomposition(data["decomposition.csv"], output)
        plots._events(data["event_aligned.csv"], output)
        plots._risk_selection(data["oversight_risk_selection.csv"], output)
    main_path = output / "main_table.tex"
    main_text = main_path.read_text(encoding="utf-8").replace("appendix_intervals.tex", "appendix_intervals_compact.tex")
    main_text = main_text.replace("Notes: One fitted policy", "Notes: Simulation/decision steps 0.01/0.05; 15,728,640 completed training transitions per fit. The original baseline is reused; selected checkpoints can occur earlier. One fitted policy")
    main_path.write_text(main_text, encoding="utf-8")
    intervals.to_csv(output / "appendix_intervals.csv", index=False, float_format="%.17g")
    (output / "appendix_intervals_compact.tex").write_text(_compact_tex(intervals, plots), encoding="utf-8")
    for old, new in [("robustness.csv", "appendix_paired_contrasts.csv"), ("decomposition.csv", "appendix_decomposition.csv"),
                     ("oversight_risk_selection.csv", "appendix_risk_selection.csv")]:
        data[old].to_csv(output / new, index=False, float_format="%.17g")
    data["event_aligned.csv"].loc[lambda frame: frame.scenario.eq("baseline")].to_csv(
        output / "appendix_baseline_event_alignment.csv", index=False, float_format="%.17g")
    for old, new in [("training_summary.csv", "appendix_training.csv"), ("baseline_reproduction.json", "baseline_reproduction.json")]:
        if (root / old).exists():
            (output / new).write_bytes((root / old).read_bytes())
    (output / "appendix_risk_selection_metadata.json").write_bytes((source / "oversight_risk_selection_metadata.json").read_bytes())
    captions = _captions()
    (output / "captions.json").write_text(json.dumps(captions, indent=2) + "\n", encoding="utf-8")
    (output / "captions.md").write_text("# Copy-ready captions\n\n" + "\n\n".join(captions.values()) + "\n", encoding="utf-8")
    interpretation = (source / "interpretation.md").read_text(encoding="utf-8-sig")
    (output / "interpretation.md").write_text(interpretation + _diagnostic_note(root, metadata), encoding="utf-8")
    after = {name: _sha(path) for name, path in paths.items()}
    if before != after:
        raise RuntimeError("Source reports changed while exports were generated; rebuild after the source is stable.")
    artifacts = {stem: {extension: str(output / f"{stem}.{extension}") for extension in ("pdf", "png")}
                 for stem in captions}
    manifest = dict(source=str(source), output=str(output), source_sha256=before, protocol=metadata,
                    read_only_source_verified=True, main_table_rows=len(table), full_interval_rows=len(intervals),
                    compact_interval_rows=26, pdf_count=len(artifacts), artifacts=artifacts,
                    files={path.name: str(path) for path in sorted(output.iterdir()) if path.is_file() and path.name != "manifest.json"})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.root), indent=2))
