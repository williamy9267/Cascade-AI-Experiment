"""Read-only assessment of saved continuation development-path drift.

This module never trains, changes stopping rules, or reads final evaluation
paths. It writes diagnostic reports from the last five new checks of the latest
available continuation stage. Reused development paths are not a held-out test.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent / "continuation_study"
STARTS = ("AI", "Human", "Equal_start")
METRICS = ("objective", "human_fraction", "human_effort", "switches", "incidents", "x")
DEFAULT_LIMITS = dict(human_fraction=.02, human_effort=.02, switches=.10, incidents=.15, x=.03)
FIELDS = ("value", "human_fraction", "human_time", "human_e", "switches", "state_events", "action_events", "x")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _mean_interval(difference, level=.90):
    difference = np.asarray(difference, dtype=float)
    n = len(difference)
    mean = float(difference.mean())
    se = float(difference.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    half = NormalDist().inv_cdf((1 + level) / 2) * se
    return mean, se, mean - half, mean + half


def paired_ratio_drift(first_numerator, first_denominator,
                       last_numerator, last_denominator, level=.90):
    """Change of pooled ratios; paired path influence functions give its SE."""
    a, b, c, d = [np.asarray(x, dtype=float) for x in
                   (first_numerator, first_denominator, last_numerator, last_denominator)]
    if a.ndim != 1 or not (a.shape == b.shape == c.shape == d.shape):
        raise ValueError("Paired ratio vectors must have matching one-dimensional shapes")
    if b.sum() <= 0 or d.sum() <= 0:
        return dict(first_mean=np.nan, last_mean=np.nan, paired_difference=np.nan,
                    paired_se=np.nan, ci_lower=np.nan, ci_upper=np.nan)
    first, last = float(a.sum() / b.sum()), float(c.sum() / d.sum())
    influence = (c - last * d) / d.mean() - (a - first * b) / b.mean()
    _, se, _, _ = _mean_interval(influence, level)
    delta = last - first
    half = NormalDist().inv_cdf((1 + level) / 2) * se
    return dict(first_mean=first, last_mean=last, paired_difference=delta,
                paired_se=se, ci_lower=delta - half, ci_upper=delta + half)


def _vectors(saved, start):
    if start == "Equal_start":
        # AI and Human streams share the same path-index noise. Average within
        # each pair, never combine their standard errors as independent groups.
        return {field: .5 * (saved["AI_" + field] + saved["Human_" + field]) for field in FIELDS}
    return {field: saved[start + "_" + field] for field in FIELDS}


def _metric_vector(values, metric):
    if metric == "objective":
        return values["value"]
    if metric == "incidents":
        return values["state_events"] + values["action_events"]
    return values[metric]


def summarize_window(saved_checks, transitions, limits=None, objective_limits=None, level=.90):
    """Pure numerical summary; inputs must preserve CRN path ordering."""
    if len(saved_checks) < 2 or len(saved_checks) != len(transitions):
        raise ValueError("At least two matched development checks are required")
    limits = dict(DEFAULT_LIMITS if limits is None else limits)
    objective_limits = objective_limits or {"AI": .20, "Human": .20, "Equal_start": .15}
    n = len(saved_checks[0]["AI_value"])
    for check in saved_checks:
        for start in ("AI", "Human"):
            for field in FIELDS:
                values = np.asarray(check[start + "_" + field])
                if values.shape != (n,) or not np.isfinite(values).all():
                    raise ValueError("Development paths must have finite, matching vectors at every check and start")
    rows = []
    for start in STARTS:
        vectors = [_vectors(check, start) for check in saved_checks]
        for metric in METRICS:
            if metric == "human_effort":
                means = np.array([v["human_e"].sum() / v["human_time"].sum()
                                  if v["human_time"].sum() > 0 else np.nan for v in vectors])
                result = paired_ratio_drift(vectors[0]["human_e"], vectors[0]["human_time"],
                                            vectors[-1]["human_e"], vectors[-1]["human_time"], level)
            else:
                samples = [_metric_vector(v, metric) for v in vectors]
                means = np.array([float(v.mean()) for v in samples])
                delta, se, lower, upper = _mean_interval(samples[-1] - samples[0], level)
                result = dict(first_mean=float(means[0]), last_mean=float(means[-1]),
                              paired_difference=delta, paired_se=se, ci_lower=lower, ci_upper=upper)
            finite = bool(np.isfinite(means).all())
            minimum, maximum = (float(means.min()), float(means.max())) if finite else (np.nan, np.nan)
            span = maximum - minimum
            tolerance = objective_limits[start] if metric == "objective" else limits[metric]
            increments = np.diff(means)
            rows.append(dict(initial_regime=start, metric=metric,
                             units="fraction of horizon" if metric == "human_fraction" else "model units",
                             n_pairs=n, window_checks=len(saved_checks),
                             first_transitions=int(transitions[0]), last_transitions=int(transitions[-1]),
                             transition_span=int(transitions[-1] - transitions[0]),
                             window_min=minimum, window_max=maximum, window_range=span,
                             nonmonotone_window=bool(np.any(increments > 1e-10) and np.any(increments < -1e-10)) if finite else False,
                             heuristic_range_tolerance=tolerance,
                             range_within_tolerance=bool(finite and span < tolerance),
                             paired_ci_within_tolerance=bool(np.isfinite(result["ci_lower"]) and
                                                            result["ci_lower"] > -tolerance and result["ci_upper"] < tolerance),
                             **result))
    return pd.DataFrame(rows)


def _scenario_ids(root):
    path = root / "configurations.json"
    if not path.exists():
        return sorted(p.name for p in (root / "runs").iterdir() if p.is_dir())
    value = _read(path)
    if isinstance(value, dict):
        value = value.get("scenarios", value.get("configurations", value))
        if isinstance(value, dict):
            value = list(value.values())
    return [entry["id"] for entry in value]


def _development_file(row, stage_folder):
    path = Path(row["development_paths_file"])
    if not path.is_absolute():
        path = stage_folder / path
    return path.resolve()


def _status_description(data, complete_window):
    if not data.get("training_complete", False):
        return "Training still running; this is a diagnostic snapshot."
    if data.get("stop_reason") == "development_stabilization":
        return "Heuristic development stabilization triggered; optimality is not certified."
    if not complete_window:
        return "Training ended without five new checks in the final stage; stabilization assessment is incomplete."
    return "Training reached its stage budget without triggering the stabilization rule."


def build(root=ROOT, window_checks=5, ci_level=.90):
    """Write drift, status and notes; do not make training/extension decisions."""
    root = Path(root)
    if window_checks < 2 or not 0 < ci_level < 1:
        raise ValueError("window_checks must be >=2 and ci_level must be inside (0,1)")
    all_rows, statuses = [], []
    for scenario in _scenario_ids(root):
        files = list((root / "runs" / scenario).glob("stage*/ppo_on_seed1_training.json"))
        files.sort(key=lambda p: int(p.parent.name.removeprefix("stage")))
        if not files:
            statuses.append(dict(scenario=scenario, status="pending", description="No continuation development history is available yet."))
            continue
        source = files[-1]
        data = _read(source)
        stage = source.parent.name
        # Exclude inherited pilot/earlier-stage rows. This also prevents a reset
        # of the continuation schedule from being hidden inside the window.
        candidates = [row for row in data.get("history", [])
                      if "development_paths_file" in row and "behavior_AI" in row and "behavior_Human" in row
                      and _development_file(row, source.parent).parent.parent == source.parent.resolve()]
        rows = candidates[-window_checks:]
        complete_window = len(rows) == window_checks
        last = data.get("history", [{}])[-1]
        status = dict(scenario=scenario, stage=stage, status=data.get("status", "unknown"),
                      training_complete=bool(data.get("training_complete", False)),
                      stop_reason=data.get("stop_reason", "running"),
                      actual_training_transitions=data.get("actual_transitions"),
                      best_checkpoint_transitions=data.get("best_checkpoint_transitions"),
                      new_checks_in_stage=len(candidates), window_checks=len(rows), window_complete=complete_window,
                      trainer_stop_flag=bool(last.get("plateau", {}).get("stop", False)),
                      trainer_consecutive_passes=last.get("plateau", {}).get("consecutive_passes", 0),
                      description=_status_description(data, complete_window), source_history=str(source))
        if len(rows) < 2:
            status["diagnostic_status"] = "insufficient_saved_checks"
            statuses.append(status)
            continue
        try:
            saved = []
            for row in rows:
                with np.load(_development_file(row, source.parent), allow_pickle=False) as archive:
                    values = {key: np.asarray(archive[key], dtype=float) for key in archive.files}
                for start in ("AI", "Human"):
                    recorded = row["validation_" + start]["mean"]
                    if not np.isclose(values[start + "_value"].mean(), recorded, rtol=1e-6, atol=1e-5):
                        raise ValueError("Saved path objective does not match the training history")
                saved.append(values)
            cfg = data["config"]
            limits = last.get("plateau", {}).get("behavior_limits", DEFAULT_LIMITS)
            objective_limits = {"AI": cfg.get("plateau_start_range", .20), "Human": cfg.get("plateau_start_range", .20),
                                "Equal_start": cfg.get("plateau_mean_range", .15)}
            summary = summarize_window(saved, [r["transitions"] for r in rows], limits, objective_limits, ci_level)
            summary.insert(0, "scenario", scenario)
            summary.insert(1, "stage", stage)
            summary["window_complete"] = complete_window
            summary["validation_seed"] = data.get("validation_seed")
            summary["training_status"] = status["status"]
            all_rows.append(summary)
            status["diagnostic_status"] = "complete_window" if complete_window else "partial_window"
            status["first_window_transitions"] = int(rows[0]["transitions"])
            status["last_window_transitions"] = int(rows[-1]["transitions"])
            status["selected_checkpoint_precedes_window"] = bool(data.get("best_checkpoint_transitions", 0) < rows[0]["transitions"])
            status["largest_human_fraction_range"] = float(summary.loc[summary.metric == "human_fraction", "window_range"].max())
        except (OSError, ValueError, KeyError) as exc:
            status["diagnostic_status"] = "data_error"
            status["diagnostic_error"] = str(exc)
        statuses.append(status)
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    drift = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame(columns=["scenario", "initial_regime", "metric", "paired_difference", "window_range"])
    status_frame = pd.DataFrame(statuses)
    paths = dict(drift=reports / "development_drift.csv", status=reports / "development_drift_status.csv",
                 notes=reports / "development_drift_notes.md", metadata=reports / "development_drift_metadata.json")
    drift.to_csv(paths["drift"], index=False)
    status_frame.to_csv(paths["status"], index=False)
    notes = ["# Development drift diagnostics", "",
             f"This report uses the last {window_checks} new development checks from each configuration's latest available continuation stage. A partial window is labeled explicitly. Running jobs are snapshots, not completed results.", "",
             f"Paired differences are last minus first. Their {ci_level:.0%} intervals use variation across matched development path indices. For equal starts, AI-start and Human-start outcomes are averaged within each shared-noise path before computing the standard error; the two starts are not treated as independent.", "",
             "Human effort is pooled Human effort exposure divided by pooled Human time. Its change uses the difference of the two path influence functions for a paired delta-method interval. Paths with no Human time are not assigned an artificial zero conditional effort. Equal-start effort pools the two starts' exposures.", "",
             "The CSV also records the minimum, maximum and full range across the window, because a small endpoint change can conceal nonmonotonic drift. Human-fraction ranges are fractions: 0.02 means two percentage points. The recorded tolerance comparisons are diagnostic only; this report never changes a stopping decision.", "",
             "These development paths were repeatedly used for checkpoint selection and stopping. They are not held-out validation or final-test evidence. The intervals are descriptive conditional Monte Carlo diagnostics, without sequential-testing or selection corrections. Two overlapping passing windows are not independent confirmations. Passing a heuristic threshold, or an interval lying inside it, does not certify an optimal policy or eliminate training-seed and discretization uncertainty.", "",
             "The window concerns the latest trained policies. If selected_checkpoint_precedes_window is true, the policy chosen for final evaluation predates that window; do not attribute the window's behavioral stabilization directly to that selected checkpoint.", "",
             "Effects smaller than the stopping tolerances can remain sensitive to optimization even when the stopping rule passes. Interpret small comparative-statistic effects alongside the actual drift ranges, not just a binary plateau flag.", "", "## Configuration status", ""]
    for record in statuses:
        notes.append(f"- {record['scenario']}: {record['description']} ({record.get('stage', 'no stage')}; {record.get('window_checks', 0)}/{window_checks} new checks; {record.get('diagnostic_status', 'pending')}).")
    paths["notes"].write_text("\n".join(notes) + "\n", encoding="utf-8")
    metadata = dict(created_utc=datetime.now(timezone.utc).isoformat(), requested_window_checks=window_checks,
                    ci_level=ci_level, data_source="Saved development paths only; repeatedly used for selection/stopping",
                    first_last_difference="paired by common-random-number path index",
                    equal_start="pathwise average preserves cross-start covariance",
                    full_window_range="maximum minus minimum of saved check estimates",
                    new_check_rule="development_paths_file belongs to latest continuation stage",
                    selection_adjusted=False, sequential_testing_adjusted=False,
                    certified_optimality=False, extension_decision_made=False)
    paths["metadata"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {key: str(path) for key, path in paths.items()}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(build(args.root), indent=2))
