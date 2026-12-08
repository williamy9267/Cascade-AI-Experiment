"""Descriptive risk-state selection under different Human fixed costs.

Only saved, completed evaluation traces are read. Pooled microsteps and accepted
takeover events are descriptive samples, not independent observations for CIs.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent / "continuation_study"
SCENARIOS = (("human_cost_075", .75), ("baseline", 1.), ("human_cost_125", 1.25))


def _summary(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return dict(mean=np.nan, median=np.nan, p90=np.nan)
    return dict(mean=float(values.mean()), median=float(np.median(values)), p90=float(np.quantile(values, .9)))


def summarize_trace(trace, simulation_dt, base_intensity_total=.6, effort_cutoff=.999):
    """Pooled Human-period and event-weighted pre-takeover risk summaries."""
    I = np.asarray(trace["I"])
    effort = np.asarray(trace["e"], dtype=float)
    lam = np.asarray(trace["lambda_S"], dtype=float) + np.asarray(trace["lambda_A"], dtype=float)
    t = np.asarray(trace["t"], dtype=float)
    if I.ndim != 2 or effort.shape != I.shape or lam.shape != I.shape or len(t) != len(I):
        raise ValueError("Expected matching time-major I, e and lambda traces")
    if not (0 < effort_cutoff < 1) or simulation_dt <= 0 or base_intensity_total < 0:
        raise ValueError("Invalid effort cutoff, simulation step or baseline intensity")
    if any(not np.isfinite(values).all() for values in (I, effort, lam, t)):
        raise ValueError("Trace contains nonfinite values")
    if len(t) > 1 and not np.allclose(np.diff(t), simulation_dt, atol=2e-5, rtol=1e-4):
        raise ValueError("Trace time grid disagrees with simulation_dt")
    if np.any(effort < 0) or np.any(effort > 1):
        raise ValueError("Effective effort is outside [0,1]")
    n_steps, n_paths = I.shape
    human = I < .5
    eligible = effort < effort_cutoff
    infer_human = human & eligible
    H = np.full(I.shape, np.nan, dtype=float)
    np.divide(lam - base_intensity_total, 1 - effort, out=H, where=eligible)
    n_human = int(human.sum())
    n_infer_human = int(infer_human.sum())
    human_H = _summary(H[infer_human])
    all_H = _summary(H[eligible])
    human_effort = _summary(effort[human])
    out = dict(n_paths=n_paths, n_recorded_microsteps=n_steps, n_pooled_microsteps=I.size,
               simulation_dt=simulation_dt, n_human_microsteps=n_human,
               n_human_microsteps_included_for_H=n_infer_human,
               n_human_microsteps_excluded_for_H=n_human - n_infer_human,
               excluded_human_microstep_fraction=(n_human - n_infer_human) / n_human if n_human else np.nan,
               n_all_microsteps_included_for_H=int(eligible.sum()),
               excluded_all_microstep_fraction=float((~eligible).mean()),
               human_time_fraction=float(human.mean()), human_time_pct=float(100 * human.mean()),
               human_effort_conditional=human_effort["mean"],
               human_mean_unmitigated_H=human_H["mean"], human_median_unmitigated_H=human_H["median"],
               human_p90_unmitigated_H=human_H["p90"], all_period_mean_unmitigated_H=all_H["mean"],
               human_mean_effective_intensity=float(lam[human].mean()) if n_human else np.nan,
               minimum_inferred_H=float(H[eligible].min()) if eligible.any() else np.nan,
               n_inferred_H_below_negative_tolerance=int((H[eligible] < -1e-6).sum()))
    kinds = np.asarray(trace["event_kind"], dtype=int)
    paths = np.asarray(trace["event_path"], dtype=int)
    times = np.asarray(trace["event_time"], dtype=float)
    if not (kinds.ndim == 1 and kinds.shape == paths.shape == times.shape):
        raise ValueError("Sparse event arrays must have matching one-dimensional shapes")
    if np.any(paths < 0) or np.any(paths >= n_paths) or not np.isfinite(times).all():
        raise ValueError("Sparse event indices or timestamps are invalid")
    takeover = kinds == 2
    event_paths, event_times = paths[takeover], times[takeover]
    # event_time is the microstep endpoint where the simulator changes I.
    # Its preceding interval's midpoint avoids float32 endpoint ambiguity.
    indices = np.searchsorted(t, event_times - .5 * simulation_dt, side="right") - 1
    inside = (indices >= 0) & (indices < n_steps) & (event_times <= t[-1] + simulation_dt + 2e-5)
    indices, event_paths = indices[inside], event_paths[inside]
    pre_ai = I[indices, event_paths] > .5
    effort_ok = eligible[indices, event_paths]
    include = pre_ai & effort_ok
    takeover_H = _summary(H[indices[include], event_paths[include]])
    accepted = int(takeover.sum())
    included = int(include.sum())
    out.update(n_accepted_takeovers=accepted,
               n_takeovers_excluded_outside_trace=int((~inside).sum()),
               n_takeovers_excluded_non_AI_microstep=int((~pre_ai).sum()),
               n_takeovers_excluded_effort_cutoff=int((pre_ai & ~effort_ok).sum()),
               n_takeovers_included=included,
               excluded_takeover_fraction=(accepted - included) / accepted if accepted else np.nan,
               takeover_mean_pre_unmitigated_H=takeover_H["mean"],
               takeover_median_pre_unmitigated_H=takeover_H["median"],
               takeover_p90_pre_unmitigated_H=takeover_H["p90"])
    return out


def _plot(table, destination):
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    panels = (("human_time_pct", "Human time (%)"),
              ("human_effort_conditional", "Effort during Human operation"),
              ("human_mean_unmitigated_H", "Mean unmitigated excitation\nduring Human operation"))
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.2), layout="constrained")
        for ax, (metric, label) in zip(axes, panels):
            for start, color in (("AI", "#276baa"), ("Human", "#c86b2b")):
                rows = table[table.initial_regime == start].sort_values("human_cost_multiplier")
                ax.plot(rows.human_cost_multiplier, rows[metric], marker="o", lw=2,
                        color=color, label=f"{start} start")
            ax.set_xticks((.75, 1., 1.25))
            ax.set_xlabel("Human fixed-cost multiplier")
            ax.set_ylabel(label)
            ax.grid(alpha=.2)
        axes[0].legend(frameon=False)
        fig.suptitle("Human oversight and observed risk exposure across fixed operating costs\nDescriptive pooled microstep estimates; no independence-based confidence intervals", fontsize=11)
        fig.savefig(destination, dpi=160, bbox_inches="tight")
        plt.close(fig)


def build(root=ROOT, base_intensity_total=.6, effort_cutoff=.999, make_figure=True):
    """Analyze the three completed fixed-Human-cost evaluations, then save results."""
    root = Path(root)
    rows, sources = [], []
    for scenario, multiplier in SCENARIOS:
        folder = root / "runs" / scenario / "evaluation"
        receipt = json.loads((folder / "receipt.json").read_text(encoding="utf-8-sig"))
        if receipt.get("status") != "complete":
            raise ValueError(f"Evaluation is not complete: {scenario}")
        simulation_dt = float(receipt.get("simulation_dt", .01))
        for start in ("AI", "Human"):
            source = folder / f"{start}_trace.npz"
            needed = ("I", "e", "lambda_S", "lambda_A", "t", "event_kind", "event_path", "event_time")
            with np.load(source, allow_pickle=False) as archive:
                trace = {key: archive[key] for key in needed}
            summary = summarize_trace(trace, simulation_dt, base_intensity_total, effort_cutoff)
            if summary["n_paths"] != receipt["paths_per_start"]:
                raise ValueError(f"Trace path count disagrees with receipt: {scenario}/{start}")
            with np.load(folder / f"{start}.npz", allow_pickle=False) as stats:
                if "takeovers" in stats and not np.isclose(float(stats["takeovers"].sum()), summary["n_accepted_takeovers"]):
                    raise ValueError("Sparse takeover count does not match evaluation statistics")
            rows.append(dict(scenario=scenario, initial_regime=start, human_cost_multiplier=multiplier, **summary))
            sources.append(dict(scenario=scenario, initial_regime=start, trace=str(source),
                                checkpoint_sha256=receipt.get("checkpoint_sha256"),
                                common_evaluation_seed=receipt.get("common_evaluation_seed")))
    table = pd.DataFrame(rows)
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    paths = dict(csv=reports / "oversight_risk_selection.csv",
                 metadata=reports / "oversight_risk_selection_metadata.json")
    table.to_csv(paths["csv"], index=False)
    metadata = dict(created_utc=datetime.now(timezone.utc).isoformat(),
                    purpose="Descriptive risk-state exposure associated with Human operation and accepted takeovers under three fixed Human-cost coefficients",
                    formula="H_S + H_A = (lambda_S + lambda_A - mu_S - mu_A)/(1 - e)",
                    baseline_intensity_total=base_intensity_total, baseline_intensity_effort_independent=True,
                    effective_effort_cutoff=effort_cutoff, inferred_H_negative_tolerance=-1e-6,
                    Human_microstep_rule="I < 0.5; exclude e >= cutoff only when inferring H",
                    Human_weighting="Pool all eligible Human microsteps across all paths; constant dt makes this exposure-time weighting, not equal weighting of paths or episodes",
                    effort_weighting="Mean effective effort across every Human microstep, including any excluded from H inference",
                    all_period_weighting="Pool eligible microsteps in both regimes across all paths",
                    takeover_rule="Accepted sparse event_kind == 2; event_time is effective microstep endpoint; inspect frozen coefficients at the preceding interval midpoint",
                    takeover_weighting="Each accepted takeover is one event-weighted observation; multiple takeover events on a path receive separate weight",
                    takeover_exclusions="Events outside trace, events whose microstep begins outside AI (possible with multiple within-step switches), and e >= cutoff; counts and excluded fractions are reported",
                    numerical_precision="Input traces are float32. Small negative inferred H near zero can arise from rounding; values are not clipped. n_inferred_H_below_negative_tolerance flags values below -0.000001",
                    uncertainty="No confidence intervals; microsteps and events on the same path are dependent",
                    interpretation="Associations are consistent with risk-state selection, but do not establish causality or an optimal takeover threshold; policy/time/state composition and incident history change together",
                    sources=sources)
    paths["metadata"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if make_figure:
        paths["figure"] = reports / "oversight_risk_selection.png"
        _plot(table, paths["figure"])
    return {key: str(path) for key, path in paths.items()}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps(build(args.root), indent=2))
