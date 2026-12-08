"""Publication exports from immutable completed comparative-statics results.

This module performs no training and never writes to the source study. Run from
any directory with the torch-gpu Python environment, or call build() in the
companion notebook. All outputs remain beside this file.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
SOURCE = REPOSITORY / "detailed_analysis" / "continuation_study" / "reports"
ORDER = ["baseline", "excitation_050", "excitation_150", "timescale_050", "timescale_200",
         "human_cost_075", "human_cost_125", "switch_fee_050", "switch_fee_200",
         "cross_exc050_cost075", "cross_exc050_cost125", "cross_exc150_cost075", "cross_exc150_cost125"]
LABELS = ["Baseline", "Excitation 0.5", "Excitation 1.5", "Timescale 0.5", "Timescale 2",
          "Human cost 0.75", "Human cost 1.25", "Switch fee 0.5", "Switch fee 2",
          "A 0.5; cost 0.75", "A 0.5; cost 1.25", "A 1.5; cost 0.75", "A 1.5; cost 1.25"]
SHORT = ["Base", "A .5", "A 1.5", "tau .5", "tau 2", "cost .75", "cost 1.25",
         "fee .5", "fee 2", "A .5 / .75", "A .5 / 1.25", "A 1.5 / .75", "A 1.5 / 1.25"]
NAME = dict(zip(ORDER, LABELS))
METRICS = ["human_time_pct", "human_effort", "switches", "total_incidents", "burst_probability", "terminal_quality", "objective"]
DISPLAY = {"human_time_pct": "Human time (%)", "human_effort": "Conditional effort", "switches": "Switches / path",
           "total_incidents": "Incidents / path", "burst_probability": "Burst probability (%)",
           "terminal_quality": "Terminal quality", "objective": "Objective", "volatility": "Mean path volatility"}
FACTORS = {
    "excitation": ([.5, 1, 1.5], ["excitation_050", "baseline", "excitation_150"], "Excitation multiplier"),
    "timescale": ([.5, 1, 2], ["timescale_050", "baseline", "timescale_200"], "Timescale multiplier"),
    "human_cost": ([.75, 1, 1.25], ["human_cost_075", "baseline", "human_cost_125"], "Human-cost multiplier"),
    "switch_fee": ([.5, 1, 2], ["switch_fee_050", "baseline", "switch_fee_200"], "Switch-fee multiplier"),
}
COLORS = {"AI": "#0072B2", "Human": "#D55E00"}
MARKERS = {"AI": "o", "Human": "s"}
STYLE = {"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8,
         "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
         "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
         "axes.linewidth": .6, "lines.linewidth": 1.1, "pdf.fonttype": 42,
         "savefig.dpi": 300, "figure.dpi": 130, "axes.axisbelow": True}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _scale(metric):
    return 100.0 if metric == "burst_probability" else 1.0


def _save(fig, stem, out):
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"{stem}.{suffix}", facecolor="white")
    plt.close(fig)


def _legend(fig, y=1.0):
    handles = [Line2D([], [], color=COLORS[s], marker=MARKERS[s], markersize=3.5,
                      label=f"{s} start") for s in COLORS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, y),
               ncol=2, frameon=False, columnspacing=2)


def _clean(ax):
    ax.grid(axis="y", color="#d8dce2", linewidth=.5)
    ax.tick_params(length=2.5, width=.6)


def _fmt(metric, value):
    if metric in ("human_time_pct", "burst_probability"):
        return f"{value * _scale(metric):.1f}"
    return f"{value:.3f}" if metric == "human_effort" else f"{value:.2f}"


def _main_table(metrics, out):
    ordered = pd.concat([metrics.loc[metrics.initial_regime.eq(s)].set_index("scenario").loc[ORDER].reset_index()
                         for s in ("AI", "Human")], ignore_index=True)
    ordered = ordered[["scenario", "initial_regime", "excitation", "timescale", "human_cost", "switch_fee"] + METRICS]
    ordered.insert(1, "configuration", ordered.scenario.map(NAME))
    ordered.to_csv(out / "main_table.csv", index=False, float_format="%.17g")

    fig, axes = plt.subplots(2, 1, figsize=(7, 6.5))
    fig.subplots_adjust(left=.035, right=.98, top=.947, bottom=.035, hspace=.06)
    fig.suptitle("Supervision and project outcomes across model configurations", y=.982, fontsize=10)
    headers = ["Configuration", "Human\ntime (%)", "Effort\n(Human)", "Switches", "Incidents", "Burst\n(%)", "Terminal\nquality", "Objective"]
    col_x = [.008, .327, .429, .527, .628, .722, .831, .974]
    boundaries = {0, 2, 4, 6, 8}
    for ax, start, panel in zip(axes, ("AI", "Human"), ("A", "B")):
        ax.set_xlim(0, 1); ax.set_ylim(.1, 1); ax.axis("off")
        ax.text(.005, .977, f"Panel {panel}. {start} initial regime", fontweight="bold", va="top", fontsize=8.6)
        for j, (x, label) in enumerate(zip(col_x, headers)):
            ax.text(x, .89, label, va="center", ha="left" if j == 0 else "right", fontsize=7.4, fontweight="bold")
        ax.hlines(.842, 0, .99, color="#303844", linewidth=.7)
        row_y = .806
        frame = ordered.loc[ordered.initial_regime.eq(start)].set_index("scenario")
        for idx, scenario in enumerate(ORDER):
            if idx == 0:
                ax.axhspan(row_y-.023, row_y+.027, color="#e7edf3", zorder=0)
            values = [NAME[scenario]] + [_fmt(m, frame.loc[scenario, m]) for m in METRICS]
            for j, (x, val) in enumerate(zip(col_x, values)):
                ax.text(x, row_y, val, ha="left" if j == 0 else "right", va="center", fontsize=7.7,
                        fontweight="bold" if scenario == "baseline" else "normal")
            row_y -= .0525
            if idx in boundaries:
                ax.hlines(row_y+.024, 0, .99, color="#d0d6dd", linewidth=.4)
                row_y -= .005
        ax.hlines(row_y+.024, 0, .99, color="#303844", linewidth=.7)
    _save(fig, "main_table", out)

    lines = [r"% Requires \usepackage{booktabs}. Point estimates; appendix_intervals.tex contains 90% intervals.",
             r"\begin{table*}[t]", r"\centering", r"\caption{Supervision and project outcomes across model configurations.}",
             r"\label{tab:comparative-statics}", r"\begingroup\fontsize{8}{10}\selectfont",
             r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r"Configuration & \shortstack{Human\\time (\%)} & \shortstack{Effort\\(Human)} & Switches & Incidents & \shortstack{Burst\\(\%)} & \shortstack{Terminal\\quality} & Objective \\"]
    for start, panel in zip(("AI", "Human"), ("A", "B")):
        lines += [r"\midrule", rf"\multicolumn{{8}}{{l}}{{\textit{{Panel {panel}. {start} initial regime}}}}" + r" \\", r"\addlinespace[2pt]"]
        for idx, row in enumerate(ordered.loc[ordered.initial_regime.eq(start)].to_dict("records")):
            vals = [row["configuration"]] + [_fmt(m, row[m]) for m in METRICS]
            if row["scenario"] == "baseline":
                vals = [rf"\textbf{{{v}}}" for v in vals]
            lines.append(" & ".join(vals) + r" \\")
            if idx in boundaries: lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}", r"\endgroup", r"\par\smallskip",
              r"\begin{minipage}{0.98\textwidth}\footnotesize",
              r"Notes: One fitted policy per configuration; 4,096 evaluation paths per initial regime. Entries are path means, except effort, which is total Human effort divided by total Human time. Burst denotes at least three combined state and action incidents in a sliding window of one time unit. The horizon is eight. Unlisted parameters retain baseline values; crossed rows vary excitation $A$ and Human fixed cost. Cost changes alter the objective's valuation; objective levels do not rank policies under a common objective. Conditional 90\% Monte Carlo intervals are reported in the appendix.",
              r"\end{minipage}", r"\end{table*}"]
    (out / "main_table.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return ordered


def _intervals(ci, out):
    frame = ci[ci.metric.isin(METRICS)].copy()
    frame["configuration"] = frame.scenario.map(NAME)
    frame["metric_label"] = frame.metric.map(DISPLAY)
    for column in ("mean", "se", "lower", "upper"):
        frame[column] *= frame.metric.map(_scale)
    frame["scenario_order"] = frame.scenario.map(dict(zip(ORDER, range(13))))
    frame["metric_order"] = frame.metric.map(dict(zip(METRICS, range(7))))
    frame = frame.sort_values(["initial_regime", "scenario_order", "metric_order"]).drop(columns=["scenario_order", "metric_order"])
    frame.to_csv(out / "appendix_intervals.csv", index=False, float_format="%.17g")
    lines = [r"% Requires \usepackage{booktabs,longtable}. Percent metrics are expressed in percent units.",
             r"\begingroup\small", r"\begin{longtable}{llrrr}",
             r"\caption{Conditional 90\% evaluation-path Monte Carlo intervals.}\label{tab:comparative-intervals}\\",
             r"\toprule Metric & Initial regime & Mean & Lower & Upper \\", r"\midrule\endfirsthead",
             r"\toprule Metric & Initial regime & Mean & Lower & Upper \\", r"\midrule\endhead",
             r"\bottomrule\endfoot"]
    for scenario in ORDER:
        lines.append(rf"\multicolumn{{5}}{{l}}{{\textbf{{{NAME[scenario]}}}}} \\")
        for row in frame[frame.scenario.eq(scenario)].itertuples():
            label = row.metric_label.replace("%", r"\%")
            lines.append(f"{label} & {row.initial_regime} & {row.mean:.3f} & {row.lower:.3f} & {row.upper:.3f}" + r" \\")
        lines.append(r"\addlinespace")
    lines += [r"\end{longtable}", r"\endgroup"]
    (out / "appendix_intervals.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")


def _responses(ci, metrics, stem, out):
    nr = len(metrics)
    fig, axes = plt.subplots(nr, 4, figsize=(7, 1.7*nr+.5), squeeze=False, sharey="row")
    fig.subplots_adjust(left=.086, right=.985, bottom=.095 if nr == 3 else .125, top=.91 if nr == 3 else .855, wspace=.19, hspace=.36)
    for col, (factor, (values, scenarios, title)) in enumerate(FACTORS.items()):
        for row, metric in enumerate(metrics):
            ax = axes[row, col]
            for start in COLORS:
                d = ci[ci.initial_regime.eq(start) & ci.metric.eq(metric)].set_index("scenario").loc[scenarios]
                y, lo, hi = [d[k].to_numpy()*_scale(metric) for k in ("mean", "lower", "upper")]
                ax.errorbar(values, y, yerr=np.maximum(0, np.array([y-lo, hi-y])), color=COLORS[start],
                            marker=MARKERS[start], markersize=3.5, capsize=2, elinewidth=.8)
            ax.axvline(1, color="#7d8794", ls=":", lw=.6)
            ax.set_xticks(values, [f"{v:g}" for v in values])
            if row == 0: ax.set_title(title, pad=8)
            if col == 0: ax.set_ylabel(DISPLAY[metric])
            if row == nr-1: ax.set_xlabel("Multiplier")
            if metric == "human_time_pct": ax.set_ylim(-3, 103)
            _clean(ax)
    _legend(fig, 1.002)
    _save(fig, stem, out)


def _robustness(frame, metrics, stem, out):
    fig, axes = plt.subplots(len(metrics), 2, figsize=(7, 1.85*len(metrics)+.5), squeeze=False)
    fig.subplots_adjust(left=.12, right=.98, top=.90, bottom=.10, wspace=.32, hspace=.35)
    for col, factor in enumerate(("excitation", "human_cost")):
        for row, metric in enumerate(metrics):
            ax = axes[row, col]
            d = frame[frame.factor.eq(factor) & frame.metric.eq(metric)]
            for start in COLORS:
                a = d[d.initial_regime.eq(start)].sort_values("other_factor_multiplier")
                y, lo, hi = [a[k].to_numpy()*_scale(metric) for k in ("mean", "lower", "upper")]
                xs = a.other_factor_multiplier.to_numpy()
                ax.errorbar(xs, y, yerr=np.maximum(0, np.array([y-lo, hi-y])), color=COLORS[start],
                            marker=MARKERS[start], markersize=4, capsize=2, elinewidth=.8)
            ax.axhline(0, color="#4a515c", lw=.65, ls="--")
            vals = sorted(d.other_factor_multiplier.unique())
            ax.set_xticks(vals, [f"{v:g}" for v in vals])
            label = DISPLAY[metric].replace(" (%)", " (pp)")
            ax.set_ylabel("Change in " + label.lower())
            if row == 0:
                ax.set_title("Excitation: 1.5 minus 0.5" if factor == "excitation" else "Human cost: 1.25 minus 0.75", pad=8)
            if row == len(metrics)-1:
                ax.set_xlabel("Human-cost multiplier" if factor == "excitation" else "Excitation multiplier")
            _clean(ax)
    _legend(fig, .999)
    _save(fig, stem, out)


def _decomposition(frame, out):
    groups = {
        "Project benefits": ["running_benefit", "terminal_benefit"],
        "Human operating": ["human_fixed", "human_action_cost", "human_effort_cost"],
        "AI operating": ["ai_fixed", "ai_action_cost"],
        "Switching": ["rate_cost", "switch_cost"],
        "Volatility penalty": ["qv_diff_penalty", "qv_jump_penalty"],
    }
    colors = ["#009E73", "#0072B2", "#56B4E9", "#E69F00", "#CC79A7"]
    fig, axes = plt.subplots(2, 1, figsize=(7, 5.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=.09, right=.985, top=.875, bottom=.205, hspace=.27)
    for ax, start in zip(axes, COLORS):
        d = frame[frame.initial_regime.eq(start)].pivot(index="scenario", columns="component", values="mean").loc[ORDER]
        pos, neg = np.zeros(13), np.zeros(13)
        for (label, columns), color in zip(groups.items(), colors):
            vals = d[columns].sum(axis=1).to_numpy()
            bottom = np.where(vals >= 0, pos, neg)
            ax.bar(range(13), vals, bottom=bottom, color=color, label=label, width=.72)
            pos += np.maximum(0, vals); neg += np.minimum(0, vals)
        ax.plot(range(13), d.sum(axis=1), "ko", ms=2.6, label="Objective")
        ax.axhline(0, color="#3b434b", lw=.7)
        for x in (.5,2.5,4.5,6.5,8.5): ax.axvline(x, color="#bac1ca", lw=.4)
        ax.set_title(f"{start} initial regime", loc="left", pad=5)
        ax.set_ylabel("Signed objective contribution")
        ax.set_xticks(range(13), SHORT, rotation=55, ha="right")
        _clean(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(.53,.99), ncol=3, frameon=False)
    _save(fig, "appendix_reward_decomposition", out)


def _events(frame, out):
    metrics = ["human_pct", "human_effort", "takeover_intensity", "risk_intensity", "project_quality"]
    labels = ["Human time (%)", "Effort during Human time", "Takeover rate during AI time", "Total incident intensity", "Project quality"]
    anchors = ["incident", "cluster_onset", "takeover"]
    fig, axes = plt.subplots(5, 3, figsize=(7, 8.4), sharex=True, sharey="row")
    fig.subplots_adjust(left=.105, right=.98, bottom=.065, top=.932, wspace=.18, hspace=.35)
    frame = frame[frame.scenario.eq("baseline")]
    for col, anchor in enumerate(anchors):
        for row, (metric, label) in enumerate(zip(metrics, labels)):
            ax = axes[row,col]
            for start in COLORS:
                d = frame[frame.anchor.eq(anchor) & frame.metric.eq(metric) & frame.initial_regime.eq(start)].sort_values("lag")
                ax.plot(d.lag, d["mean"], color=COLORS[start])
                ax.fill_between(d.lag.to_numpy(), d.lower.to_numpy(), d.upper.to_numpy(), color=COLORS[start], alpha=.16, linewidth=0)
            ax.axvline(0, color="#646e7a", lw=.65, ls="--")
            if row == 0: ax.set_title({"incident":"Incident", "cluster_onset":"Cluster onset", "takeover":"Takeover"}[anchor], pad=8)
            if col == 0: ax.set_ylabel(label)
            if row == 4: ax.set_xlabel("Time relative to event")
            ax.set_xticks([-1,0,1]); _clean(ax)
    _legend(fig,.997)
    _save(fig, "appendix_baseline_event_alignment", out)


def _risk_selection(frame, out):
    cols = ["human_time_pct", "human_effort_conditional", "human_mean_unmitigated_H"]
    labels = ["Human time (%)", "Effort during Human time", "Mean unmitigated excitation\nduring Human time"]
    fig, axes = plt.subplots(1, 3, figsize=(7,2.65))
    fig.subplots_adjust(left=.075, right=.98, bottom=.205, top=.80, wspace=.43)
    for ax, column, label in zip(axes,cols,labels):
        for start in COLORS:
            d=frame[frame.initial_regime.eq(start)].sort_values("human_cost_multiplier")
            ax.plot(d.human_cost_multiplier, d[column], color=COLORS[start], marker=MARKERS[start], ms=3.5)
        ax.set_ylabel(label); ax.set_xlabel("Human-cost multiplier"); ax.set_xticks([.75,1,1.25]); _clean(ax)
    _legend(fig,1.003)
    _save(fig, "appendix_risk_selection",out)


COMMON = ("One fitted policy per configuration (one training seed); 4,096 held-out evaluation paths per initial regime. "
          "Error bars are pointwise 90% Monte Carlo intervals conditional on the fitted policies, not uncertainty across training seeds. "
          "Intervals are not adjusted for multiple comparisons. Blue circles: AI start; orange squares: Human start. "
          "The horizon is 8; simulation and decision steps are 0.02 and 0.1.")

CAPTIONS = {
    "main_table": "Table 1. Supervision and project outcomes across model configurations. "
    "Point estimates are shown in separate AI-start and Human-start panels; baseline rows are highlighted. "
    "All unlisted multipliers equal one; A denotes excitation strength and cost denotes Human fixed operating cost. "
    "Human time is the fraction of the project horizon under Human control. Conditional effort is pooled Human effort divided by pooled Human time. "
    "Switches and incidents are counts per path; incidents combine state and action channels. A burst is at least three combined incidents in any closed sliding window of one time unit. "
    "Terminal quality is the final project state, not its terminal utility. The objective includes project benefits, operating and switching costs, and volatility penalties. "
    "One policy per configuration is evaluated on 4,096 paths per initial regime; conditional 90% intervals are supplied in the appendix. "
    "Cost changes alter the objective's valuation, so objective levels across cost settings do not establish a universal ranking of policies.",
    "appendix_oversight_responses": "Figure A1. Supervision responses to one-factor changes. "
    "Each column changes only the displayed factor; the dotted vertical line denotes the baseline. "
    "Human conditional effort is a pooled ratio, not the average of path-specific ratios. " + COMMON,
    "appendix_physical_responses": "Figure A2. Incident and project outcomes under separately retrained supervision policies. "
    "Burst probability counts paths with at least three combined state and action incidents in a sliding one-unit window. "
    "Excitation effects include the response of the retrained policy; they are not the direct effect of risk holding the policy fixed. "
    "Timescale normalization preserves infinite-horizon kernel mass, not the mass realized before time 8. " + COMMON,
    "appendix_economic_responses": "Figure A3. Objective and mean path volatility across one-factor configurations. "
    "Path volatility is sqrt([X]_T/T), averaged across paths; [X]_T is quadratic variation from diffusion and incident jumps. It is not mean quadratic variation. Higher objective is preferred within a fixed valuation, "
    "but changed cost coefficients mean raw objective levels do not rank policies under a common objective. " + COMMON,
    "appendix_robustness_controls": "Figure A4. Endpoint changes in supervision across crossed risk and cost settings. "
    "Left: excitation 1.5 minus 0.5 at each Human-cost multiplier. Right: Human cost 1.25 minus 0.75 at each excitation multiplier. "
    "The middle point uses the one-factor study; outer points use the four crossed configurations. "
    "Error bars use paired common-random-number path contrasts (and paired influence functions for conditional effort). "
    "Connecting lines guide the eye and do not establish monotonicity between sampled settings. " + COMMON,
    "appendix_robustness_outcomes": "Figure A5. Endpoint changes in incident burden and quality across crossed risk and cost settings. "
    "Axes and paired contrasts follow Figure A4; pp denotes percentage points. "
    "The expensive-supervision, AI-start excitation contrast in burst probability is unresolved at this Monte Carlo precision. " + COMMON,
    "appendix_reward_decomposition": "Figure A6. Mean signed objective contributions for all configurations. "
    "Benefits are positive; costs and volatility penalties are negative; black dots show the reconstructed objective. "
    "Human and AI operating terms include their relevant fixed and action costs, with effort costs in the Human term. "
    "Switching combines the per-switch fee and the unchanged quadratic switching-rate penalty. "
    "A / cost labels identify crossed excitation and Human-cost multipliers. Each panel uses 4,096 paths conditional on one fitted policy. "
    "This mean decomposition is descriptive; component intervals are in appendix_decomposition.csv. "
    "Different cost coefficients change the valuation and do not imply a universal ranking.",
    "appendix_baseline_event_alignment": "Figure A7. Baseline supervision and project state around incidents, cluster onsets and takeovers. "
    "An incident is either channel; a cluster onset is the first incident of a forward one-unit window containing at least three incidents, "
    "so cluster identification is retrospective. Only complete [-1, 1] windows are used, with anchors at least two units apart within each path. "
    "Windows are averaged within paths, then eligible paths receive equal weight. Conditional Human effort and the AI-only takeover rate use "
    "the corresponding exposure denominators. Shading is pointwise 90% path-based Monte Carlo uncertainty conditional on the baseline policy. "
    "These selected event-aligned patterns describe policy behavior and do not estimate causal intervention effects. Blue: AI start; orange: Human start. "
    "Values are sampled from left-constant simulation microsteps onto a 0.05-unit lag grid.",
    "appendix_risk_selection": "Figure A8. Human-cost changes and the risk of periods selected for supervision at baseline excitation. "
    "Human time and effort are pooled across recorded microsteps. Unmitigated excitation is reconstructed as "
    "H=(lambda_S+lambda_A-0.6)/(1-e) during Human operation; steps with e>=0.999 would be excluded (none are excluded here). "
    "The right panel is a Human-time-weighted descriptive mean, not a path-independent collection of observations; no confidence intervals are implied. "
    "Higher fixed cost is associated with less Human time and higher excitation during the selected Human periods. This does not identify a causal threshold. "
    "Blue circles: AI start; orange squares: Human start. Each curve uses 4,096 paths per setting; counts and exclusions are in appendix_risk_selection.csv.",
}

INTERPRETATION = """The comparative statics describe selected policies from training runs that passed empirical stabilization checks under the stated training procedure; the scientific contribution is the model and its supervision implications, not an improvement to PPO. Optimization and initialization sensitivity remain material: a separate frozen-policy comparison finds that the original baseline policy attains a higher objective on both numerical grids. A development plateau is therefore not an optimality certificate.

At baseline costs, increasing excitation from 0.5 to 1.5 raises Human time from 1.40% to 74.23% for AI starts and from 7.79% to 95.57% for Human starts. Endpoint incident counts fall and terminal quality rises under the retrained policies. This is consistent with a strong compensating supervision response; it does not make excitation itself protective. The qualitative endpoint pattern persists at both crossed Human-cost levels.

Increasing the decay timescale from 0.5 to 2 reduces Human involvement, raises incidents and lowers terminal quality. Conditional effort rises during the remaining Human periods. The objective improves because combined operating and switching-cost savings outweigh lower project benefits and larger volatility penalties. Normalization preserves infinite-horizon excitation mass, not within-project exposure.

Raising Human fixed cost from 0.75 to 1.25 reduces Human time and aggregate effort exposure, increases endpoint incident and burst measures, and reduces endpoint quality. These endpoint patterns persist at both crossed excitation levels. At baseline excitation, the remaining Human periods receive more effort and have higher unmitigated excitation; this is descriptive evidence of risk selection. Conditional effort is not uniformly increasing in cost: it falls at low excitation and barely changes at high excitation for Human starts.

Increasing the switch fee reduces switches and strengthens persistence in the initial regime. Human time therefore falls slightly for AI starts and rises for Human starts. The physical effects differ by initial condition; a universal direction should not be assigned.

Several qualifications matter. Expensive supervision with an AI start has an unresolved high-minus-low excitation burst difference of +0.20 percentage points (90% paired interval [-0.83, +1.22]). Response curves are not uniformly monotonic: at expensive supervision, AI-start incidents across excitation 0.5/1/1.5 are 5.666/6.160/5.483; at high excitation, Human-start quality across cost 0.75/1/1.25 is 1.896/1.779/1.823. Rare Human operation in the low-excitation/high-cost case makes conditional effort sensitive to checkpoint selection: the selected and final development policies differ by about 0.037, beyond the plotted evaluation Monte Carlo uncertainty.

The final policies improve the held-out objective relative to the shorter pilot in every configuration and initial regime, with paired gains ranging from +0.397 [0.360, 0.434] to +8.724 [8.403, 9.045]. These improvements hold each configuration's cost coefficients fixed. Additional optimization changed several pilot conclusions, reinforcing the need to distinguish optimization error from model implications.
"""


def build(source=SOURCE, output=HERE):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output != HERE:
        raise ValueError("Publication exports are restricted to paper_reports/comparative_statics.")
    names = ["metrics.csv", "metrics_with_ci.csv", "robustness.csv", "decomposition.csv", "event_aligned.csv",
             "oversight_risk_selection.csv", "report_metadata.json", "convergence_summary.csv", "reviewed_interpretation.md",
             "selection_sensitivity.csv", "paired_objective_improvement.csv"]
    before = {n:_sha(source/n) for n in names}
    data = {n:pd.read_csv(source/n) for n in names if n.endswith(".csv")}
    meta = json.loads((source/"report_metadata.json").read_text(encoding="utf-8"))
    metrics, ci = data["metrics.csv"], data["metrics_with_ci.csv"]
    if set(metrics.scenario) != set(ORDER) or len(metrics) != 26 or metrics.duplicated(["scenario", "initial_regime"]).any():
        raise ValueError("Expected exactly thirteen configurations by two initial regimes.")
    if set(ci.n) != {4096} or not data["convergence_summary.csv"].stabilized.all():
        raise ValueError("Expected completed final evaluations and all thirteen stabilization receipts.")
    if meta["training_seeds_per_configuration"] != 1 or meta["ci_level"] != .9:
        raise ValueError("Caption protocol does not match the source study.")
    if meta["study_protocol"]["simulation_dt"] != .02 or meta["study_protocol"]["decision_dt"] != .1:
        raise ValueError("Source numerical grid differs from this report's declared protocol.")
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        table = _main_table(metrics, output)
        _intervals(ci, output)
        _responses(ci, ["human_time_pct", "human_effort", "switches"], "appendix_oversight_responses", output)
        _responses(ci, ["total_incidents", "burst_probability", "terminal_quality"], "appendix_physical_responses", output)
        _responses(ci, ["objective", "volatility"], "appendix_economic_responses", output)
        _robustness(data["robustness.csv"], ["human_time_pct", "human_effort", "switches"], "appendix_robustness_controls", output)
        _robustness(data["robustness.csv"], ["total_incidents", "burst_probability", "terminal_quality"], "appendix_robustness_outcomes", output)
        _decomposition(data["decomposition.csv"], output)
        _events(data["event_aligned.csv"], output)
        _risk_selection(data["oversight_risk_selection.csv"], output)
    for old, new in [("robustness.csv","appendix_paired_contrasts.csv"), ("decomposition.csv","appendix_decomposition.csv"),
                     ("oversight_risk_selection.csv","appendix_risk_selection.csv"), ("convergence_summary.csv","appendix_training.csv"),
                     ("selection_sensitivity.csv","appendix_selection_sensitivity.csv"),
                     ("paired_objective_improvement.csv","appendix_pilot_improvement.csv")]:
        data[old].to_csv(output/new, index=False, float_format="%.17g")
    data["event_aligned.csv"].loc[lambda d:d.scenario.eq("baseline")].to_csv(output/"appendix_baseline_event_alignment.csv",index=False,float_format="%.17g")
    (output/"captions.json").write_text(json.dumps(CAPTIONS,indent=2)+"\n",encoding="utf-8")
    (output/"captions.md").write_text("# Copy-ready table and figure captions\n\n"+"\n\n".join(CAPTIONS.values())+"\n",encoding="utf-8")
    (output/"interpretation.md").write_text(INTERPRETATION,encoding="utf-8")
    after = {n:_sha(source/n) for n in names}
    if before != after:
        raise RuntimeError("Source reports changed during generation; re-run once the source is stable.")
    artifacts = {stem:{"png":str(output/f"{stem}.png"),"pdf":str(output/f"{stem}.pdf")} for stem in CAPTIONS}
    manifest = {"source":str(source),"source_sha256":before,"protocol":meta,"read_only_source_verified":True,
                "main_table_rows":len(table),"full_interval_rows":len(ci[ci.metric.isin(METRICS)]),
                "pdf_count":len(artifacts),"artifacts":artifacts,
                "external_appendix_references": {
                    str(REPOSITORY / "paper_reports" / "protocol_comparison" / name):
                        _sha(REPOSITORY / "paper_reports" / "protocol_comparison" / name)
                    for name in ("baseline_grid_diagnostic.pdf", "baseline_grid_diagnostic.png", "compact_table.csv", "compact_table.tex", "interpretation.md")
                }}
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    return manifest


if __name__ == "__main__":
    result = build()
    print(json.dumps({"output":str(HERE),"pdf_count":result["pdf_count"],"source_unchanged":result["read_only_source_verified"]},indent=2))
