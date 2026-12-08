"""Scientific summaries for the one-training-seed oversight study.

Intervals measure held-out path Monte Carlo uncertainty conditional on the
selected fitted policy. They do not measure uncertainty across training seeds.
Exact recorded event times define bursts; event-aligned patterns are descriptive.
"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
FACTORS = {
    "excitation": "Excitation multiplier",
    "timescale": "Kernel timescale τ",
    "human_cost": "Human fixed-cost multiplier",
    "switch_fee": "Per-switch fee multiplier",
}
LABELS = {
    "human_time_pct": "Human time (%)", "ai_time_pct": "AI time (%)",
    "human_effort": "Effort during Human time", "effort_exposure": "Human effort / horizon",
    "switches": "Switches / path", "state_incidents": "State incidents / path",
    "action_incidents": "Action incidents / path", "total_incidents": "All incidents / path",
    "burst_probability": "Burst probability", "terminal_quality": "Terminal project quality X(T)",
    "objective": "Objective", "volatility": "Path volatility",
}
RESPONSE_METRICS = ["human_time_pct", "human_effort", "switches", "total_incidents",
                    "burst_probability", "terminal_quality"]


def _as_arrays(mapping):
    return {k: np.asarray(v) for k, v in mapping.items()}


def burst_probability_flags(event_time, event_path=None, n_paths=None, window=1.0, threshold=3):
    """Flag paths with >=threshold incidents in a closed sliding time window.

    Inputs contain incident events only (state and action together). Duplicated
    timestamps are distinct incidents. Paths without any event remain false.
    A list of per-path timestamp vectors is accepted for small diagnostic use.
    """
    if window <= 0 or int(threshold) != threshold or threshold < 1:
        raise ValueError("window must be positive; threshold must be a positive integer")
    if event_path is None:
        groups = [np.asarray(x, dtype=float) for x in event_time]
        n_paths = len(groups) if n_paths is None else int(n_paths)
    else:
        times = np.asarray(event_time, dtype=float)
        paths = np.asarray(event_path, dtype=int)
        if times.ndim != 1 or times.shape != paths.shape:
            raise ValueError("event_time and event_path must be matching 1-D arrays")
        n_paths = int(n_paths if n_paths is not None else (paths.max() + 1 if len(paths) else 0))
        if np.any(paths < 0) or np.any(paths >= n_paths):
            raise ValueError("event_path is outside n_paths")
        order = np.argsort(paths, kind="stable")
        cuts = np.searchsorted(paths[order], np.arange(n_paths + 1))
        groups = [times[order[cuts[i]:cuts[i + 1]]] for i in range(n_paths)]
    result = np.zeros(n_paths, dtype=bool)
    for i, timestamps in enumerate(groups):
        t = np.sort(timestamps)
        if not np.isfinite(t).all():
            raise ValueError("event timestamps must be finite")
        if len(t) >= threshold:
            # Exact closed-window comparison, with floating point tolerance only.
            result[i] = bool(np.any(t[threshold - 1:] - t[:len(t) - threshold + 1] <= window + 1e-9))
    return result


def _estimate(values, ci_level=.90):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    mean = float(x.mean()) if n else np.nan
    se = float(x.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    half = NormalDist().inv_cdf((1 + ci_level) / 2) * se
    return dict(mean=mean, se=se, lower=mean - half, upper=mean + half, n=n)


def _ratio_estimate(numerator, denominator, ci_level=.90):
    """Pooled exposure ratio and path-clustered delta-method standard error."""
    a, b = np.asarray(numerator, float), np.asarray(denominator, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if not len(a) or b.sum() <= 0:
        return dict(mean=np.nan, se=np.nan, lower=np.nan, upper=np.nan, n=len(a))
    value = float(a.sum() / b.sum())
    influence = (a - value * b) / b.mean()
    se = float(influence.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else np.nan
    half = NormalDist().inv_cdf((1 + ci_level) / 2) * se
    return dict(mean=value, se=se, lower=value - half, upper=value + half, n=len(a))


def _wilson(flags, ci_level=.90):
    x = np.asarray(flags, float)
    n = len(x)
    out = _estimate(x, ci_level)
    if not n:
        return out
    p, z = float(x.mean()), NormalDist().inv_cdf((1 + ci_level) / 2)
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    out.update(lower=mid - half, upper=mid + half)
    return out


def metric_samples(arrays, horizon=8.0, burst_flags=None):
    """Return per-path physical and economic measures (except pooled ratios)."""
    a = _as_arrays(arrays)
    required = ("value", "human_time", "human_e", "switches", "state_events", "action_events", "x", "qv")
    missing = [x for x in required if x not in a]
    if missing:
        raise ValueError(f"Missing evaluation statistics: {missing}")
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    n = len(a["value"])
    if any(a[k].shape != (n,) for k in required):
        raise ValueError("Statistics must contain one scalar per evaluation path")
    if any(not np.isfinite(a[k]).all() for k in required):
        raise ValueError("Evaluation statistics contain nonfinite values")
    out = dict(human_time_pct=100 * a["human_time"] / horizon,
               ai_time_pct=100 * (horizon - a["human_time"]) / horizon,
               effort_exposure=a["human_e"] / horizon,
               switches=a["switches"], state_incidents=a["state_events"],
               action_incidents=a["action_events"], total_incidents=a["state_events"] + a["action_events"],
               terminal_quality=a["x"], objective=a["value"],
               volatility=np.sqrt(a["qv"] / horizon))
    for key in ("state_events_human", "state_events_ai", "action_events_human", "action_events_ai", "takeovers", "delegations"):
        if key in a:
            out[key] = a[key]
    if burst_flags is not None:
        flags = np.asarray(burst_flags, dtype=float)
        if flags.shape != (n,):
            raise ValueError("burst_flags length does not match evaluation paths")
        out["burst_probability"] = flags
    return out


def summarize_arrays(arrays, horizon=8.0, burst_flags=None, ci_level=.90):
    samples = metric_samples(arrays, horizon, burst_flags)
    out = {k: (_wilson(x, ci_level) if k == "burst_probability" else _estimate(x, ci_level))
           for k, x in samples.items()}
    out["human_effort"] = _ratio_estimate(arrays["human_e"], arrays["human_time"], ci_level)
    return out


def decomposition_arrays(arrays, qv_penalty=25.0):
    """Signed reward terms; validate against the original realized objective."""
    a = _as_arrays(arrays)
    costs = ("human_fixed", "human_action_cost", "human_effort_cost", "ai_fixed", "ai_action_cost", "rate_cost", "switch_cost")
    missing = [k for k in ("running", "terminal_project", "qv_diff", "qv_jump", "value", *costs) if k not in a]
    if missing:
        raise ValueError(f"Missing reward decomposition terms: {missing}")
    out = {"running_benefit": a["running"], "terminal_benefit": a["terminal_project"]}
    out.update({k: -a[k] for k in costs})
    out.update(qv_diff_penalty=-qv_penalty * a["qv_diff"], qv_jump_penalty=-qv_penalty * a["qv_jump"])
    reconstructed = sum(np.asarray(x, dtype=float) for x in out.values())
    if not np.allclose(reconstructed, a["value"], atol=3e-3, rtol=2e-5):
        error = float(np.max(np.abs(reconstructed - a["value"])))
        raise ValueError(f"Reward decomposition does not reconcile (max path error {error:.6g})")
    if "operating" in a:
        operating = sum(np.asarray(a[k], float) for k in costs[:5])
        if not np.allclose(operating, a["operating"], atol=2e-3, rtol=2e-5):
            raise ValueError("Operating-cost components do not reconcile")
    return out


def _anchor_times(times, kind, window, threshold):
    t = np.sort(np.asarray(times, dtype=float))
    if kind != "cluster_onset":
        return t
    if len(t) < threshold:
        return np.empty(0)
    return t[:len(t) - threshold + 1][t[threshold - 1:] - t[:len(t) - threshold + 1] <= window + 1e-9]


def event_aligned(trace, kind="incident", window=1.0, step=.05,
                  burst_window=1.0, burst_threshold=3, ci_level=.90):
    """Average complete, nonoverlapping windows, clustering uncertainty by path.

    For cluster_onset, anchor at the first of >=threshold incidents within a
    forward closed burst_window. This is a retrospective descriptive selection.
    Within each path, keep the earliest eligible anchor then require at least
    2*window separation. Each path receives equal weight after averaging its
    retained windows. Left-constant interpolation follows recorded microsteps.
    """
    if kind not in ("incident", "cluster_onset", "takeover"):
        raise ValueError("Unknown event alignment kind")
    t = np.asarray(trace["t"], float)
    I = np.asarray(trace["I"])
    if I.ndim != 2 or I.shape[0] != len(t) or len(t) < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("Trace must have increasing t and time-major I")
    if window <= 0 or step <= 0 or abs(round(2 * window / step) * step - 2 * window) > 1e-8:
        raise ValueError("Event window must contain an integer number of grid intervals")
    lags = np.linspace(-window, window, round(2 * window / step) + 1)
    paths = np.asarray(trace["event_path"], int)
    times = np.asarray(trace["event_time"], float)
    kinds = np.asarray(trace["event_kind"], int)
    select = kinds == 2 if kind == "takeover" else kinds < 2
    p, et = paths[select], times[select]
    order = np.argsort(p, kind="stable")
    p, et = p[order], et[order]
    cuts = np.searchsorted(p, np.arange(I.shape[1] + 1))
    values = {k: [] for k in ("human_pct", "human_effort_exposure", "mitigation", "switch_rate", "risk_intensity", "project_quality", "human_effort_numerator", "human_denominator", "ai_nu_numerator", "ai_denominator")}
    anchors_total = 0
    for path in range(I.shape[1]):
        candidates = _anchor_times(et[cuts[path]:cuts[path + 1]], kind, burst_window, burst_threshold)
        anchors, last = [], -np.inf
        for event in candidates:
            if event - window < t[0] - 1e-9 or event + window > t[-1] + 1e-9:
                continue
            if event - last >= 2 * window - 1e-9:
                anchors.append(event)
                last = event
        if not anchors:
            continue
        index = np.searchsorted(t, np.asarray(anchors)[:, None] + lags[None, :], side="right") - 1
        index = index.clip(0, len(t) - 1)
        human = (I[index, path] < .5).astype(float)
        effort = np.asarray(trace["e"])[index, path]
        rate = np.asarray(trace["nu"])[index, path]
        local = dict(human_pct=100 * human, human_effort_exposure=human * effort,
                     mitigation=effort, switch_rate=rate,
                     risk_intensity=np.asarray(trace["lambda_S"])[index, path] + np.asarray(trace["lambda_A"])[index, path],
                     project_quality=np.asarray(trace["X"])[index, path],
                     human_effort_numerator=human * effort, human_denominator=human,
                     ai_nu_numerator=(1 - human) * rate, ai_denominator=1 - human)
        for name, value in local.items():
            values[name].append(value.mean(axis=0))
        anchors_total += len(anchors)
    rows = []
    for j, lag in enumerate(lags):
        for name in ("human_pct", "human_effort_exposure", "mitigation", "switch_rate", "risk_intensity", "project_quality", "human_effort", "takeover_intensity"):
            if name == "human_effort":
                summary = _ratio_estimate(np.asarray(values["human_effort_numerator"])[:, j], np.asarray(values["human_denominator"])[:, j], ci_level) if values["human_denominator"] else _estimate([], ci_level)
            elif name == "takeover_intensity":
                summary = _ratio_estimate(np.asarray(values["ai_nu_numerator"])[:, j], np.asarray(values["ai_denominator"])[:, j], ci_level) if values["ai_denominator"] else _estimate([], ci_level)
            else:
                summary = _estimate(np.asarray(values[name])[:, j], ci_level) if values[name] else _estimate([], ci_level)
            rows.append(dict(anchor=kind, lag=float(lag), metric=name, n_anchors=anchors_total, **summary))
    return pd.DataFrame(rows)


def _scenario_specs(root, supplied=None):
    value = supplied
    if value is None:
        path = root / "configurations.json"
        if path.exists():
            value = json.loads(path.read_text(encoding="utf-8-sig"))
        else:
            try:
                from .specs import SCENARIOS
            except ImportError:
                from specs import SCENARIOS
            value = SCENARIOS
    if isinstance(value, dict):
        value = value.get("scenarios", value.get("configurations", value))
        if isinstance(value, dict):
            value = list(value.values())
    result = []
    for v in value:
        v = vars(v) if hasattr(v, "__dict__") else dict(v)
        result.append({"id": v["id"], "label": v.get("label", v["id"]), **{k: float(v.get(k, 1)) for k in FACTORS}})
    return result


def _factor_rows(specs, factor):
    return sorted((s for s in specs if all(s[k] == 1 for k in FACTORS if k != factor)), key=lambda s: s[factor])


def _plot_style():
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 130, "savefig.dpi": 160, "axes.grid": True, "grid.alpha": .2})
    return plt


def _plot_responses(table, specs, destination, ci_level, metrics=None):
    plt = _plot_style()
    metrics = list(metrics or RESPONSE_METRICS)
    fig, axes = plt.subplots(len(metrics), 4, figsize=(15, 2.65 * len(metrics) + 1), squeeze=False)
    for col, factor in enumerate(FACTORS):
        group = _factor_rows(specs, factor)
        order = {s["id"]: s[factor] for s in group}
        for row, metric in enumerate(metrics):
            ax = axes[row, col]
            for start, color in (("AI", "#276baa"), ("Human", "#c86b2b")):
                data = table[(table.metric == metric) & (table.initial_regime == start) & table.scenario.isin(order)].copy()
                data["parameter"] = data.scenario.map(order)
                data = data.sort_values("parameter")
                ax.errorbar(data.parameter, data["mean"], yerr=np.maximum(0, np.vstack((data["mean"] - data.lower, data.upper - data["mean"]))), marker="o", capsize=3, color=color, label=f"{start} start")
            ax.set_xticks([s[factor] for s in group])
            if row == 0:
                ax.set_title(FACTORS[factor])
            if col == 0:
                ax.set_ylabel(LABELS[metric])
            if row == len(metrics) - 1:
                ax.set_xlabel("Multiplier / timescale")
            if row == col == 0:
                ax.legend(fontsize=8)
    fig.suptitle(f"Comparative statics — one fitted seed per configuration\n{ci_level:.0%} path Monte Carlo intervals; baseline shared across curves", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(destination, bbox_inches="tight")
    plt.close(fig)


def _plot_decomposition(table, specs, destination):
    plt = _plot_style()
    fig, axes = plt.subplots(2, 1, figsize=(15, 10), sharex=True)
    colors = plt.get_cmap("tab20").colors
    names = table.component.drop_duplicates().tolist()
    ids = [s["id"] for s in specs]
    for ax, start in zip(axes, ("AI", "Human")):
        positive, negative = np.zeros(len(ids)), np.zeros(len(ids))
        for j, name in enumerate(names):
            values = table[(table.initial_regime == start) & (table.component == name)].set_index("scenario")["mean"].reindex(ids).to_numpy()
            bottom = np.where(values >= 0, positive, negative)
            ax.bar(np.arange(len(ids)), values, bottom=bottom, label=name.replace("_", " "), color=colors[j % len(colors)])
            positive += np.maximum(values, 0)
            negative += np.minimum(values, 0)
        objective = table[table.initial_regime == start].groupby("scenario")["mean"].sum().reindex(ids)
        ax.plot(np.arange(len(ids)), objective, "ko", markersize=4, label="objective")
        ax.axhline(0, color="black", lw=.6)
        ax.set_ylabel(f"{start} start: signed reward")
    axes[-1].set_xticks(np.arange(len(ids)), [s["label"] for s in specs], rotation=45, ha="right")
    axes[0].legend(ncol=4, fontsize=8, loc="upper left", bbox_to_anchor=(0, 1.3))
    fig.suptitle("Reward/cost decomposition (means; each configuration's own cost coefficients)", y=1.01)
    fig.tight_layout()
    fig.savefig(destination, bbox_inches="tight")
    plt.close(fig)


def _plot_event(table, ids, labels, destination, title):
    plt = _plot_style()
    metrics = [("human_pct", "Human time (%)"), ("human_effort", "Human effort (conditional)"),
               ("takeover_intensity", "Takeover intensity (AI only)"),
               ("risk_intensity", "Total incident intensity"), ("project_quality", "Project quality")]
    anchors = ("incident", "cluster_onset", "takeover")
    fig, axes = plt.subplots(len(metrics), len(anchors), figsize=(14, 15), squeeze=False)
    colors = plt.get_cmap("tab10").colors
    for col, anchor in enumerate(anchors):
        for row, (metric, label) in enumerate(metrics):
            ax = axes[row, col]
            for j, scenario in enumerate(ids):
                for start, linestyle in (("AI", "-"), ("Human", "--")):
                    data = table[(table.scenario == scenario) & (table.initial_regime == start) & (table.anchor == anchor) & (table.metric == metric)].sort_values("lag")
                    if data.empty or not data["mean"].notna().any():
                        continue
                    color = colors[j % len(colors)]
                    ax.plot(data.lag, data["mean"], color=color, linestyle=linestyle, label=f"{labels[scenario]} / {start}")
                    ax.fill_between(data.lag, data.lower, data.upper, color=color, alpha=.08)
            ax.axvline(0, color="black", lw=.6)
            if len(table):
                ax.set_xlim(float(table.lag.min()), float(table.lag.max()))
            if row == 0:
                ax.set_title(anchor.replace("_", " ").title())
            if col == 0:
                ax.set_ylabel(label)
            if row == len(metrics) - 1:
                ax.set_xlabel("Time relative to event")
    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(.5, .97), ncol=2 if len(ids) == 1 else 3, fontsize=8)
    fig.suptitle(title + "\nDescriptive event alignment; path-clustered Monte Carlo intervals", fontsize=12, y=1.015)
    fig.tight_layout(rect=(0, 0, 1, .935))
    fig.savefig(destination, bbox_inches="tight")
    plt.close(fig)


def _contrasts(records, specs, ci_level):
    """Paired CRN differences, including proper pooled-ratio influence values."""
    lookup = {(s["excitation"], s["timescale"], s["human_cost"], s["switch_fee"]): s["id"] for s in specs}
    comparisons = []
    for factor in FACTORS:
        group = _factor_rows(specs, factor)
        if len(group) >= 2:
            comparisons.append((factor, "one_factor", 1., group[0]["id"], group[-1]["id"]))
    for cost in (.75, 1.25):
        lo, hi = lookup.get((.5, 1., cost, 1.)), lookup.get((1.5, 1., cost, 1.))
        if lo and hi:
            comparisons.append(("excitation", "robustness", cost, lo, hi))
    for excitation in (.5, 1.5):
        lo, hi = lookup.get((excitation, 1., .75, 1.)), lookup.get((excitation, 1., 1.25, 1.))
        if lo and hi:
            comparisons.append(("human_cost", "robustness", excitation, lo, hi))
    rows = []
    for factor, experiment, context, lo, hi in comparisons:
        for start in ("AI", "Human"):
            if (lo, start) not in records or (hi, start) not in records:
                continue
            a, b = records[lo, start], records[hi, start]
            for metric in RESPONSE_METRICS + ["objective", "state_incidents", "action_incidents", "volatility"]:
                if metric == "human_effort":
                    den_a, den_b = np.asarray(a["arrays"]["human_time"], float), np.asarray(b["arrays"]["human_time"], float)
                    num_a, num_b = np.asarray(a["arrays"]["human_e"], float), np.asarray(b["arrays"]["human_e"], float)
                    if den_a.sum() <= 0 or den_b.sum() <= 0:
                        continue
                    ma, mb = num_a.sum() / den_a.sum(), num_b.sum() / den_b.sum()
                    ia, ib = (num_a - ma * den_a) / den_a.mean(), (num_b - mb * den_b) / den_b.mean()
                    delta = float(mb - ma)
                    result = _estimate(ib - ia, ci_level)
                    result["mean"] = delta
                    half = NormalDist().inv_cdf((1 + ci_level) / 2) * result["se"]
                    result.update(lower=delta - half, upper=delta + half)
                else:
                    result = _estimate(b["samples"][metric] - a["samples"][metric], ci_level)
                rows.append(dict(factor=factor, experiment=experiment, other_factor_multiplier=context,
                                 initial_regime=start, metric=metric, low_scenario=lo, high_scenario=hi,
                                 **result))
    return pd.DataFrame(rows)


def _plot_robustness(table, destination, ci_level):
    plt = _plot_style()
    fig, axes = plt.subplots(len(RESPONSE_METRICS), 2, figsize=(11, 16), squeeze=False)
    for col, factor in enumerate(("excitation", "human_cost")):
        for row, metric in enumerate(RESPONSE_METRICS):
            ax = axes[row, col]
            for start, color, offset in (("AI", "#276baa", -.01), ("Human", "#c86b2b", .01)):
                data = table[(table.factor == factor) & (table.metric == metric) & (table.initial_regime == start)].sort_values("other_factor_multiplier")
                ax.errorbar(data.other_factor_multiplier + offset, data["mean"], yerr=np.maximum(0, np.vstack((data["mean"] - data.lower, data.upper - data["mean"]))), marker="o", capsize=3, color=color, label=f"{start} start")
            ax.axhline(0, color="black", lw=.8)
            if row == 0:
                ax.set_title("High − low " + FACTORS[factor].lower())
            if col == 0:
                ax.set_ylabel("Δ " + LABELS[metric])
            ax.set_xticks((.75, 1., 1.25) if factor == "excitation" else (.5, 1., 1.5))
            if row == len(RESPONSE_METRICS) - 1:
                ax.set_xlabel("Human fixed-cost multiplier" if factor == "excitation" else "Excitation multiplier")
            if row == col == 0:
                ax.legend()
    fig.suptitle(f"Robustness: high–low paired contrasts\n{ci_level:.0%} CRN path Monte Carlo intervals; one training seed", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, .96))
    fig.savefig(destination, bbox_inches="tight")
    plt.close(fig)


def _interpretation(contrasts, ci_level, protocol=None):
    def direction(row):
        return "increase" if row.lower > 0 else "decrease" if row.upper < 0 else "unresolved"
    lines = ["# Conditional interpretation of the oversight study", "",
             "Each configuration uses one trained PPO seed. The policy is an approximate numerical solution, and the findings describe this model and these fitted policies.", "",
             f"All intervals below are {ci_level:.0%} Monte Carlo intervals across evaluation paths, conditional on the fitted policies. They do not quantify training-seed variability, optimization error, or model uncertainty. Contrasts pair the common-random-number evaluation paths; no multiple-comparison adjustment is made.", "",
             "## One-factor responses", "",
             "The following high-minus-low contrasts summarize endpoints. Consult parameter-response plots for intermediate values and nonmonotonic patterns.", ""]
    for factor in FACTORS:
        lines.append(f"### {FACTORS[factor]}")
        lines.append("")
        for start in ("AI", "Human"):
            group = contrasts[(contrasts.factor == factor) & (contrasts.experiment == "one_factor") & (contrasts.initial_regime == start)]
            items = []
            for _, r in group[group.metric.isin(RESPONSE_METRICS)].iterrows():
                items.append(f"{LABELS[r.metric]}: {r['mean']:+.3g} [{r.lower:+.3g}, {r.upper:+.3g}] ({direction(r)})")
            lines.append(f"- {start} start — " + "; ".join(items) + ".")
        lines.append("")
    lines += ["## Crossed robustness checks", "",
              "Persistence here means the conditional endpoint contrasts have the same direction at both crossed settings. An interval overlapping zero is reported as unresolved, not as evidence of no effect.", ""]
    for factor in ("excitation", "human_cost"):
        for start in ("AI", "Human"):
            for metric in RESPONSE_METRICS:
                base = contrasts[(contrasts.factor == factor) & (contrasts.initial_regime == start) & (contrasts.metric == metric) & (contrasts.experiment == "one_factor")]
                crossed = contrasts[(contrasts.factor == factor) & (contrasts.initial_regime == start) & (contrasts.metric == metric) & (contrasts.experiment == "robustness")].sort_values("other_factor_multiplier")
                if base.empty or len(crossed) != 2:
                    continue
                d = direction(base.iloc[0])
                ds = [direction(r) for _, r in crossed.iterrows()]
                if d != "unresolved" and all(x == d for x in ds):
                    verdict = f"{d} persists at both crossed settings"
                elif d != "unresolved" and any(x not in (d, "unresolved") for x in ds):
                    verdict = "a conditional directional reversal occurs"
                elif d == "unresolved" and any(x != "unresolved" for x in ds):
                    verdict = "one-factor effect is unresolved; crossed settings reveal a conditional effect"
                else:
                    verdict = "persistence is unresolved at this Monte Carlo precision"
                details = "; ".join(f"other multiplier {r.other_factor_multiplier:g}: {r['mean']:+.3g} [{r.lower:+.3g}, {r.upper:+.3g}]" for _, r in crossed.iterrows())
                lines.append(f"- {FACTORS[factor]}, {start} start, {LABELS[metric]}: {verdict} ({details}).")
    lines += ["", "## Interpretation limits and mechanisms", "",
              "The decomposition shows running and terminal benefits alongside Human fixed, action and effort costs, AI costs, switching-rate costs, switch fees, and continuous/jump risk penalties. A difference in net value can reflect several offsetting components. Check decomposition.csv before assigning an economic mechanism.", "",
              "When cost coefficients differ, emphasize changes in decisions and physical outcomes. Raw objectives evaluated under different coefficients are not a universal ranking of policy quality.", "",
              "Incident and takeover plots are descriptive. Cluster onsets use subsequent incidents for retrospective selection; this introduces selection and does not identify a causal policy response. Complete event windows exclude events near the horizon boundaries, and only paths with an eligible anchor enter those curves. Anchors are separated by at least twice the alignment window within a path; retained windows are averaged within path before aggregating.", "",
              "A displayed takeover intensity is conditional on AI operation and concerns the stochastic switching rate. It is distinct from a realized takeover. Human effort is the pooled effort exposure divided by Human time; an undefined ratio means there was no Human exposure.", ""]
    if protocol is not None:
        lines[2:2] = [_protocol_note(protocol), ""]
    return "\n".join(lines)


def _validate_receipts(root, specs, allow_variable_training_budgets=False):
    """Require matched evaluation noise, time grids and training budgets.

    Legacy receipts without time-grid fields refer to the original .01/.05
    protocol. A missing training budget remains unknown rather than invented.
    Explicit adaptive training may vary budgets, never the CRN evaluation setup.
    """
    fields = ("paths_per_start", "batch_size", "common_evaluation_seed")
    protocol_fields = (*fields, "simulation_dt", "decision_dt", "proposal_slots")
    if not allow_variable_training_budgets:
        protocol_fields += ("training_transitions",)
    expected, receipts = None, {}
    for spec in specs:
        path = Path(root) / "runs" / spec["id"] / "evaluation" / "receipt.json"
        if not path.exists():
            raise ValueError(f"Missing evaluation receipt for {spec['id']}; rerun evaluation before reporting")
        receipt = json.loads(path.read_text(encoding="utf-8-sig"))
        if receipt.get("status") != "complete" or any(k not in receipt for k in fields):
            raise ValueError(f"Incomplete evaluation receipt for {spec['id']}")
        receipt = dict(receipt)
        receipt.setdefault("simulation_dt", .01)
        receipt.setdefault("decision_dt", .05)
        receipt.setdefault("training_transitions", None)
        receipt.setdefault("proposal_slots", 10)
        slots = receipt["proposal_slots"]
        if not isinstance(slots, (int, float)) or not np.isfinite(slots) or slots <= 0 or int(slots) != slots:
            raise ValueError("Recorded proposal_slots must be a positive integer")
        dt, decision = receipt["simulation_dt"], receipt["decision_dt"]
        if not np.isfinite(dt) or not np.isfinite(decision) or dt <= 0 or decision < dt or not np.isclose(round(decision / dt) * dt, decision, atol=1e-9):
            raise ValueError("Evaluation simulation_dt and decision_dt must define a valid positive microstep grid")
        for budget_field in ("training_transitions", "actual_training_transitions", "best_checkpoint_transitions"):
            budget = receipt.get(budget_field)
            if budget is not None and (not isinstance(budget, (int, float)) or not np.isfinite(budget) or budget <= 0 or int(budget) != budget):
                raise ValueError(f"Recorded {budget_field} must be a positive integer")
        actual, selected = receipt.get("actual_training_transitions"), receipt.get("best_checkpoint_transitions")
        if actual is not None and selected is not None and selected > actual:
            raise ValueError("Selected checkpoint transitions exceed actual completed training transitions")
        signature = tuple(receipt[k] for k in protocol_fields)
        if signature[0] <= 0 or signature[1] <= 0:
            raise ValueError("Evaluation paths and batch size must be positive")
        if expected is not None and signature != expected:
            raise ValueError("Paired contrasts require matching " + ", ".join(protocol_fields) + " across configurations")
        expected = signature
        for start in ("AI", "Human"):
            if receipt.get("starts", {}).get(start, {}).get("n") != signature[0]:
                raise ValueError(f"Evaluation receipt path count is inconsistent for {spec['id']} / {start}")
        receipts[spec["id"]] = receipt
    return receipts


def _study_protocol(receipt, horizon=8.0, receipts=None, allow_variable_training_budgets=False):
    simulation_dt = float(receipt.get("simulation_dt", .01))
    decision_dt = float(receipt.get("decision_dt", .05))
    collection = receipts or {"selected_configuration": receipt}
    budget_map = {sid: record.get("training_transitions") for sid, record in collection.items()}
    actual_map = {sid: record.get("actual_training_transitions") for sid, record in collection.items()}
    selected_map = {sid: record.get("best_checkpoint_transitions") for sid, record in collection.items()}
    budgets = set(budget_map.values())
    transitions = next(iter(budgets)) if len(budgets) == 1 else None
    # The published filtered-PPO metadata records 15,728,640 transitions.
    exploratory = (simulation_dt > .01 + 1e-9 or decision_dt > .05 + 1e-9
                   or any(value is not None and value < 15_728_640 for value in budget_map.values()))
    return dict(label="Exploratory protocol" if exploratory else "Recorded study protocol",
                simulation_dt=simulation_dt, decision_dt=decision_dt,
                proposal_slots=int(receipt.get("proposal_slots", 10)),
                microsteps_per_horizon=int(round(horizon / simulation_dt)),
                decisions_per_horizon=int(round(horizon / decision_dt)),
                training_transitions=transitions,
                training_transitions_by_scenario=budget_map,
                actual_training_transitions_by_scenario=actual_map,
                best_checkpoint_transitions_by_scenario=selected_map,
                adaptive_training=bool(allow_variable_training_budgets),
                variable_training_budgets=len(budgets) > 1,
                training_budget_scope="Declared training ceilings; actual completed and selected checkpoint transitions are recorded separately by configuration",
                original_reference=dict(simulation_dt=.01, decision_dt=.05, proposal_slots=10,
                                        training_transitions=15_728_640),
                training_budget_recorded=all(value is not None for value in budget_map.values()),
                exploratory=exploratory)


def _protocol_note(protocol):
    def count_range(mapping):
        values = [int(value) for value in mapping.values() if value is not None]
        if not values:
            return "not recorded"
        text = f"{min(values):,}" if min(values) == max(values) else f"{min(values):,}–{max(values):,}"
        if len(values) != len(mapping):
            text += " (partially recorded)"
        return text
    if protocol.get("adaptive_training") or protocol.get("variable_training_budgets"):
        budget_text = ("adaptive training with configuration-specific budget ceilings "
                       + count_range(protocol["training_transitions_by_scenario"])
                       + "; actual completed transitions " + count_range(protocol["actual_training_transitions_by_scenario"])
                       + "; selected checkpoint transitions " + count_range(protocol["best_checkpoint_transitions_by_scenario"])
                       + ". Per-configuration counts are in report_metadata.json")
    else:
        budget = protocol["training_transitions"]
        budget_text = f"{int(budget):,} declared training transitions per configuration" if budget is not None else "training transition budget not recorded"
        if any(value is not None for value in protocol.get("actual_training_transitions_by_scenario", {}).values()):
            budget_text += "; actual completed transitions " + count_range(protocol["actual_training_transitions_by_scenario"])
        if any(value is not None for value in protocol.get("best_checkpoint_transitions_by_scenario", {}).values()):
            budget_text += "; selected checkpoint transitions " + count_range(protocol["best_checkpoint_transitions_by_scenario"])
    note = (f"**{protocol['label']}:** {budget_text}; simulation step {protocol['simulation_dt']:g}, "
            f"decision interval {protocol['decision_dt']:g} "
            f"({protocol['microsteps_per_horizon']} microsteps and {protocol['decisions_per_horizon']} decisions per horizon).")
    if protocol["exploratory"]:
        note += " The reduced training budget and/or coarser decision/simulation grid change the numerical approximation; these results should be treated as exploratory rather than a reproduction at the original numerical fidelity."
    return note


def build_report(root=ROOT, scenario_ids=None, scenarios=None, burst_window=1.0,
                 burst_threshold=3, event_window=1.0, event_step=.05, ci_level=.90,
                 horizon=8.0, allow_variable_training_budgets=False):
    """Build saved-path reports; variable training budgets require explicit opt-in.

    Adaptive training budgets do not invalidate paired CRN comparisons, provided
    evaluation path order, seed, grid and proposal layout remain identical.
    """
    root = Path(root)
    if not 0 < ci_level < 1:
        raise ValueError("ci_level must be between zero and one")
    specs = _scenario_specs(root, scenarios)
    if scenario_ids is not None:
        specs = [s for s in specs if s["id"] in scenario_ids]
    if not specs:
        raise ValueError("No configurations selected")
    receipts = _validate_receipts(root, specs, allow_variable_training_budgets)
    protocol = _study_protocol(receipts[specs[0]["id"]], horizon, receipts, allow_variable_training_budgets)
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    records, rows, decomposed, aligned = {}, [], [], []
    for spec in specs:
        for start in ("AI", "Human"):
            folder = root / "runs" / spec["id"] / "evaluation"
            with np.load(folder / f"{start}.npz", allow_pickle=False) as saved:
                arrays = {k: saved[k] for k in saved.files}
            with np.load(folder / f"{start}_trace.npz", allow_pickle=False) as saved:
                trace = {k: saved[k] for k in saved.files}
            if len(arrays["value"]) != receipts[spec["id"]]["paths_per_start"]:
                raise ValueError(f"Saved path count disagrees with receipt: {spec['id']} / {start}")
            incidents = trace["event_kind"] < 2
            flags = burst_probability_flags(trace["event_time"][incidents], trace["event_path"][incidents], len(arrays["value"]), burst_window, burst_threshold)
            summary = summarize_arrays(arrays, horizon, flags, ci_level)
            context = dict(scenario=spec["id"], label=spec["label"], initial_regime=start, **{k: spec[k] for k in FACTORS})
            rows.extend({**context, "metric": k, **v} for k, v in summary.items())
            for k, v in decomposition_arrays(arrays).items():
                decomposed.append({**context, "component": k, **_estimate(v, ci_level)})
            for anchor in ("incident", "cluster_onset", "takeover"):
                data = event_aligned(trace, anchor, event_window, event_step, burst_window, burst_threshold, ci_level)
                for key, value in context.items():
                    data[key] = value
                aligned.append(data)
            records[spec["id"], start] = dict(arrays=arrays, samples=metric_samples(arrays, horizon, flags))
            del trace
    table, decomposition, events = pd.DataFrame(rows), pd.DataFrame(decomposed), pd.concat(aligned, ignore_index=True)
    contexts = ["scenario", "label", "initial_regime", *FACTORS]
    wide = table.pivot(index=contexts, columns="metric", values="mean").reset_index()
    paths = {key: reports / filename for key, filename in dict(
        metrics="metrics.csv", metrics_with_ci="metrics_with_ci.csv", parameter_response="parameter_response.png",
        parameter_response_outcomes="parameter_response_outcomes.png",
        decomposition_csv="decomposition.csv", decomposition="decomposition.png",
        event_aligned_csv="event_aligned.csv", event_aligned="event_aligned.png",
        robustness_csv="robustness.csv", robustness="robustness.png", interpretation="interpretation.md", metadata="report_metadata.json").items()}
    wide.to_csv(paths["metrics"], index=False)
    table.to_csv(paths["metrics_with_ci"], index=False)
    decomposition.to_csv(paths["decomposition_csv"], index=False)
    events.to_csv(paths["event_aligned_csv"], index=False)
    contrasts = _contrasts(records, specs, ci_level)
    contrasts.to_csv(paths["robustness_csv"], index=False)
    _plot_responses(table, specs, paths["parameter_response"], ci_level)
    _plot_responses(table, specs, paths["parameter_response_outcomes"], ci_level,
                    ["state_incidents", "action_incidents", "volatility", "effort_exposure", "objective"])
    _plot_decomposition(decomposition, specs, paths["decomposition"])
    baseline = next((s for s in specs if all(s[k] == 1 for k in FACTORS)), specs[0])
    labels = {s["id"]: s["label"] for s in specs}
    _plot_event(events, [baseline["id"]], labels, paths["event_aligned"], "Baseline: supervision around incidents and takeovers")
    extras = []
    for factor in FACTORS:
        group = _factor_rows(specs, factor)
        if len(group) > 1:
            path = reports / f"event_aligned_{factor}.png"
            _plot_event(events, [s["id"] for s in group], labels, path, FACTORS[factor] + ": supervision around events")
            extras.append(str(path))
    if not contrasts.empty:
        _plot_robustness(contrasts, paths["robustness"], ci_level)
        paths["interpretation"].write_text(_interpretation(contrasts, ci_level, protocol), encoding="utf-8")
    else:
        paths["interpretation"].write_text(_protocol_note(protocol) + "\n\nOnly one configuration is available; comparative statics and robustness contrasts require the full study. All plotted intervals are conditional evaluation-path Monte Carlo intervals, not across-training-seed uncertainty. Event alignment is descriptive.\n", encoding="utf-8")
    metadata = dict(training_seeds_per_configuration=1, ci_level=ci_level, study_protocol=protocol,
                    uncertainty="Evaluation-path Monte Carlo only, conditional on one fitted policy per configuration; not training-seed variability",
                    burst=dict(window=burst_window, threshold=burst_threshold, channels="combined state and action incidents", closed_window=True, denominator="all evaluation paths", timestamps="exact accepted proposal times in the simulation"),
                    event_alignment=dict(window=event_window, step=event_step, interpolation="left-constant microstep values", overlap="anchors separated by >=2*window in each path", boundary="complete windows only", aggregation="mean windows within each path, then equal path weighting", cluster_onset="first event of a forward window with >=threshold combined incidents; retrospective"),
                    human_effort="pooled integral of effort during Human operation / pooled Human time; delta-method path CI",
                    incident_regime="coefficient-frozen regime at the microstep start", paired_contrasts="common random numbers matched by evaluation path index; no multiple-comparison adjustment",
                    scenario_ids=[s["id"] for s in specs], horizon=horizon,
                    evaluation_schedule={k: receipts[specs[0]["id"]][k] for k in ("paths_per_start", "batch_size", "common_evaluation_seed", "simulation_dt", "decision_dt", "proposal_slots")})
    paths["metadata"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    result = {key: str(path) for key, path in paths.items() if path.exists()}
    result["extra_event_figures"] = extras
    return result
