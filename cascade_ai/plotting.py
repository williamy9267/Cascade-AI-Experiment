"""Rebuild the final PNG figures from the frozen data distributed with this repo.

No policy is trained or simulated by this module. The illustrative trajectory is
an explicitly selected path, not an estimate of average performance. Recorded
controls are plotted without smoothing or interpolation between decisions.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import numpy as np
import pandas as pd

AI = "#2878a6"
HUMAN = "#c57b32"
INK = "#223b48"
RISK_S = "#854aa0"
RISK_A = "#b9584e"
DPI = 550


def _root(root=None):
    return Path(root).resolve() if root is not None else Path(__file__).resolve().parents[1]


def _style():
    return plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 7.5,
        "axes.titlesize": 7.5, "axes.titleweight": "semibold",
        "axes.labelsize": 7.5, "axes.labelcolor": INK, "text.color": INK,
        "axes.edgecolor": "#87949b", "axes.linewidth": .55,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "xtick.major.width": .55, "ytick.major.width": .55,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "savefig.facecolor": "white", "figure.facecolor": "white",
        "mathtext.fontset": "dejavusans",
    })


def _save(fig, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=DPI, bbox_inches="tight", pad_inches=.035,
                facecolor="white", metadata={"Software": "Cascade AI Experiment"})
    plt.close(fig)
    return output


def plot_comparison(root=None):
    """Plot saved pathwise means and pointwise 90% Monte Carlo intervals.

    Volatility is the mean of sqrt([X]_T/T) computed path by path, not the
    square root of the mean QV. Fixed benchmarks appear only at their native
    initial regime. The CSV statistics are neither recomputed nor modified.
    """
    root = _root(root)
    df = pd.read_csv(root / "data/comparison.csv")
    required = {"method", "initial_regime", "paths"}
    for metric in ("value", "volatility", "x"):
        required.update({f"{metric}_mean", f"{metric}_lo90", f"{metric}_hi90"})
    if not required.issubset(df.columns):
        raise ValueError(f"Missing comparison columns: {required - set(df.columns)}")
    method_order = ["Oracle (HJB/DGM)", "Hawkes-PPO", "Pure AI", "Pure Human (DGM)"]
    labels = ["Oracle", "Hawkes-PPO", "Pure AI", "Pure Human"]
    if len(df) != 6 or not set(df.method).issubset(method_order):
        raise ValueError("Expected the six frozen four-method / initial-regime rows.")
    with _style():
        fig, axs = plt.subplots(1, 3, figsize=(7.3, 2.7))
        specs = [("value", "(a) Objective", r"$J$"),
                 ("volatility", "(b) Path volatility", r"$\mathbb{E}[\sqrt{[X]_T/T}]$"),
                 ("x", "(c) Terminal project state", r"$\mathbb{E}[X_T]$")]
        for ax, (metric, title, ylabel) in zip(axs, specs):
            for start, color, marker, offset in [("AI", AI, "o", -.10), ("Human", HUMAN, "s", .10)]:
                sub = df[df.initial_regime == start]
                x = np.array([method_order.index(m) for m in sub.method], float)
                # Fixed-regime benchmarks have a single, native initial state.
                x += np.array([offset if m in method_order[:2] else 0 for m in sub.method])
                mean = sub[f"{metric}_mean"].to_numpy(float)
                lo = sub[f"{metric}_lo90"].to_numpy(float)
                hi = sub[f"{metric}_hi90"].to_numpy(float)
                ax.errorbar(x, mean, yerr=np.vstack([mean-lo, hi-mean]),
                            fmt=marker, color=color, markersize=3.8, markeredgewidth=.6,
                            capsize=2.5, elinewidth=.9, linestyle="none", zorder=3)
            ax.set_title(title, loc="left", pad=7)
            ax.set_ylabel(ylabel, labelpad=3)
            ax.set_xticks(range(4), labels, rotation=27, ha="right", rotation_mode="anchor")
            ax.set_xlim(-.45, 3.45)
            ax.margins(y=.17)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.grid(axis="y", color="#b0bac0", alpha=.32, lw=.45)
            ax.spines[["top", "right"]].set_visible(False)
            if metric == "volatility":
                ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        fig.legend(handles=[
            Line2D([], [], color=AI, marker="o", ls="", ms=4, label="AI start"),
            Line2D([], [], color=HUMAN, marker="s", ls="", ms=4, label="Human start"),
            Line2D([], [], color=INK, marker="|", ms=7, lw=.8, label="90% CI"),
        ], loc="lower center", bbox_to_anchor=(.5, .006), ncol=3,
           frameon=False, fontsize=7.1, columnspacing=1.7, handlelength=1.4)
        fig.tight_layout(rect=(0, .115, 1, 1), w_pad=1.3)
        return _save(fig, root / "figures/comparison.png")


def _load_trace(root):
    folder = root / "data/sample_path"
    trace = pd.read_csv(folder / "trace.csv")
    events = pd.read_csv(folder / "events.csv")
    switches = pd.read_csv(folder / "switches.csv")
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    required = {"t", "X", "I", "lambda_S", "lambda_A", "nu", "a", "e",
                "qv", "qv_diff", "qv_jump", "score"}
    if not required.issubset(trace.columns):
        raise ValueError(f"Missing trace columns: {required - set(trace.columns)}")
    if not np.all(np.diff(trace.t) > 0):
        raise ValueError("Trace time must be strictly increasing.")
    if not set(trace.I.unique()).issubset({0, 1}):
        raise ValueError("Unknown regime in trace.")
    if np.min(np.diff(trace.qv)) < -1e-7:
        raise ValueError("Realized QV must be nondecreasing.")
    if not np.allclose(trace.qv, trace.qv_diff + trace.qv_jump, atol=5e-6):
        raise ValueError("QV decomposition is inconsistent.")
    for name, high in [("a", 1), ("e", 1), ("nu", 4)]:
        if trace[name].min() < -1e-6 or trace[name].max() > high + 1e-6:
            raise ValueError(f"Out-of-range control {name}.")
    return trace, events, switches, summary


def _spells(trace, switches):
    bounds = [float(trace.t.iloc[0]), *switches.time.astype(float).tolist(), float(trace.t.iloc[-1])]
    regime = int(trace.I.iloc[0])
    result = []
    for left, right in zip(bounds[:-1], bounds[1:]):
        result.append((left, right, regime))
        regime = 1 - regime
    return result


def plot_sample_path(root=None):
    """Render the saved eight-panel Hawkes-PPO illustration without altering it.

    hat(a)^raw = a_star(t,X)+E is the raw recommendation. Panel (g) shows
    hat(a) = clip(hat(a)^raw,0,1) in AI mode, and the Human action a otherwise.
    The legacy CSV column 'h' stores the raw recommendation and column 'a'
    stores the applied control. Neither raw h nor the critic is drawn here.
    """
    root = _root(root)
    tr, events, switches, _ = _load_trace(root)
    t, regime = tr.t.to_numpy(float), tr.I.to_numpy(int)
    spans = _spells(tr, switches)
    with _style():
        fig, axes = plt.subplots(2, 4, figsize=(7.3, 4.5), sharex=True)
        for ax in axes.flat:
            for left, right, mode in spans:
                ax.axvspan(left, right, color=AI if mode else HUMAN, alpha=.075, zorder=0, lw=0)
            for when in switches.time:
                ax.axvline(when, color="#66727a", ls=(0, (3, 3)), lw=.55, alpha=.78, zorder=1)
            ax.set_xlim(float(t[0]), float(t[-1]))
            ax.set_xticks([0, 2, 4, 6, 8])
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.grid(axis="y", color="#87959e", alpha=.20, lw=.4)
            ax.spines[["top", "right"]].set_visible(False)
            ax.margins(y=.10)
        for ax in axes[1]:
            ax.set_xlabel("Time", labelpad=2)
        axes[0, 0].plot(t, tr.X, color=INK, lw=.7)
        axes[0, 0].set(title="(a) Project state", ylabel=r"$X_t$")
        axes[0, 1].plot(t, tr.score, color=INK, lw=.85)
        axes[0, 1].set(title="(b) Path score", ylabel=r"$R_t+g(X_t)$")
        axes[0, 2].plot(t, tr.lambda_S, color=RISK_S, lw=.85, label=r"$\lambda_t^S$")
        axes[0, 2].plot(t, tr.lambda_A, color=RISK_A, lw=.85, label=r"$\lambda_t^A$")
        axes[0, 2].set(title="(c) Hawkes intensities", ylabel="Risk intensity")
        axes[0, 2].legend(loc="upper right", ncol=2, fontsize=6.4,
                          frameon=False, columnspacing=.6, handlelength=1.1, borderpad=.1)
        axes[0, 3].plot(t, tr.qv, color=INK, lw=.9, label="Total")
        axes[0, 3].plot(t, tr.qv_diff, color="#779ea9", lw=.7, ls="--", label="Continuous")
        axes[0, 3].set(title="(d) Quadratic variation", ylabel=r"$[X]_t$")
        axes[0, 3].legend(loc="upper left", frameon=False, fontsize=6.2,
                          handlelength=1.35, borderpad=.1, labelspacing=.2)
        # Mark recorded event effects at their simulation endpoint, not by
        # artificial vertical event lines. Switching times alone use lines.
        for _, event in events.iterrows():
            state_event = "state" in str(event["kind"]).lower() or str(event["kind"]).lower() == "s"
            color, marker = (RISK_S, "o") if state_event else (RISK_A, "^")
            endpoint = float(event.get("t_right", event["time"]))
            for ax, column in [(axes[0, 0], "X"), (axes[0, 1], "score"),
                               (axes[0, 2], "lambda_S" if state_event else "lambda_A"),
                               (axes[0, 3], "qv")]:
                ax.scatter([endpoint], [np.interp(endpoint, t, tr[column])],
                           color=color, marker=marker, s=10, edgecolors="white",
                           linewidths=.25, zorder=5)
        axes[1, 0].step(t, regime, where="post", color=INK, lw=.85)
        axes[1, 0].set(title="(e) Active regime", ylim=(-.15, 1.15))
        axes[1, 0].set_yticks([0, 1], ["Human", "AI"])
        axes[1, 1].step(t, tr.nu, where="post", color=INK, lw=.85)
        axes[1, 1].set(title="(f) Switching intensity", ylabel=r"$\nu_t$", ylim=(0, max(1.12, tr.nu.max()*1.13)))
        axes[1, 1].scatter(switches.time, switches.nu_preswitch, s=13,
                            facecolors="white", edgecolors=INK, linewidths=.6, zorder=6)
        for mode, color in [(0, HUMAN), (1, AI)]:
            actual = tr.a.to_numpy(float).copy()
            actual[regime != mode] = np.nan
            axes[1, 2].step(t, actual, where="post", color=color, lw=.8)
        axes[1, 2].set(title="(g) Applied control", ylabel=r"$a_t$ (Human), $\widehat a_t$ (AI)", ylim=(-.035, 1.055))
        effort = tr.e.to_numpy(float).copy()
        effort[regime == 1] = np.nan
        axes[1, 3].step(t, effort, where="post", color=HUMAN, lw=.85)
        axes[1, 3].set(title="(h) Human mitigation", ylabel=r"$e_t$", ylim=(-.035, 1.055))
        for ax in axes.flat:
            ax.set_title(ax.get_title(), loc="left", pad=5)
            # Remove the centered title set by Axes.set above.
            ax.set_title("", loc="center")
            ax.yaxis.labelpad = 2
        handles = [Patch(facecolor=AI, alpha=.25, label="AI mode"),
                   Patch(facecolor=HUMAN, alpha=.25, label="Human mode"),
                   Line2D([], [], color="#66727a", ls=(0, (3, 3)), lw=.7, label="Regime switch"),
                   Line2D([], [], color=RISK_S, marker="o", ls="", ms=3, label="State event")]
        if any("action" in str(k).lower() or str(k).lower() == "a" for k in events.kind):
            handles.append(Line2D([], [], color=RISK_A, marker="^", ls="", ms=3, label="Action event"))
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .004),
                   ncol=len(handles), frameon=False, fontsize=6.8,
                   columnspacing=1.2, handlelength=1.6)
        fig.tight_layout(rect=(0, .065, 1, 1), w_pad=.8, h_pad=1.4)
        return _save(fig, root / "figures/sample_path.png")


def build_figures(root=None):
    """Rebuild both final figures and write their reproducibility metadata."""
    root = _root(root)
    paths = [plot_comparison(root), plot_sample_path(root)]
    _, _, switches, summary = _load_trace(root)
    captions = {
        "comparison": "Four-method comparison under the common model. Points show means and bars show 90% Monte Carlo confidence intervals from 4,096 evaluation paths per reported row, conditional on each frozen fitted policy. AI and Human starts are reported separately; pure AI and pure Human appear only in their native regime. Path volatility is computed as sqrt([X]_T/T) on each path before averaging.",
        "sample_path": "Selected Hawkes-PPO illustrative trajectory. Panels show project state, accrued net reward R_t plus g(X_t), risk intensities, realized quadratic variation, active regime, outgoing switching intensity, applied control, and Human mitigation. R_t is accrued running benefit minus operating costs, switching-intensity costs, switching costs, and the realized quadratic-variation penalty; the terminal path score equals the realized objective. Blue/orange shading indicates AI/Human mode, dashed lines mark regime switches, and dots mark state-risk event effects at simulation endpoints. In panel (g), Human mode implements a_t and AI mode implements hat a_t = clip(hat a_t^raw,0,1), where hat a_t^raw = a_star(t,X_t)+E_t. No smoothing is applied. This path was selected for illustration and does not estimate average behavior.",
        "path_identity": {k: summary[k] for k in ("path_id", "batch_seed", "batch_size", "lane") if k in summary},
        "switch_times": switches.time.tolist(),
        "resolution_dpi": DPI,
        "source_sha256": {str(p.relative_to(root)).replace("\\", "/"): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in [root/"data/comparison.csv", *[root/"data/sample_path"/f for f in ("trace.csv", "events.csv", "switches.csv", "summary.json")]]},
        "figures": [str(p.relative_to(root)).replace("\\", "/") for p in paths],
    }
    (root / "figures/captions.json").write_text(json.dumps(captions, indent=2) + "\n", encoding="utf-8")
    return paths


if __name__ == "__main__":
    for output in build_figures():
        print(output)
