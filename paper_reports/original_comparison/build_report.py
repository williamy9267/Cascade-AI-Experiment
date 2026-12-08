"""Paper outputs from the immutable original experiment; no training/simulation."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PAPER = HERE.parent
Z90 = 1.6448536269514722
FAMILIES = [
    ("oracle", "Oracle (HJB/DGM)"), ("ppo_on", "Hawkes-PPO"), ("ppo_off", "PPO"),
    ("sac_on", "Hawkes-SAC"), ("sac_off", "SAC"),
    ("ddpg_on", "Hawkes-DDPG"), ("ddpg_off", "DDPG"),
    ("ct_on", "Hawkes-CT-DDPG"), ("ct_off", "CT-DDPG"),
]
KEYS = [f"{name}_{start}" for name, _ in FAMILIES for start in ("A", "H")] + ["autonomous_ai", "human_dgm"]
FOCUS = ["oracle_A", "oracle_H", "ppo_on_A", "ppo_on_H", "autonomous_ai", "human_dgm"]
LABELS = dict(FAMILIES) | {"autonomous_ai": "Pure AI", "human_dgm": "Pure Human (DGM)"}
METRICS = {
    "objective": ("Objective", 3), "volatility": ("Path volatility", 4),
    "terminal_quality": ("Terminal quality", 3),
    "human_pct": ("Human time (%)", 2), "ai_pct": ("AI time (%)", 2),
    "state_incidents": ("State incidents", 3), "action_incidents": ("Action incidents", 3),
    "total_incidents": ("Total incidents", 3), "switches": ("Switches", 3),
}
NOTE = ("Means and 90% normal Monte Carlo confidence intervals use 4,096 held-out paths "
        "per compatible method/start, conditional on one selected fitted policy. Each RL variant "
        "has one training seed; intervals do not measure across-seed variation. Fixed AI/Human "
        "appear only in their compatible initial regime. DGM policies are approximate, not "
        "certified optima. Terminal quality is X_T, not g(X_T).")
CAPTIONS = {
    "comparison": "Original four-method comparison. " + NOTE + " Volatility is computed as sqrt([X]_T/T) on each path before averaging.",
    "sample_path": ("Selected original Hawkes-PPO illustrative path (batch seed 814000000, batch size "
        "4096, lane 3753). Eight panels show project state, accrued net reward plus g(X_t), incident "
        "intensities, realized quadratic variation, regime, switching intensity, applied action and "
        "Human mitigation. AI action is clip(a*(t,X)+E,0,1). Controls are unsmoothed; switches occur "
        "at 1.46, 3.88, 4.94 and 7.25. This intentionally selected path does not estimate average behavior."),
    "regimes_incidents": ("All 20 compatible method/start rows: Human time share and expected state/action "
        "incident counts. Symbols and intervals are computed from the same original held-out paths; "
        "AI share equals 100% minus Human share. " + NOTE),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_files():
    return [ROOT/"Cascade AI Experiment.ipynb", ROOT/"data/comparison.csv",
            ROOT/"data/evaluation/summary.json", ROOT/"metadata/model.json",
            ROOT/"metadata/training_budgets.json", ROOT/"metadata/rl_training_history.json",
            ROOT/"metadata/evaluation_manifest.json", ROOT/"cascade_ai/plotting.py",
            ROOT/"figures/comparison.png", ROOT/"figures/sample_path.png",
            *[ROOT/"data/evaluation"/f"{key}.npz" for key in KEYS],
            *[ROOT/"data/sample_path"/name for name in ("trace.csv","events.csv","switches.csv","summary.json")]]


def inputs_hashes():
    return {str(p.relative_to(ROOT)).replace("\\","/"):sha(p) for p in source_files()}


def statistics(values):
    a = np.asarray(values, dtype=np.float64)
    assert a.ndim == 1 and len(a) == 4096 and np.isfinite(a).all()
    mean = float(a.mean())
    se = float(a.std(ddof=1) / math.sqrt(len(a)))
    return dict(mean=mean, se=se, low90=mean-Z90*se, high90=mean+Z90*se, n=len(a))


def calculate():
    frozen = json.loads((ROOT/"data/evaluation/summary.json").read_text(encoding="utf-8"))
    rows, long, adjustments = [], [], []
    for key in KEYS:
        family = key if key in ("autonomous_ai","human_dgm") else key.rsplit("_",1)[0]
        start = "Human" if key.endswith("_H") or key == "human_dgm" else "AI"
        with np.load(ROOT/"data/evaluation"/f"{key}.npz",allow_pickle=False) as archive:
            a = {name:archive[name].astype(np.float64) for name in archive.files}
        fraction = a["human_fraction"]
        assert fraction.min() >= -2e-4 and fraction.max() <= 1+2e-4
        corrected = np.clip(fraction,0,1)
        if not np.array_equal(corrected,fraction):
            adjustments.append(dict(key=key,paths=int(np.sum(fraction!=corrected)),
                max_fraction_correction=float(abs(fraction-corrected).max())))
        human = 100*corrected
        data = dict(objective=a["value"],volatility=a["volatility"],terminal_quality=a["x"],
                    human_pct=human,ai_pct=100-human,state_incidents=a["state_events"],
                    action_incidents=a["action_events"],total_incidents=a["state_events"]+a["action_events"],
                    switches=a["switches"])
        row=dict(key=key,method=LABELS[family],initial_regime=start,paths=4096)
        for metric, values in data.items():
            stats=statistics(values)
            row.update({f"{metric}_{name}":value for name,value in stats.items()})
            long.append(dict(key=key,method=row["method"],initial_regime=start,metric=metric,**stats))
        for name, original in (("objective","value"),("volatility","volatility"),("terminal_quality","x")):
            old=frozen["rows"][key][original]
            assert abs(row[name+"_mean"]-old["mean"]) < 1e-9, (key,name)
            assert abs(row[name+"_low90"]-old["lo90"]) < 1e-9, (key,name)
        assert abs(row["human_pct_mean"]+row["ai_pct_mean"]-100) < 1e-10
        rows.append(row)
    frame=pd.DataFrame(rows)
    return frame, pd.DataFrame(long), adjustments


def formatted(frame, metrics, latex=False):
    result=pd.DataFrame({"Method":frame.method,"Start":frame.initial_regime})
    for metric in metrics:
        title,digits=METRICS[metric]
        values=[]
        for _,row in frame.iterrows():
            m,lo,hi=(f"{row[metric+'_'+field]:.{digits}f}" for field in ("mean","low90","high90"))
            if latex:
                values.append(r"\shortstack[r]{"+m+r"\\{\scriptsize ["+lo+", "+hi+r"]}}")
            else:
                values.append(f"{m} [{lo}, {hi}]")
        result[title]=values
    return result


def escape(text):
    table={"\\":r"\textbackslash{}","&":r"\&","%":r"\%","$":r"\$","#":r"\#","_":r"\_","{":r"\{","}":r"\}"}
    return "".join(table.get(ch,ch) for ch in str(text))


def write_table(frame, metrics, stem, caption, label):
    directory=HERE/"tables"
    human=formatted(frame,metrics)
    human.to_csv(directory/f"{stem}.csv",index=False)
    latex=formatted(frame,metrics,latex=True)
    lines=[r"% Requires \usepackage{booktabs}; other commands are standard LaTeX.",
           r"\begin{table}[t]",r"\centering",r"\small",
           r"\caption{"+escape(caption)+"}",r"\label{"+label+"}",
           r"\begin{tabular}{ll"+"r"*len(metrics)+"}",r"\toprule",
           " & ".join(escape(c) for c in latex.columns)+r" \\",
           r"\midrule"]
    for _,row in latex.iterrows():
        lines.append(" & ".join([escape(row.iloc[0]),escape(row.iloc[1]),*row.iloc[2:]])+r" \\")
    lines.extend([r"\bottomrule",r"\end{tabular}",r"\par\smallskip",
                  r"\parbox{0.98\linewidth}{\footnotesize "+escape(NOTE)+"}",
                  r"\end{table}",""])
    (directory/f"{stem}.tex").write_text("\n".join(lines),encoding="utf-8")
    return human


def training_table():
    budgets=json.loads((ROOT/"metadata/training_budgets.json").read_text())
    history=json.loads((ROOT/"metadata/rl_training_history.json").read_text())
    rows=[]
    for family,_ in FAMILIES[1:]:
        record=budgets[family]
        hist=history[family].get("history",[])
        last=hist[-1] if hist else {}
        plateau=last.get("plateau",{})
        rows.append(dict(method=LABELS[family],seed=1,
            completed_transitions=record["completed_transitions"],
            selected_transitions=record["selected_transitions"],
            final_objective_window_range=plateau.get("mean_range"),
            final_Human_window_range=plateau.get("Human_range"),
            diagnostic_passed=plateau.get("stop"),
            inference="Selected finite-budget policy; not a convergence guarantee"))
    return pd.DataFrame(rows)


def save_figure(fig, stem):
    (HERE/"figures").mkdir(parents=True,exist_ok=True)
    fig.savefig(HERE/"figures"/f"{stem}.pdf",bbox_inches="tight",pad_inches=.045,facecolor="white",
                metadata={"Creator":"Cascade AI paper report","Title":CAPTIONS.get(stem,stem)})
    fig.savefig(HERE/"figures"/f"{stem}.png",dpi=550,bbox_inches="tight",pad_inches=.045,facecolor="white")
    plt.close(fig)
    return HERE/"figures"/f"{stem}.png"


def figures(frame):
    import sys
    if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
    from cascade_ai import plotting
    def redirect(fig, original):
        return save_figure(fig,Path(original).stem)
    with plt.rc_context({"pdf.fonttype":42,"ps.fonttype":42}),patch.object(plotting,"_save",redirect):
        plotting.plot_comparison(ROOT)
        plotting.plot_sample_path(ROOT)
    colors={"AI":"#2878a6","Human":"#c57b32"}
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":8,"axes.labelsize":8,
                         "axes.titlesize":9,"pdf.fonttype":42,"ps.fonttype":42}):
        fig,axes=plt.subplots(1,2,figsize=(7.3,6.0),sharey=True,
                              gridspec_kw={"width_ratios":[1,1.1]})
        yy=np.arange(len(frame))
        for i,(_,row) in enumerate(frame.iterrows()):
            color=colors[row.initial_regime]
            axes[0].errorbar(row.human_pct_mean,i,
                xerr=[[row.human_pct_mean-row.human_pct_low90],[row.human_pct_high90-row.human_pct_mean]],
                fmt="o" if row.initial_regime=="AI" else "s",color=color,ms=3.5,capsize=2,lw=.7)
            for metric,offset,color,marker in (("state_incidents",-.13,"#854aa0","o"),
                                                ("action_incidents",.13,"#b9584e","^")):
                axes[1].errorbar(row[metric+"_mean"],i+offset,
                    xerr=[[row[metric+"_mean"]-row[metric+"_low90"]],[row[metric+"_high90"]-row[metric+"_mean"]]],
                    fmt=marker,color=color,ms=3.2,capsize=2,lw=.7)
        axes[0].set_yticks(yy,[f"{r.method} | {r.initial_regime}" for r in frame.itertuples()])
        axes[0].invert_yaxis()
        axes[0].set(xlim=(-3,103),xlabel="Human time (%)",title="(a) Regime allocation")
        axes[1].set(xlabel="Incidents per path",title="(b) Incident channels")
        for ax in axes:
            ax.spines[["top","right"]].set_visible(False)
            ax.grid(axis="x",alpha=.2,lw=.5)
            ax.tick_params(axis="y",length=0,labelsize=7.4)
            ax.margins(y=.03)
        handles=[Line2D([],[],color=colors["AI"],marker="o",ls="",label="AI start",ms=4),
                 Line2D([],[],color=colors["Human"],marker="s",ls="",label="Human start",ms=4),
                 Line2D([],[],color="#854aa0",marker="o",ls="",label="State incidents",ms=4),
                 Line2D([],[],color="#b9584e",marker="^",ls="",label="Action incidents",ms=4)]
        fig.legend(handles=handles,loc="lower center",ncol=4,frameon=False,fontsize=7.3)
        fig.tight_layout(rect=(0,.05,1,1),w_pad=1.8)
        save_figure(fig,"regimes_incidents")



def extension_table():
    source=HERE/"extension/paired_improvements.csv"
    if not source.is_file(): return
    data=pd.read_csv(source)
    data.to_csv(HERE/"tables/ppo_extension_sensitivity.csv",index=False)
    lines=[r"% Requires \usepackage{booktabs}.",r"\begin{table}[t]",r"\centering\small",
        r"\caption{Separate paired-PPO extension: sensitivity to additional optimization.}",
        r"\label{tab:original-ppo-extension}",r"\begin{tabular}{llrrr}",r"\toprule",
        r"Method & Start & Original objective & Extended objective & Paired gain [90\% CI] \\",
        r"\midrule"]
    for row in data.itertuples():
        gain=f"{row.paired_gain:.3f} [{row.paired_lo90:.3f}, {row.paired_hi90:.3f}]"
        lines.append(f"{escape(row.Method)} & {escape(row.Start)} & {row.original_objective:.3f} & {row.extended_objective:.3f} & {gain}"+r" \\")
    lines += [r"\bottomrule",r"\end{tabular}",
        r"\par\smallskip\parbox{0.98\linewidth}{\footnotesize Both variants completed 19,660,800 transitions, with selected checkpoints at 18,874,368. Gains use paired held-out paths on the original 0.01/0.05 grid. Each variant still has one training seed. Neither passes the full objective-and-behavior stability diagnostic. This appendix does not replace the frozen matched-budget main comparison.}",
        r"\end{table}",""]
    (HERE/"tables/ppo_extension_sensitivity.tex").write_text("\n".join(lines),encoding="utf-8")


def build_outputs():
    for name in ("tables","figures"): (HERE/name).mkdir(parents=True,exist_ok=True)
    before=inputs_hashes()
    full,long,adjustments=calculate()
    main=full.set_index("key").loc[FOCUS].reset_index()
    full.to_csv(HERE/"tables/all_methods_estimates.csv",index=False)
    main.to_csv(HERE/"tables/main_estimates.csv",index=False)
    long.to_csv(HERE/"tables/all_methods_estimates_long.csv",index=False)
    tables={}
    tables["main"]=write_table(main,["objective","volatility","terminal_quality"],
        "main_table","Original focused comparison: policy returns, volatility and terminal project quality.","tab:original-main")
    tables["performance"]=write_table(full,["objective","volatility","terminal_quality"],
        "all_methods_performance","Original all-method performance comparison.","tab:original-all-performance")
    tables["regimes"]=write_table(full,["human_pct","ai_pct"],
        "all_methods_regimes","Regime occupancy for every compatible original method and start.","tab:original-regimes")
    tables["incidents"]=write_table(full,["state_incidents","action_incidents","total_incidents","switches"],
        "all_methods_incidents","Incident counts and realized switches in the original experiment.","tab:original-incidents")
    training_table().to_csv(HERE/"tables/training_budget_audit.csv",index=False)
    figures(full)
    extension_table()
    captions="\n\n".join(f"## {key}\n\n{value}" for key,value in CAPTIONS.items())+"\n"
    (HERE/"captions.md").write_text(captions,encoding="utf-8")
    notebook=json.loads((ROOT/"Cascade AI Experiment.ipynb").read_text(encoding="utf-8"))
    narrative="\n\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"]=="markdown")
    (HERE/"original_notebook_narrative.md").write_text(narrative,encoding="utf-8")
    after=inputs_hashes()
    assert before==after,"Original source artifacts changed during report generation"
    manifest=dict(status="complete",source_cohort="original frozen matched-budget study",
        rows=len(full),focused_rows=len(main),paths_per_row=4096,training_seeds_per_RL_variant=1,
        original_RL_completed_transitions=15728640,simulation_dt=.01,decision_dt=.05,horizon=8,
        interval="Normal 90% path-level Monte Carlo interval, conditional on selected policy",
        terminal_quality="X_T; distinct from g(X_T)",
        regime_fraction_roundoff_corrections=adjustments,
        caveats=["Finite-budget selected fits; no certified global or algorithmic convergence",
                 "DGM solutions approximate","Selected sample path illustrative",
                 "Original aggregate arrays do not identify per-regime incidents or burst timing"],
        original_sources_unchanged=True,source_sha256=before,figure_captions=CAPTIONS,
        audit_appendix="extension/paired_improvements.csv and interpretation.md, if available; separate from main results")
    (HERE/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    return dict(full=full,main=main,tables=tables,manifest=manifest,
                figures={stem:HERE/"figures"/f"{stem}.png" for stem in CAPTIONS})


def build_notebook():
    import nbformat
    original=nbformat.read(ROOT/"Cascade AI Experiment.ipynb",as_version=4)
    cells=[]
    def md(text):cells.append(nbformat.v4.new_markdown_cell(text.strip()))
    def code(text):compile(text,"paper notebook cell","exec");cells.append(nbformat.v4.new_code_cell(text.strip()))
    md("""# Original experiment: paper-ready comparison

This analysis-only notebook preserves the original matched-budget comparison and selected eight-panel path. It reads frozen evaluation arrays, computes additional regime-occupancy and incident summaries, and exports copy-ready booktabs LaTeX/CSV tables and vector PDF/high-resolution PNG figures under **paper_reports/original_comparison**. Run All builds and displays these reporting artifacts; it does not train or simulate policies. Original source files, checkpoints, results and figures are preserved.

The main table has six compatible method/start rows for the oracle, Hawkes-PPO, fixed AI and fixed Human. Appendix tables retain all 20 original method/start rows, with 90% conditional path-level Monte Carlo intervals. One training seed per RL variant is available; these intervals do not quantify training-seed uncertainty.

This is a synthetic numerical model. Parameter choices provide a controlled experiment, not an empirical calibration of deployment risks. The target power-law kernel is approximated by a finite positive exponential bank. DGM policies and RL fits remain numerical approximations; no global optimum or converged algorithm ranking is claimed.""")
    code("""from pathlib import Path
import sys
import json
import runpy
import pandas as pd
from IPython.display import display, Markdown, Image, FileLink
_cwd=Path.cwd().resolve()
REPO_ROOT=next((p for p in (_cwd,*_cwd.parents) if (p/"cascade_ai").is_dir()),None)
if REPO_ROOT is None: raise RuntimeError("Open this notebook within the Cascade AI Experiment repository.")
REPORT_ROOT=REPO_ROOT/"paper_reports/original_comparison"
if str(REPO_ROOT) not in sys.path: sys.path.insert(0,str(REPO_ROOT))
_report=runpy.run_path(str(REPORT_ROOT/"build_report.py"))
results=_report["build_outputs"]()
display(Markdown("Original sources verified unchanged. Reports rebuilt without training or simulation."))
display(pd.DataFrame([{
    "Cohort":"Original frozen experiment","RL transitions per variant":15_728_640,
    "RL training seeds":1,"Paths per compatible start":4096,
    "Simulation dt":0.01,"Decision dt":0.05,"Horizon":8,
}]))""")
    for index in (2,3,5,6,7,8): md(original.cells[index].source)
    md("""## Training interpretation and calibration limits

The common 15,728,640-transition budget controls simulator exposure, not optimizer counts or wall time. Policies were selected by separate development returns and then evaluated on held-out paths. The original final objective-window diagnostic passes for unfiltered PPO; Hawkes-PPO narrowly misses its original thresholds (mean range about 0.168 versus 0.15; Human-start range about 0.221 versus 0.20). This does not invalidate its measured return, but means that the main comparison concerns selected finite-budget policies. Other methods can select earlier checkpoints than their final update. The selected full-information DGM benchmark has nonzero held-out PDE residuals (RMSE about 0.153 in Human and 0.532 in AI coordinates), so its evaluated policy return must not be interpreted as a certified upper bound.

Any additional paired PPO continuation appears only in the optional audit appendix below; it never replaces the original all-method table, focused comparison or selected path. Exact training resumption is method-specific and is not assumed for every algorithm.""")
    code("""display(pd.read_csv(REPORT_ROOT/"tables/training_budget_audit.csv"))
display(Markdown("The original training configurations and full source narrative are retained with the exported report."))
display(FileLink(str(REPORT_ROOT/"original_notebook_narrative.md")))""")
    md("""## Focused main comparison

Entries are means with 90% Monte Carlo intervals in brackets, from 4,096 paths per row. Fixed AI and fixed Human have only their compatible initial regime. Terminal quality is **X_T**, whereas terminal benefit is **g(X_T)**. Human share and incident totals use these same evaluation paths. Tiny accumulated simulation roundoff at 100% Human time is clipped to the physical [0,100]% range; the manifest records this correction.

LaTeX exports use standard table/tabular environments and the booktabs package. The full numeric estimates remain in CSV files.""")
    code("""with pd.option_context("display.max_columns",None,"display.max_colwidth",40):
    display(results["tables"]["main"])
display(Image(filename=str(results["figures"]["comparison"])))
display(Markdown(_report["CAPTIONS"]["comparison"]))
for name in ("main_table.tex","main_table.csv","main_estimates.csv"):
    display(FileLink(str(REPORT_ROOT/"tables"/name)))""")
    md("""## All-method performance table

These are the complete original 20 compatible method/start rows. The focused figure above does not omit the remaining algorithms from the report. Each uncertainty interval is conditional on that method's selected fitted policy.""")
    code("""with pd.option_context("display.max_rows",30,"display.max_columns",None):
    display(results["tables"]["performance"])
display(FileLink(str(REPORT_ROOT/"tables/all_methods_performance.tex")))
display(FileLink(str(REPORT_ROOT/"tables/all_methods_performance.csv")))""")
    md("""## Regime allocation and incidents for every method

Human and AI time shares sum to 100%. Incident channels are counted over the whole trajectory; their sum is computed path by path before uncertainty is estimated. The original saved arrays do not support incident attribution by active regime or burst-timing probabilities for this full cohort, so those quantities are not invented.""")
    code("""with pd.option_context("display.max_rows",30,"display.max_columns",None):
    display(results["tables"]["regimes"])
    display(results["tables"]["incidents"])
display(Image(filename=str(results["figures"]["regimes_incidents"])))
display(Markdown(_report["CAPTIONS"]["regimes_incidents"]))
for stem in ("all_methods_regimes","all_methods_incidents"):
    for ext in ("csv","tex"): display(FileLink(str(REPORT_ROOT/"tables"/f"{stem}.{ext}")))""")
    md(original.cells[17].source)
    code("""display(Image(filename=str(results["figures"]["sample_path"])))
display(Markdown(_report["CAPTIONS"]["sample_path"]))""")
    md("""## Optional paired-PPO training audit appendix

If a separately authorized extension has completed, its audit is displayed here. It concerns the filtered and unfiltered PPO fits under a matched additional training budget. It is supplementary evidence about optimization sensitivity, not a replacement for the frozen main comparison or proof that every algorithm converged.""")
    code("""extension=REPORT_ROOT/"extension"
_table=extension/"paired_improvements.csv"
_note=extension/"interpretation.md"
if _table.is_file():
    display(pd.read_csv(_table))
    display(FileLink(str(_table)))
else:
    display(Markdown("The optional paired-PPO extension is not yet available; all original tables above are complete."))
if _note.is_file(): display(Markdown(_note.read_text(encoding="utf-8")))
if (extension/"development_extension.png").is_file():
    display(Image(filename=str(extension/"development_extension.png")))
    display(FileLink(str(extension/"development_extension.pdf")))
for _suffix in ("csv","tex"):
    _export=REPORT_ROOT/"tables"/f"ppo_extension_sensitivity.{_suffix}"
    if _export.is_file(): display(FileLink(str(_export)))
_audit=REPO_ROOT/"paper_reports/training_audit.md"
if _audit.is_file(): display(Markdown(_audit.read_text(encoding="utf-8")))
_bridge=REPO_ROOT/"paper_reports/protocol_comparison"
if (_bridge/"within_grid_policy_contrasts.csv").is_file():
    display(Markdown("### Cross-grid baseline diagnostic (separate appendix)"))
    display(pd.read_csv(_bridge/"within_grid_policy_contrasts.csv"))
    display(Markdown("These supplementary contrasts compare fixed fitted policies on common time grids; they do not change the original matched-budget cohort."))
    for path in sorted(_bridge.glob("*.md")): display(Markdown(path.read_text(encoding="utf-8")))
    if (_bridge/"baseline_grid_diagnostic.png").is_file():
        display(Image(filename=str(_bridge/"baseline_grid_diagnostic.png")))
    display(FileLink(str(_bridge/"baseline_grid_diagnostic.pdf")))
    _companion=REPO_ROOT/"paper_reports/02_Comparative_Statics.ipynb"
    if _companion.is_file(): display(FileLink(str(_companion)))""")
    md("""## Copy-ready exports and provenance

Use the PDFs for vector publication figures and the PNGs for previews. Captions and numeric CSVs accompany the booktabs tables. The manifest records source hashes, path counts, interval definitions and regime-time roundoff corrections. Re-running this notebook refreshes only this paper-report folder.""")
    code("""for directory in (REPORT_ROOT/"tables", REPORT_ROOT/"figures"):
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() in {".tex",".csv",".pdf",".png"}: display(FileLink(str(path)))
display(FileLink(str(REPORT_ROOT/"captions.md")))
display(FileLink(str(REPORT_ROOT/"manifest.json")))
display(pd.DataFrame([{
    "Full method/start rows":results["manifest"]["rows"],
    "Focused rows":results["manifest"]["focused_rows"],
    "Original sources unchanged":results["manifest"]["original_sources_unchanged"],
    "PDF figures":len(list((REPORT_ROOT/"figures").glob("*.pdf"))),
}]))""")
    nb=nbformat.v4.new_notebook(cells=cells,metadata={"kernelspec":{"display_name":"Cascade AI (torch-gpu)",
        "language":"python","name":"cascade-torch-gpu"},"language_info":{"name":"python","version":"3.12"}})
    nbformat.validate(nb)
    path=PAPER/"01_Original_Comparison.ipynb"
    nbformat.write(nb,path)
    return path


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--notebook",action="store_true")
    parser.add_argument("--build",action="store_true")
    args=parser.parse_args()
    if args.notebook: print(build_notebook())
    if args.build or not args.notebook: print(build_outputs()["manifest"]["status"])
