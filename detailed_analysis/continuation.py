"""Bounded continuation of the one-seed, filtered Hawkes-PPO study.

Keep the completed fast study intact. Continue its networks and Adam states on
the same time grid, using development data only for stopping and selection.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from . import workflow as base
from .specs import SCENARIOS, get_scenario

OUTPUT_ROOT = base.ROOT / "continuation_study"
RUNS = OUTPUT_ROOT / "runs"
INITIAL_TARGET = 3_145_728
MAX_TARGET = 5_242_880
SEED = 1
EVALUATION_PATHS = 4096
PARALLEL_JOBS = 5


def stage_config(stage):
    cfg = base.training_config(seed=SEED)
    if stage == 1:
        cfg.transitions = INITIAL_TARGET
        cfg.matched_transitions = 1_572_864
        cfg.decay_end = 2_621_440
        cfg.minimum_transitions = 2_621_440
    elif stage == 2:
        cfg.transitions = MAX_TARGET
        cfg.actor_lr = .0001
        cfg.critic_lr = .0002
        cfg.matched_transitions = 3_670_016
        cfg.decay_end = 4_718_592
        cfg.minimum_transitions = 4_718_592
    else:
        raise ValueError(stage)
    return cfg


def settings():
    return dict(method="Hawkes-PPO", filters=True, public_history_features=40,
                seed=SEED, training_seeds=1, simulation_dt=base.SIMULATION_DT,
                decision_dt=base.DECISION_DT, proposal_slots=base.PROPOSAL_SLOTS,
                cumulative_initial_target=INITIAL_TARGET, cumulative_maximum=MAX_TARGET,
                stages={str(s):asdict(stage_config(s)) for s in (1,2)},
                evaluation_paths=EVALUATION_PATHS, evaluation_batch=1024,
                evaluation_seed=783000000, parallel_jobs=PARALLEL_JOBS,
                stopping="Two successive overlapping five-check windows meeting objective and behavioral tolerances; diagnostic stabilization, not certified optimality",
                continuation="Restore networks, Adam states and global RNG; fresh balanced episodes and new reproducible environment streams at each continuation stage",
                source_root=str(base.OUTPUT_ROOT), source_hashes={
                    name:base._sha(base.ROOT/name) for name in
                    ("continuation.py","continuation_trainer.py","environment.py","specs.py")})


def _stabilized(receipt):
    return receipt.get("stop_reason") == "development_stabilization"


def worker(scenario_id):
    import torch
    from .continuation_trainer import train_ppo
    spec = get_scenario(scenario_id)
    folder = RUNS/spec.id
    status = folder/"status.json"
    pilot = base.RUNS/spec.id/"training"
    source = pilot/"ppo_on_seed1_latest.pt"
    best_source = pilot/"ppo_on_seed1_best.pt"
    if not source.exists():
        raise FileNotFoundError(source)
    identity = dict(scenario=asdict(spec), protocol=settings(), source_sha256=base._sha(source))
    signature = base._signature(identity)
    old = base._read(folder/"training_identity.json")
    if old and old.get("signature") != signature:
        raise RuntimeError("Continuation protocol changed; preserve this run and choose a separate output directory.")
    base._json(folder/"training_identity.json", dict(signature=signature, **identity))
    try:
        for stage in (1,2):
            target = folder/f"stage{stage}"
            cfg = stage_config(stage)
            complete_path = target/"ppo_on_seed1_complete.json"
            receipt = base._read(complete_path)
            if not receipt:
                base._json(status,dict(status="training",stage=stage,scenario=spec.id,updated=base._now()))
                base._configure_trainer(spec,target,SEED)
                latest = target/"ppo_on_seed1_latest.pt"
                # An interrupted stage can continue from its most recent saved update.
                resume = latest if latest.exists() else source
                sibling_best = target/"ppo_on_seed1_best.pt"
                receipt = train_ppo(cfg,resume,target,scenario=spec.id,
                                   source_best_checkpoint=sibling_best if sibling_best.exists() else best_source,
                                   early_stop=True)
            source = target/"ppo_on_seed1_latest.pt"
            best_source = target/"ppo_on_seed1_best.pt"
            if _stabilized(receipt) or stage == 2:
                break
            print(f"{spec.id}: stage 1 reached budget without stabilization; extending to {MAX_TARGET:,}.",flush=True)
        selected = torch.load(best_source,map_location="cpu",weights_only=False)
        selected_at = int(selected["transitions"])
        actual = int(receipt["actual_transitions"])
        base._json(folder/"training_receipt.json",dict(status="complete",checkpoint=str(best_source),
                   actual_transitions=actual,best_checkpoint_transitions=selected_at,
                   stabilized=_stabilized(receipt),receipt=receipt))
        del selected
        expected_eval = dict(checkpoint_sha256=base._sha(best_source),paths=EVALUATION_PATHS,
                             evaluation_seed=783000000,simulation_dt=base.SIMULATION_DT,
                             decision_dt=base.DECISION_DT,proposal_slots=base.PROPOSAL_SLOTS)
        old_eval = base._read(folder/"evaluation_identity.json")
        required = [folder/"evaluation"/f"{start}{suffix}.npz" for start in ("AI","Human") for suffix in ("","_trace")]
        if old_eval != expected_eval or not all(p.exists() for p in required):
            base._json(status,dict(status="evaluating",stage=stage,scenario=spec.id,updated=base._now()))
            gc.collect();torch.cuda.empty_cache()
            ev = base.evaluate_configuration(spec,best_source,folder/"evaluation",paths=EVALUATION_PATHS,batch=1024)
            ev.update(training_transitions=int(cfg.transitions),cumulative_training_ceiling=int(cfg.transitions),
                      actual_training_transitions=actual,best_checkpoint_transitions=selected_at,
                      adaptive_training=True,stabilized=_stabilized(receipt))
            base._json(folder/"evaluation"/"receipt.json",ev)
            base._json(folder/"evaluation_identity.json",expected_eval)
        base._json(status,dict(status="complete",stage=stage,scenario=spec.id,updated=base._now(),
                   actual_transitions=actual,best_checkpoint_transitions=selected_at,stabilized=_stabilized(receipt)))
    except BaseException as exc:
        base._json(status,dict(status="failed",scenario=spec.id,updated=base._now(),error=str(exc)))
        raise


def convergence_summary():
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows=[]
    fig,axes=plt.subplots(4,4,figsize=(16,12),layout="constrained")
    for ax,spec in zip(axes.flat,SCENARIOS):
        files=sorted((RUNS/spec.id).glob("stage*/ppo_on_seed1_training.json"))
        data=base._read(files[-1]) if files else None
        if not data:
            ax.set_title(spec.label+" (pending)");continue
        history=data["history"]
        final=history[-1]
        receipt=base._read(RUNS/spec.id/"training_receipt.json") or {}
        diag=final.get("plateau",{})
        rows.append(dict(scenario=spec.id,actual_transitions=data["actual_transitions"],
                         best_checkpoint_transitions=data["best_checkpoint_transitions"],
                         best_development_objective=data["best_validation_mean"],
                         final_development_objective=final["validation"]["mean"],
                         stabilized=bool(receipt.get("stabilized",False)),
                         stop_reason=data.get("stop_reason","running"),
                         objective_window_range=diag.get("mean_range"),
                         last_check_improvement=final["validation"]["mean"]-history[-2]["validation"]["mean"]))
        x=[r["transitions"]/1e6 for r in history]
        ax.plot(x,[r["validation"]["mean"] for r in history],label="Mean",lw=1.8)
        ax.plot(x,[r["validation_AI"]["mean"] for r in history],label="AI start",alpha=.6)
        ax.plot(x,[r["validation_Human"]["mean"] for r in history],label="Human start",alpha=.6)
        ax.axvline(1.048576,c="gray",ls="--",lw=.8)
        ax.set_title(spec.label,fontsize=9);ax.set_xlabel("Cumulative transitions (million)")
        ax.grid(alpha=.2)
    for ax in list(axes.flat)[len(SCENARIOS):]:ax.set_visible(False)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle("Filtered Hawkes-PPO: development objectives through continuation\nDashed line: end of the one-million-transition pilot")
    reports=OUTPUT_ROOT/"reports";reports.mkdir(parents=True,exist_ok=True)
    fig.savefig(reports/"training_progress.png",dpi=160);plt.close(fig)
    table=pd.DataFrame(rows);table.to_csv(reports/"convergence_summary.csv",index=False)
    return table


def build_results():
    import pandas as pd
    import numpy as np
    from . import reporting
    artifacts=reporting.build_report(root=OUTPUT_ROOT,allow_variable_training_budgets=True)
    convergence=convergence_summary()
    before=pd.read_csv(base.OUTPUT_ROOT/"reports"/"metrics.csv")
    after=pd.read_csv(OUTPUT_ROOT/"reports"/"metrics.csv")
    metrics=["human_time_pct","human_effort","switches","total_incidents","burst_probability","terminal_quality","objective"]
    compared=before[["scenario","initial_regime",*metrics]].merge(after[["scenario","initial_regime",*metrics]],on=["scenario","initial_regime"],suffixes=("_pilot","_continued"))
    for metric in metrics:compared[metric+"_change"]=compared[metric+"_continued"]-compared[metric+"_pilot"]
    compared.to_csv(OUTPUT_ROOT/"reports"/"pilot_comparison.csv",index=False)
    # Matched held-out random streams allow paired policy-improvement intervals.
    improvements=[]
    for spec in SCENARIOS:
        for start in ("AI","Human"):
            with np.load(base.RUNS/spec.id/"evaluation"/f"{start}.npz") as a, np.load(RUNS/spec.id/"evaluation"/f"{start}.npz") as b:
                d=b["value"].astype(float)-a["value"].astype(float)
                se=d.std(ddof=1)/np.sqrt(len(d))
                improvements.append(dict(scenario=spec.id,initial_regime=start,objective_improvement=d.mean(),
                                         low90=d.mean()-1.6448536269514722*se,high90=d.mean()+1.6448536269514722*se,n=len(d)))
    pd.DataFrame(improvements).to_csv(OUTPUT_ROOT/"reports"/"paired_objective_improvement.csv",index=False)
    base._json(OUTPUT_ROOT/"results_receipt.json",dict(status="complete",updated=base._now(),
               stabilized_configurations=int(convergence.stabilized.sum()),total_configurations=len(convergence),artifacts=artifacts))
    return convergence


def run_study(scenario_ids=None,max_parallel=PARALLEL_JOBS,build_reports=True):
    base.preflight()
    specs=SCENARIOS if scenario_ids is None else [get_scenario(s) for s in scenario_ids]
    base._json(OUTPUT_ROOT/"study_settings.json",settings())
    base._json(OUTPUT_ROOT/"configurations.json",[asdict(s) for s in SCENARIOS])
    pending=[]
    for spec in specs:
        state=base._read(RUNS/spec.id/"status.json") or {}
        if state.get("status")!="complete":pending.append(spec)
    active={};samples=[];last_update=0.
    try:
        while pending or active:
            while pending and len(active)<max_parallel:
                spec=pending.pop(0);folder=RUNS/spec.id;folder.mkdir(parents=True,exist_ok=True)
                stream=(folder/"worker.log").open("a",encoding="utf-8")
                env=os.environ.copy();env.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",PYTHONUNBUFFERED="1")
                process=subprocess.Popen([sys.executable,"-m","detailed_analysis.continuation","worker","--scenario",spec.id],cwd=base.REPO,env=env,
                                         stdout=stream,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                active[spec.id]=(process,stream)
                print("Started "+spec.id,flush=True)
            for sid,(process,stream) in list(active.items()):
                if process.poll() is None:continue
                stream.close();del active[sid]
                if process.returncode:
                    tail=(RUNS/sid/"worker.log").read_text(encoding="utf-8",errors="replace")[-3000:]
                    raise RuntimeError(sid+" failed:\n"+tail)
                print("Completed "+sid,flush=True)
            if time.monotonic()-last_update>=20:
                gpu=base._gpu_sample();sample=dict(timestamp=base._now(),active=list(active),**gpu);samples.append(sample)
                details=[]
                for sid in active:
                    files=sorted((RUNS/sid).glob("stage*/ppo_on_seed1_training.json"))
                    progress=base._read(files[-1]) if files else {}
                    details.append(f"{sid}: {progress.get('actual_transitions',1048576):,}")
                print(f"GPU {gpu.get('utilization','?')}%, free {gpu.get('free_mib','?')} MiB | "+" | ".join(details),flush=True)
                base._json(OUTPUT_ROOT/"gpu_monitor.json",samples);last_update=time.monotonic()
            if active:time.sleep(1)
    except BaseException:
        base._stop(list(active.values()))
        raise
    if build_reports and all((base._read(RUNS/s.id/"status.json") or {}).get("status")=="complete" for s in SCENARIOS):
        return build_results()
    return convergence_summary()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("run","worker","report"))
    parser.add_argument("--scenario")
    args=parser.parse_args()
    if args.command=="worker":worker(args.scenario)
    elif args.command=="report":print(build_results().to_string(index=False))
    else:print(run_study().to_string(index=False))


if __name__=="__main__":main()
