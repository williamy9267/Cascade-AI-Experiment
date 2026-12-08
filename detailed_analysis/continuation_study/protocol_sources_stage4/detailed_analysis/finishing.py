"""One bounded finishing extension for policies with residual development drift.

Original fast results and stages 1/2 stay intact. Stage 3 adds at most 1,048,576
transitions with unchanged discretization, filtered PPO, and stopping tolerances.
It does not weaken criteria or force a claim of convergence at the new cap.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import os
from pathlib import Path
import subprocess
import sys
import time

from . import continuation
from . import workflow as base
from .continuation_trainer import BEHAVIOR_LIMITS, train_ppo
from .specs import SCENARIOS, get_scenario

OUTPUT_ROOT = continuation.OUTPUT_ROOT
RUNS = continuation.RUNS
ORIGINAL_CAP = continuation.MAX_TARGET
FINISHING_CAP = 6_291_456
MAX_PARALLEL = 5


def stage_config():
    cfg = continuation.stage_config(2)
    cfg.transitions = FINISHING_CAP
    cfg.minimum_transitions = ORIGINAL_CAP
    # The old decay milestones remain behind the source checkpoint. Thus the
    # continued learning rates are actor=1e-5 and critic=2e-5 throughout stage 3.
    return cfg


def settings(scenario_ids=None):
    cfg = stage_config()
    return dict(reason="Additional bounded budget for residual development drift after the initial continuation ceiling",
                adaptive_decision=True, original_cumulative_cap=ORIGINAL_CAP,
                new_cumulative_cap=FINISHING_CAP, additional_maximum_transitions=FINISHING_CAP-ORIGINAL_CAP,
                method="Hawkes-PPO", filters=True, public_history_features=40, training_seeds=1,
                scenario_ids=scenario_ids, training_config=asdict(cfg),
                simulation_dt=base.SIMULATION_DT, decision_dt=base.DECISION_DT,
                proposal_slots=base.PROPOSAL_SLOTS,
                effective_actor_lr=cfg.actor_lr*.1, effective_critic_lr=cfg.critic_lr*.1,
                learning_rate_restart=False, frozen_policy=False,
                thresholds_unchanged=True,
                stopping=dict(checks=cfg.plateau_checks, required_consecutive_windows=2,
                    objective_mean_range=cfg.plateau_mean_range,
                    objective_each_start_range=cfg.plateau_start_range, behavior_ranges=BEHAVIOR_LIMITS.copy()),
                interpretation="Empirical development stability; no certified optimum; report any failure at the new cap",
                environment_reset="Same documented fresh balanced episode continuation as stages 1/2",
                source_hashes={name:base._sha(base.ROOT/name) for name in
                    ("finishing.py","continuation_trainer.py","environment.py","specs.py")})


def _state(spec):
    return base._read(RUNS/spec.id/"status.json") or {}


def _select(scenario_ids):
    specs=list(SCENARIOS) if scenario_ids is None else [get_scenario(s) for s in scenario_ids]
    if not specs or len({s.id for s in specs})!=len(specs):
        raise ValueError("Select a nonempty list of unique configurations")
    if scenario_ids is None:
        unfinished=[s.id for s in SCENARIOS if _state(s).get("status")!="complete"]
        if unfinished:
            raise RuntimeError("Wait for all 13 main runs to complete before default finishing: "+", ".join(unfinished))
    pending=[]
    for spec in specs:
        folder=RUNS/spec.id
        state=_state(spec)
        receipt=base._read(folder/"training_receipt.json") or {}
        # Explicit selection may resume an interrupted finishing worker, but can
        # never take over an incomplete or active main-stage configuration.
        finishing_retry=bool(state.get("finishing_extension")) and state.get("status") in ("interrupted","failed")
        if state.get("status")!="complete" and not finishing_retry:
            raise RuntimeError(spec.id+" is not a completed main run or an interrupted finishing run")
        if receipt.get("status")!="complete":
            raise RuntimeError(spec.id+" lacks a complete main training receipt")
        if receipt.get("stabilized"):
            continue
        if (folder/"stage3"/"ppo_on_seed1_complete.json").exists() and state.get("status")=="complete":
            # The single declared extension has already been used. Do not start
            # an unbounded sequence of retries just because a criterion failed.
            continue
        if not (folder/"stage2"/"ppo_on_seed1_latest.pt").exists():
            raise FileNotFoundError(folder/"stage2"/"ppo_on_seed1_latest.pt")
        pending.append(spec)
    return pending


def worker(scenario_id):
    import torch
    spec=get_scenario(scenario_id)
    folder=RUNS/spec.id
    statusfile=folder/"status.json"
    prior=base._read(folder/"training_receipt.json") or {}
    state=_state(spec)
    retry=bool(state.get("finishing_extension")) and state.get("status") in ("interrupted","failed")
    if state.get("status")!="complete" and not retry:
        raise RuntimeError("Finishing worker requires a completed main run and no active worker for "+spec.id)
    if prior.get("status")!="complete":
        raise RuntimeError("The main training run must be complete before finishing")
    if prior.get("stabilized"):
        print(spec.id+": already stabilized; skipped",flush=True)
        return prior
    source=folder/"stage2"/"ppo_on_seed1_latest.pt"
    source_best=folder/"stage2"/"ppo_on_seed1_best.pt"
    if not source.exists() or not source_best.exists():
        raise FileNotFoundError("Stage 2 latest and best checkpoints are both required for "+spec.id)
    target=folder/"stage3"
    cfg=stage_config()
    protocol=settings()
    identity=dict(scenario=asdict(spec),protocol=protocol,source_sha256=base._sha(source),
                  source_best_sha256=base._sha(source_best))
    signature=base._signature(identity)
    old=base._read(target/"finishing_identity.json")
    if old and old.get("signature")!=signature:
        raise RuntimeError("Finishing protocol changed; preserve the existing stage3 directory before a different study")
    base._json(target/"finishing_identity.json",dict(signature=signature,**identity))
    try:
        receipt=base._read(target/"ppo_on_seed1_complete.json")
        if receipt is None:
            base._json(statusfile,dict(status="finishing_training",stage=3,scenario=spec.id,
                       finishing_extension=True,updated=base._now(),cumulative_training_ceiling=FINISHING_CAP))
            base._configure_trainer(spec,target,continuation.SEED)
            latest=target/"ppo_on_seed1_latest.pt"
            best=target/"ppo_on_seed1_best.pt"
            receipt=train_ppo(cfg,latest if latest.exists() else source,target,scenario=spec.id,
                              source_best_checkpoint=best if best.exists() else source_best,early_stop=True)
        best=target/"ppo_on_seed1_best.pt"
        selected=torch.load(best,map_location="cpu",weights_only=False)
        if selected['config'].get('method')!='ppo' or not selected['config'].get('filters'):
            raise RuntimeError("Selected finishing checkpoint is not filtered Hawkes-PPO")
        actual=int(receipt["actual_transitions"])
        selected_at=int(selected["transitions"])
        stabilized=continuation._stabilized(receipt)
        extension=dict(original_cumulative_cap=ORIGINAL_CAP,new_cumulative_cap=FINISHING_CAP,
                       thresholds_unchanged=True,effective_actor_lr=cfg.actor_lr*.1,
                       effective_critic_lr=cfg.critic_lr*.1,learning_rate_restart=False)
        base._json(folder/"training_receipt.json",dict(status="complete",stage=3,checkpoint=str(best),
                   actual_transitions=actual,best_checkpoint_transitions=selected_at,stabilized=stabilized,
                   cumulative_training_ceiling=FINISHING_CAP,finishing_extension=extension,receipt=receipt))
        del selected
        expected=dict(checkpoint_sha256=base._sha(best),paths=continuation.EVALUATION_PATHS,
                      evaluation_seed=783000000,simulation_dt=base.SIMULATION_DT,
                      decision_dt=base.DECISION_DT,proposal_slots=base.PROPOSAL_SLOTS)
        required=[folder/"evaluation"/f"{start}{suffix}.npz" for start in ("AI","Human") for suffix in ("","_trace")]
        old_eval=base._read(folder/"evaluation_identity.json")
        ev=base._read(folder/"evaluation"/"receipt.json")
        if old_eval!=expected or not all(p.exists() for p in required) or ev is None:
            base._json(statusfile,dict(status="evaluating",stage=3,scenario=spec.id,finishing_extension=True,
                       updated=base._now(),cumulative_training_ceiling=FINISHING_CAP))
            gc.collect()
            torch.cuda.empty_cache()
            ev=base.evaluate_configuration(spec,best,folder/"evaluation",paths=continuation.EVALUATION_PATHS,batch=1024)
        ev.update(training_transitions=FINISHING_CAP,actual_training_transitions=actual,best_checkpoint_transitions=selected_at,
                  cumulative_training_ceiling=FINISHING_CAP,adaptive_training=True,
                  stabilized=stabilized,finishing_extension=extension)
        base._json(folder/"evaluation"/"receipt.json",ev)
        base._json(folder/"evaluation_identity.json",expected)
        base._json(statusfile,dict(status="complete",stage=3,scenario=spec.id,updated=base._now(),
                   actual_transitions=actual,best_checkpoint_transitions=selected_at,stabilized=stabilized,
                   cumulative_training_ceiling=FINISHING_CAP,finishing_extension=True))
        return receipt
    except BaseException as exc:
        base._json(statusfile,dict(status="failed",scenario=spec.id,stage=3,updated=base._now(),
                   finishing_extension=True,error=str(exc)))
        raise


def run_study(scenario_ids=None,max_parallel=MAX_PARALLEL,build_reports=False):
    """Finish only unresolved completed configurations; never launch on import."""
    if isinstance(max_parallel,bool) or not isinstance(max_parallel,int) or not 1<=max_parallel<=MAX_PARALLEL:
        raise ValueError("max_parallel must be an integer from 1 to 5")
    pending=_select(scenario_ids)
    saved=base._read(OUTPUT_ROOT/"finishing_settings.json") or {}
    selected=set(saved.get("scenario_ids") or [])|{s.id for s in pending}
    protocol=settings([s.id for s in SCENARIOS if s.id in selected])
    protocol["invocations"]=saved.get("invocations",[])+[dict(timestamp=base._now(),
        requested_scenarios=scenario_ids,selected_unresolved_scenarios=[s.id for s in pending])]
    base._json(OUTPUT_ROOT/"finishing_settings.json",protocol)
    if not pending:
        print("No unresolved configurations remain eligible for this bounded finishing extension.",flush=True)
        return continuation.build_results() if build_reports else continuation.convergence_summary()
    base.preflight()
    active={}
    samples=[]
    last_update=0.
    print(f"Starting bounded finishing for {[s.id for s in pending]}; ceiling {FINISHING_CAP:,}; criteria unchanged.",flush=True)
    try:
        while pending or active:
            while pending and len(active)<max_parallel:
                spec=pending.pop(0)
                folder=RUNS/spec.id
                stream=(folder/"finishing_worker.log").open("a",encoding="utf-8")
                env=os.environ.copy()
                env.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",PYTHONUNBUFFERED="1")
                try:
                    process=subprocess.Popen([sys.executable,"-m","detailed_analysis.finishing","worker","--scenario",spec.id],
                        cwd=base.REPO,env=env,stdout=stream,stderr=subprocess.STDOUT,
                        creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
                except BaseException:
                    stream.close()
                    raise
                active[spec.id]=(process,stream)
                print("Started finishing "+spec.id,flush=True)
            for sid,(process,stream) in list(active.items()):
                if process.poll() is None:continue
                stream.close()
                del active[sid]
                if process.returncode:
                    tail=(RUNS/sid/"finishing_worker.log").read_text(encoding="utf-8",errors="replace")[-3000:]
                    raise RuntimeError(sid+" finishing failed:\n"+tail)
                print("Completed finishing "+sid,flush=True)
            if time.monotonic()-last_update>=20:
                gpu=base._gpu_sample()
                samples.append(dict(timestamp=base._now(),active=list(active),**gpu))
                details=[]
                for sid in active:
                    log=base._read(RUNS/sid/"stage3"/"ppo_on_seed1_training.json") or {}
                    details.append(f"{sid}: {log.get('actual_transitions',ORIGINAL_CAP):,}")
                print(f"GPU {gpu.get('utilization','?')}% | "+" | ".join(details),flush=True)
                base._json(OUTPUT_ROOT/"finishing_gpu_monitor.json",samples)
                last_update=time.monotonic()
            if active:time.sleep(1)
    except BaseException:
        base._stop(list(active.values()))
        for sid in active:
            base._json(RUNS/sid/"status.json",dict(status="interrupted",stage=3,scenario=sid,
                       finishing_extension=True,updated=base._now(),note="Finishing retains latest checkpoint and can resume by explicit scenario selection"))
        raise
    return continuation.build_results() if build_reports else continuation.convergence_summary()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("run","worker"))
    parser.add_argument("--scenario",action="append")
    parser.add_argument("--max-parallel",type=int,default=MAX_PARALLEL)
    parser.add_argument("--build-reports",action="store_true")
    args=parser.parse_args()
    if args.command=="worker":
        if not args.scenario or len(args.scenario)!=1:
            parser.error("worker requires exactly one --scenario")
        worker(args.scenario[0])
    else:
        print(run_study(args.scenario,args.max_parallel,args.build_reports).to_string(index=False))


if __name__=="__main__":
    main()
