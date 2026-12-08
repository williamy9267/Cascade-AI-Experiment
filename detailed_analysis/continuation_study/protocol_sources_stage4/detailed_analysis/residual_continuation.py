"""One transparent residual finishing extension for the remaining robustness case.

The additional cumulative ceiling is 8,388,608. Effective learning rates and all
objective/behavior stopping criteria stay unchanged. No other case is modified.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc

from . import continuation, finishing
from . import workflow as base
from .continuation_trainer import BEHAVIOR_LIMITS, train_ppo
from .specs import get_scenario

SCENARIO_ID = 'cross_exc150_cost075'
PREVIOUS_CAP = 6_291_456
RESIDUAL_CAP = 8_388_608


def stage_config():
    cfg=finishing.stage_config()
    cfg.transitions=RESIDUAL_CAP
    cfg.minimum_transitions=PREVIOUS_CAP
    return cfg


def run():
    """Continue only the completed, unresolved high-excitation/cheap-Human case."""
    import torch
    spec=get_scenario(SCENARIO_ID)
    folder=continuation.RUNS/spec.id
    statusfile=folder/'status.json'
    state=base._read(statusfile) or {}
    prior=base._read(folder/'training_receipt.json') or {}
    if state.get('status')!='complete' or prior.get('status')!='complete':
        raise RuntimeError('Residual continuation requires the selected case to have completed its previous training and evaluation')
    if state.get('stabilized') or prior.get('stabilized'):
        raise RuntimeError('The selected case is already stabilized; no residual extension is needed')
    source=folder/'stage3'/'ppo_on_seed1_latest.pt'
    source_best=folder/'stage3'/'ppo_on_seed1_best.pt'
    if not source.exists() or not source_best.exists():
        raise FileNotFoundError('Completed stage3 latest and best checkpoints are required')
    cfg=stage_config()
    target=folder/'stage4'
    protocol=dict(scenario=asdict(spec),adaptive_decision=True,
        reason='Residual terminal-project-quality drift remained after stage3; its final window passed but two consecutive windows were not yet obtained',
        previous_cumulative_ceiling=PREVIOUS_CAP,new_cumulative_ceiling=RESIDUAL_CAP,
        additional_maximum_transitions=RESIDUAL_CAP-PREVIOUS_CAP,
        training_config=asdict(cfg),method='Hawkes-PPO',filters=True,public_history_features=40,
        effective_actor_lr=cfg.actor_lr*.1,effective_critic_lr=cfg.critic_lr*.1,
        learning_rate_restart=False,thresholds_unchanged=True,
        stopping=dict(checks=cfg.plateau_checks,consecutive_windows=2,
            objective_mean_range=cfg.plateau_mean_range,objective_each_start_range=cfg.plateau_start_range,
            behavior_ranges=BEHAVIOR_LIMITS.copy()),
        source_checkpoint=str(source),source_sha256=base._sha(source),
        source_best_checkpoint=str(source_best),source_best_sha256=base._sha(source_best),
        source_hashes={name:base._sha(base.ROOT/name) for name in
            ('residual_continuation.py','continuation_trainer.py','environment.py','specs.py')},
        preservation='All earlier checkpoints/history remain intact and the earlier objective-best checkpoint is retained unless improved',
        interpretation='Empirical development stabilization only; retain an unresolved status if the unchanged criterion fails at the new cap')
    signature=base._signature(protocol)
    old=base._read(target/'residual_identity.json')
    if old and old.get('signature')!=signature:
        raise RuntimeError('Residual protocol changed; preserve the existing stage4 before running a different version')
    base._json(target/'residual_identity.json',dict(signature=signature,**protocol))
    base._json(continuation.OUTPUT_ROOT/'residual_terminal_quality_drift.json',dict(updated=base._now(),**protocol))
    try:
        receipt=base._read(target/'ppo_on_seed1_complete.json')
        if receipt is None:
            base._json(statusfile,dict(status='finishing_training',stage=4,scenario=spec.id,updated=base._now(),
                finishing_extension=True,residual_extension=True,cumulative_training_ceiling=RESIDUAL_CAP))
            base._configure_trainer(spec,target,continuation.SEED)
            latest=target/'ppo_on_seed1_latest.pt'
            best=target/'ppo_on_seed1_best.pt'
            receipt=train_ppo(cfg,latest if latest.exists() else source,target,scenario=spec.id,
                source_best_checkpoint=best if best.exists() else source_best,early_stop=True)
        best=target/'ppo_on_seed1_best.pt'
        selected=torch.load(best,map_location='cpu',weights_only=False)
        if selected['config'].get('method')!='ppo' or not selected['config'].get('filters'):
            raise RuntimeError('Selected residual checkpoint is not filtered Hawkes-PPO')
        actual=int(receipt['actual_transitions'])
        selected_at=int(selected['transitions'])
        stabilized=continuation._stabilized(receipt)
        extension=dict(previous_cumulative_ceiling=PREVIOUS_CAP,new_cumulative_ceiling=RESIDUAL_CAP,
            thresholds_unchanged=True,learning_rate_restart=False,effective_actor_lr=cfg.actor_lr*.1,
            effective_critic_lr=cfg.critic_lr*.1,reason=protocol['reason'])
        base._json(folder/'training_receipt.json',dict(status='complete',stage=4,checkpoint=str(best),
            actual_transitions=actual,best_checkpoint_transitions=selected_at,stabilized=stabilized,
            cumulative_training_ceiling=RESIDUAL_CAP,residual_extension=extension,receipt=receipt))
        del selected
        expected=dict(checkpoint_sha256=base._sha(best),paths=continuation.EVALUATION_PATHS,
            evaluation_seed=783000000,simulation_dt=base.SIMULATION_DT,
            decision_dt=base.DECISION_DT,proposal_slots=base.PROPOSAL_SLOTS)
        required=[folder/'evaluation'/f'{start}{suffix}.npz' for start in ('AI','Human') for suffix in ('','_trace')]
        ev=base._read(folder/'evaluation'/'receipt.json')
        if base._read(folder/'evaluation_identity.json')!=expected or not all(p.exists() for p in required) or ev is None:
            base._json(statusfile,dict(status='evaluating',stage=4,scenario=spec.id,updated=base._now(),
                residual_extension=True,cumulative_training_ceiling=RESIDUAL_CAP))
            gc.collect()
            torch.cuda.empty_cache()
            ev=base.evaluate_configuration(spec,best,folder/'evaluation',paths=continuation.EVALUATION_PATHS,batch=1024)
        ev.update(training_transitions=RESIDUAL_CAP,actual_training_transitions=actual,
            best_checkpoint_transitions=selected_at,cumulative_training_ceiling=RESIDUAL_CAP,
            adaptive_training=True,stabilized=stabilized,residual_extension=extension)
        base._json(folder/'evaluation'/'receipt.json',ev)
        base._json(folder/'evaluation_identity.json',expected)
        base._json(statusfile,dict(status='complete',stage=4,scenario=spec.id,updated=base._now(),
            actual_transitions=actual,best_checkpoint_transitions=selected_at,stabilized=stabilized,
            cumulative_training_ceiling=RESIDUAL_CAP,residual_extension=True))
        return receipt
    except BaseException as exc:
        base._json(statusfile,dict(status='failed',stage=4,scenario=spec.id,updated=base._now(),
            residual_extension=True,error=str(exc)))
        raise


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('run',))
    parser.parse_args()
    receipt=run()
    print('Residual extension completed:',receipt['actual_transitions'],receipt['stop_reason'],flush=True)


if __name__=='__main__':
    main()
