"""Original-grid PPO stability appendix with full checkpoint-state restoration.

This separate module preserves frozen matched-budget results. It continues both
filter settings by the same additional budget using the original PPO update
loop and final learning-rate floor. Simulator state and all RNG streams are
restored; no episode reset or grid/proposal changes are made.
"""
from __future__ import annotations

from dataclasses import asdict
import copy
import json
import math
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
from torch import nn

from cascade_ai import native
from cascade_ai.networks import GaussianActor, RegimeNet, Policy, feature, physical
from cascade_ai.native import compute_gae, explained_variance, lr_multiplier, statistics

BEHAVIOR_LIMITS = dict(human_fraction=.02, human_effort=.02, switches=.10, incidents=.15, x=.03)


def behavior_metrics(result):
    exposure = float(result['human_time'].sum())
    return dict(human_fraction=float(result['human_fraction'].mean()),
                human_effort=float(result['human_e'].sum())/exposure if exposure > 0 else None,
                switches=float(result['switches'].mean()),
                incidents=float((result['state_events']+result['action_events']).mean()),
                x=float(result['x'].mean()))


def plateau_status(history, cfg):
    """Two passing objective+behavior windows; this is empirical stability only."""
    result=native.plateau_status(history,cfg)
    result.update(objective_passed=result['stop'],window_passed=False,stop=False,
                  behavior_limits=BEHAVIOR_LIMITS.copy(),behavior_ranges={},consecutive_passes=0,
                  required_consecutive_passes=2)
    rows=history[-cfg.plateau_checks:]
    if not result['eligible'] or any('behavior_AI' not in r or 'behavior_Human' not in r for r in rows):
        result['eligible']=False
        return result
    stable=True
    for label in ('AI','Human'):
        ranges={}
        for name,limit in BEHAVIOR_LIMITS.items():
            values=[r['behavior_'+label].get(name) for r in rows]
            if any(v is None or not math.isfinite(v) for v in values):
                ranges[name]=None
                stable=False
            else:
                ranges[name]=max(values)-min(values)
                stable=stable and ranges[name] < limit
        result['behavior_ranges'][label]=ranges
    result['window_passed']=bool(result['objective_passed'] and stable)
    if result['window_passed']:
        count=1
        for row in reversed(history[:-1]):
            if not row.get('plateau',{}).get('window_passed',False):break
            count+=1
        result['consecutive_passes']=count
        result['stop']=count>=2
    return result


def _restore_global_rng(pack, device):
    rng=pack['rng']
    random.setstate(rng['python'])
    np.random.set_state(rng['numpy'])
    torch.set_rng_state(rng['torch_cpu'].cpu())
    if str(device).startswith('cuda') and rng.get('torch_cuda') is not None:
        states=[state.cpu() for state in rng['torch_cuda']]
        if len(states) != torch.cuda.device_count():
            raise ValueError('Checkpoint CUDA RNG device count differs from this machine')
        torch.cuda.set_rng_state_all(states)


def train_ppo(cfg, source_checkpoint, output_dir, *, scenario=None, early_stop=True,
              validation_seed=None, environment_seed=None, source_best_checkpoint=None):
    """Continue original PPO to cumulative cfg.transitions using native physical core.

    Architectural and PPO sampling settings must match the source. Learning
    rates and absolute decay/budget/validation milestones can be changed. Each
    invocation preserves model/optimizer/simulator state and all RNG streams.
    Output uses original ppo_on/off_seedN_{best,latest,...} names in separate folders.
    """
    if cfg.method!='ppo' or cfg.mode!='switching':
        raise ValueError('Continuation requires original PPO in switching mode')
    if cfg.worlds%2 or cfg.transitions%cfg.worlds:
        raise ValueError('Use even worlds and a transition target divisible by worlds')
    block=cfg.worlds*cfg.rollout
    if cfg.validate_every%block or cfg.matched_transitions%block:
        raise ValueError('Validation and LR milestones must align with complete PPO rollouts')
    if cfg.decay_end<=cfg.matched_transitions:
        raise ValueError('decay_end must exceed matched_transitions')
    source=Path(source_checkpoint).resolve()
    OUT=Path(output_dir).resolve()
    pack=torch.load(source,map_location='cpu',weights_only=False)
    previous=pack['config']
    immutable=('method','filters','mode','seed','worlds','hidden','batch','rollout','epochs',
               'gae_lambda','gamma','reward_scale','entropy','dt','decision_dt','validation_worlds')
    for name in immutable:
        if getattr(cfg,name)!=previous[name]:
            raise ValueError('Continuation changes preserved setting: '+name)
    current=int(pack['transitions'])
    if cfg.transitions<=current:
        raise ValueError('Cumulative target must exceed source checkpoint transitions')
    if current%block:
        raise ValueError('Source checkpoint must end at a PPO rollout boundary')
    if source_best_checkpoint is None:
        candidate=source.with_name(native.key(cfg)+'_best.pt')
        source_best=candidate if candidate.exists() else source
    else:
        source_best=Path(source_best_checkpoint).resolve()
    best_pack=torch.load(source_best,map_location='cpu',weights_only=False)
    best=float(pack.get('best_validation_mean',-float('inf')))
    best_at=int(pack.get('best_checkpoint_transitions',current))
    if int(best_pack['transitions']) != best_at:
        raise ValueError('Source best checkpoint does not match best_checkpoint_transitions')
    if best_pack['config'].get('seed') != cfg.seed or bool(best_pack['config'].get('filters')) != cfg.filters:
        raise ValueError('Source best checkpoint is incompatible')
    initial_transitions=current
    env_seed=760000000+cfg.seed
    if environment_seed is not None and environment_seed != env_seed:
        raise ValueError('Original environment seed must be preserved')
    if cfg.dt != .01 or cfg.decision_dt != .05:
        raise ValueError('Original fine grid must be preserved')
    dev_seed=int(validation_seed if validation_seed is not None else 761000000+cfg.seed)
    lineage=dict(source_checkpoint=str(source),source_sha256=native.sha(source),
                 source_best_checkpoint=str(source_best),source_best_sha256=native.sha(source_best),
                 source_transitions=current,source_training_seconds=float(pack.get('training_seconds',0)),
                 cumulative_target=cfg.transitions,scenario=scenario.id if hasattr(scenario,'id') else scenario,
                 continuation='actor, critic, Adam, global RNG, simulator raw47 filters/state/statistics and environment RNG restored',
                 exact_uninterrupted_resume=True,environment_reset=False,training_environment_seed=env_seed,
                 reason='Original tau=1 checkpoint contains all physical filter and simulator state; preserve fine grid and matched extra budget',
                 restored_optimizer_learning_rates=dict(actor=pack['actor_optimizer']['param_groups'][0]['lr'],
                     critic=pack['value_optimizer']['param_groups'][0]['lr']),
                 new_learning_rate_schedule=dict(actor_lr=cfg.actor_lr,critic_lr=cfg.critic_lr,
                     decay_start=cfg.matched_transitions,decay_end=cfg.decay_end),
                 objective_selection='maximum equal-weight AI/Human development mean; prior best retained',
                 prior_lineage=pack.get('continuation'))
    OUT.mkdir(parents=True,exist_ok=True)
    core=native.core
    hashes=native.frozen_hashes()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    actor=GaussianActor(cfg.hidden).to(cfg.device)
    value=RegimeNet(46,1,cfg.hidden,output_gain=1.).to(cfg.device)
    actor.load_state_dict(pack['actor'])
    value.load_state_dict(pack['value'])
    ao=torch.optim.Adam(actor.parameters(),lr=cfg.actor_lr,fused=str(cfg.device).startswith('cuda'))
    vo=torch.optim.Adam(value.parameters(),lr=cfg.critic_lr,fused=str(cfg.device).startswith('cuda'))
    ao.load_state_dict(pack['actor_optimizer'])
    vo.load_state_dict(pack['value_optimizer'])
    for optimizer in (ao,vo):
        for group in optimizer.param_groups:
            group['fused']=str(cfg.device).startswith('cuda')
    env=core.DynamicEnv(cfg.worlds,env_seed,cfg.dt,cfg.decision_dt,cfg.device,cfg.mode)
    saved=pack['environment']
    if saved['state'].shape != (cfg.worlds,47) or set(saved['stats']) != set(env.stats):
        raise ValueError('Saved original simulator schema differs')
    env.state=saved['state'].to(cfg.device).clone()
    env._initial=saved['initial'].to(cfg.device).clone()
    env.steps=int(saved['steps'])
    env.stats={k:v.to(cfg.device).clone() for k,v in saved['stats'].items()}
    env.invalid=saved['invalid'].to(cfg.device).clone()
    env.max_lambda=saved['max_lambda'].to(cfg.device).clone()
    for name in ('g_normal','g_prm','g_mark'):
        getattr(env,name).set_state(pack['rng']['environment'][name].cpu())
    env.check()
    raw=env.state
    policy=Policy(actor,cfg)
    _restore_global_rng(pack,cfg.device)
    history=copy.deepcopy(pack.get('history',[]))
    actor_updates=int(pack['optimizer_updates']['actor'])
    critic_updates=int(pack['optimizer_updates']['critic'])
    episode_starts=pack.get('episode_starts',dict(AI=0,Human=0)).copy()
    completed_episodes=pack.get('completed_episodes',dict(AI=0,Human=0)).copy()
    lineage['interrupted_episodes_at_boundary']={'AI':0,'Human':0}
    lineage['simulator_state_restored']=True
    lineage['restored_environment_steps']=env.steps
    lineage['restored_filter_coordinates']=40
    lineage['policy_filter_coordinates']=40 if cfg.filters else 0
    lineage['proposal_slots']=env.slots
    finite=torch.ones((),device=cfg.device,dtype=torch.bool)
    start=time.perf_counter()
    run_key=native.key(cfg)
    stop_reason='maximum_transition_budget'
    stop_diagnostic=None
    target_best=OUT/f'{run_key}_best.pt'
    if source_best.resolve()!=target_best.resolve():
        temp=target_best.with_suffix('.copy.tmp')
        shutil.copyfile(source_best,temp)
        temp.replace(target_best)
    native.dump(OUT/f'{run_key}_continuation.json',lineage)
    del best_pack,pack

    def save_checkpoint(which):
        environment={'state':env.state.clone(),'initial':env._initial.clone(),'steps':env.steps,
                     'stats':{k:v.clone() for k,v in env.stats.items()},'invalid':env.invalid.clone(),
                     'max_lambda':env.max_lambda.clone(),'proposal_slots':env.slots}
        if hasattr(env,'_physical_z'):
            environment['physical_z']=env._physical_z.clone()
        snapshot={'format_version':2,'actor':actor.state_dict(),'value':value.state_dict(),
                  'actor_optimizer':ao.state_dict(),'value_optimizer':vo.state_dict(),'rng':native.snapshot_rng(env),
                  'config':asdict(cfg),'history':history,'transitions':current,
                  'training_seconds':lineage['source_training_seconds']+time.perf_counter()-start,
                  'continuation_training_seconds':time.perf_counter()-start,
                  'best_validation_mean':best,'best_checkpoint_transitions':best_at,
                  'optimizer_updates':dict(actor=actor_updates,critic=critic_updates),
                  'episode_starts':episode_starts.copy(),'completed_episodes':completed_episodes.copy(),
                  'environment':environment,'frozen_hashes':hashes,'continuation':lineage}
        tmp=OUT/f'{run_key}_{which}.tmp'
        torch.save(snapshot,tmp)
        tmp.replace(OUT/f'{run_key}_{which}.pt')

    def validate(metrics):
        nonlocal best,best_at
        cpu_state=torch.get_rng_state()
        cuda_state=torch.cuda.get_rng_state_all() if str(cfg.device).startswith('cuda') else None
        results={}
        behaviors={}
        validities={}
        development_arrays={}
        try:
            for regime,label in [(1,'AI'),(0,'Human')]:
                ev=core.evaluate(policy,n=cfg.validation_worlds,seed=dev_seed,dt=cfg.dt,
                    decision_dt=cfg.decision_dt,device=cfg.device,mode='switching',initial_regime=regime)
                results[label]=statistics(ev['value'])
                behaviors[label]=behavior_metrics(ev)
                validities[label]=ev['validity']
                for field in ('value','human_fraction','human_time','human_e','switches','state_events','action_events','x'):
                    development_arrays[label+'_'+field]=ev[field].detach().cpu().numpy()
        finally:
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:torch.cuda.set_rng_state_all(cuda_state)
        development_file=OUT/'development_paths'/f'validation_{current}.npz'
        development_file.parent.mkdir(parents=True,exist_ok=True)
        temporary=development_file.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            np.savez_compressed(stream,**development_arrays)
        temporary.replace(development_file)
        row={'transitions':current,'development_paths_file':str(development_file),'seconds':lineage['source_training_seconds']+time.perf_counter()-start,
             'continuation_seconds':time.perf_counter()-start,
             'validation_AI':results['AI'],'validation_Human':results['Human'],
             'behavior_AI':behaviors['AI'],'behavior_Human':behaviors['Human'],'validation_validity':validities,
             'validation':{'mean':.5*(results['AI']['mean']+results['Human']['mean']),'weight_AI':.5,'weight_Human':.5},
             'mixture_mean':.5*(results['AI']['mean']+results['Human']['mean']),
             'actor_lr':ao.param_groups[0]['lr'],'critic_lr':vo.param_groups[0]['lr'],
             'episode_starts':episode_starts.copy(),'completed_episodes':completed_episodes.copy(),
             'actor_updates':actor_updates,'critic_updates':critic_updates,**metrics}
        if history and history[-1]['transitions']==current:
            history[-1].update(row)
            row=history[-1]
        else:
            history.append(row)
        row['plateau']=plateau_status(history,cfg)
        if row['validation']['mean']>best:
            best=row['validation']['mean']
            best_at=current
            save_checkpoint('best')
        save_checkpoint('latest')
        if current==cfg.matched_transitions:save_checkpoint('matched')
        native.dump(OUT/f'{run_key}_training.json',{'config':asdict(cfg),'history':history,
            'best_validation_mean':best,'best_checkpoint_transitions':best_at,'actual_transitions':current,
            'training_seconds':row['seconds'],'continuation_training_seconds':row['continuation_seconds'],
            'training_environment_seed':env_seed,'validation_seed':dev_seed,'continuation':lineage,
            'selection':'maximum equal-weight AI/Human development mean, including source best',
            'initialization':'continued actor/value/Adam, simulator state and all RNG; no episode reset',
            'episode_starts':episode_starts,'completed_episodes':completed_episodes,'frozen_hashes':hashes,
            'finite_gradients_and_losses':bool(finite),'optimizer_updates':dict(actor=actor_updates,critic=critic_updates),
            'status':'running','training_complete':False,
            'observation':'public t,X,I,Z40,counts,current AI h; Human h masked, E and nominal m absent',
            'reserved_confirmation_or_final_accessed':False})
        print(json.dumps({'model':run_key,**row}),flush=True)
        return row['plateau']

    # Backfill source-checkpoint behavior on the same development cohort.
    # Validation preserves global and simulator RNG; source files remain intact.
    source_development={label:history[-1]['validation_'+label]['mean'] for label in ('AI','Human')}
    validate({})
    source_development_error={label:abs(history[-1]['validation_'+label]['mean']-source_development[label])
                              for label in ('AI','Human')}
    if max(source_development_error.values())>1e-5:
        raise RuntimeError('Source checkpoint development objective does not reproduce: '+str(source_development_error))
    lineage['source_development_reproduction_max_abs_error']=source_development_error
    native.dump(OUT/f'{run_key}_continuation.json',lineage)
    while current<cfg.transitions:
        O=[];A=[];R=[];D=[];V=[];LP=[];NV=[]
        rollout_steps=min(cfg.rollout,(cfg.transitions-current)//cfg.worlds)
        for _ in range(rollout_steps):
            with torch.no_grad():
                obs=feature(raw,cfg.filters);act,lp,z=actor.sample(obs);val=value(obs).squeeze(-1)
                nxt,reward,done,info=env.step(physical(act))
                nextval=value(feature(nxt,cfg.filters)).squeeze(-1)
                O.append(obs);A.append(z);R.append(reward/cfg.reward_scale);D.append(done.float());V.append(val);LP.append(lp);NV.append(nextval)
                if bool(done.any()):
                    indices=env._initial[done,2];na=int((indices>.5).sum());nh=int((indices<.5).sum())
                    completed_episodes['AI']+=na;completed_episodes['Human']+=nh
                    episode_starts['AI']+=na;episode_starts['Human']+=nh
                    raw=env.reset_done(done)
                else:raw=nxt
            current+=cfg.worlds
        obs=torch.stack(O).flatten(0,1);z=torch.stack(A).flatten(0,1)
        rew,done,oldv,oldlp,nextv=map(torch.stack,(R,D,V,LP,NV))
        adv,ret=compute_gae(rew,done,oldv,nextv,cfg.gamma,cfg.gae_lambda)
        ret=ret.flatten().detach();adv=adv.flatten();adv=((adv-adv.mean())/(adv.std()+1e-8)).detach()
        oldlp=oldlp.flatten();oldv=oldv.flatten()
        # Maintain the initial learning rates through the specified decay-start milestone.
        multiplier=lr_multiplier(current,cfg)
        ao.param_groups[0]['lr']=cfg.actor_lr*multiplier;vo.param_groups[0]['lr']=cfg.critic_lr*multiplier
        actor_grad_max=torch.zeros((),device=cfg.device);value_grad_max=torch.zeros((),device=cfg.device)
        aloss_sum=torch.zeros((),device=cfg.device);vloss_sum=torch.zeros_like(aloss_sum);nb=0
        for _ in range(cfg.epochs):
            perm=torch.randperm(len(obs),device=cfg.device)
            for j in perm.split(cfg.batch):
                lp,ent=actor.log_prob(obs[j],z[j]);ratio=(lp-oldlp[j]).exp()
                actor_loss=-torch.minimum(ratio*adv[j],ratio.clamp(.8,1.2)*adv[j]).mean()-cfg.entropy*ent.mean()
                ao.zero_grad(set_to_none=True);actor_loss.backward()
                ag=nn.utils.clip_grad_norm_(actor.parameters(),1.);ao.step();actor_updates+=1
                pred=value(obs[j]).squeeze(-1);value_loss=.5*(pred-ret[j]).square().mean()
                vo.zero_grad(set_to_none=True);value_loss.backward()
                vg=nn.utils.clip_grad_norm_(value.parameters(),5.);vo.step();critic_updates+=1
                finite.logical_and_(torch.isfinite(actor_loss)&torch.isfinite(value_loss)&torch.isfinite(ag)&torch.isfinite(vg))
                actor_grad_max=torch.maximum(actor_grad_max,ag.detach());value_grad_max=torch.maximum(value_grad_max,vg.detach())
                aloss_sum+=actor_loss.detach();vloss_sum+=value_loss.detach();nb+=1
        if current%cfg.validate_every==0 or current==cfg.transitions or current==cfg.matched_transitions:
            if not bool(finite):raise RuntimeError('Nonfinite loss or gradient encountered')
            with torch.no_grad():
                currentlp=[];entropies=[]
                for j in torch.arange(len(obs),device=cfg.device).split(cfg.batch):
                    lp,en=actor.log_prob(obs[j],z[j]);currentlp.append(lp);entropies.append(en)
                newlp=torch.cat(currentlp);logratio=newlp-oldlp;rat=logratio.exp();ai=obs[:,2]>.5;hu=~ai
                metrics={'actor_loss':float(aloss_sum/nb),'critic_loss':float(vloss_sum/nb),
                    'approx_kl':float((rat-1-logratio).mean()),'sample_logprob_difference':float((-logratio).mean()),
                    'clip_fraction':float(((rat-1).abs()>.2).float().mean()),'entropy_gaussian':float(torch.cat(entropies).mean()),
                    'explained_variance':explained_variance(oldv,ret),'explained_variance_AI':explained_variance(oldv[ai],ret[ai]),
                    'explained_variance_Human':explained_variance(oldv[hu],ret[hu]),
                    'rollout_observations_AI':int(ai.sum()),'rollout_observations_Human':int(hu.sum()),
                    'actor_gradient_norm_max':float(actor_grad_max),'critic_gradient_norm_max':float(value_grad_max),
                    'finite_gradients_and_losses':bool(finite)}
            stop_diagnostic=validate(metrics)
            if early_stop and stop_diagnostic['stop']:
                stop_reason='development_stabilization'
                break
    if native.frozen_hashes()!=hashes:
        raise RuntimeError('Environment, network or nominal source changed during continuation')
    data=json.loads((OUT/f'{run_key}_training.json').read_text(encoding='utf-8'))
    elapsed=time.perf_counter()-start
    data.update(status='complete',training_complete=True,stop_reason=stop_reason,stop_diagnostic=stop_diagnostic,
                training_seconds=lineage['source_training_seconds']+elapsed,continuation_training_seconds=elapsed,
                validity=env.check(),source_sha256=native.sha(__file__))
    native.dump(OUT/f'{run_key}_training.json',data)
    receipt={'seed':cfg.seed,'passed':True,'actual_transitions':current,
             'additional_transitions':current-initial_transitions,'best_validation_mean':best,
             'best_checkpoint_transitions':best_at,'training_seconds':data['training_seconds'],
             'continuation_training_seconds':elapsed,'stop_reason':stop_reason,'stop_diagnostic':stop_diagnostic,
             'episode_starts':episode_starts,'completed_episodes':completed_episodes,
             'optimizer_updates':dict(actor=actor_updates,critic=critic_updates),
             'frozen_hashes':hashes,'source_sha256':native.sha(__file__),'continuation':lineage,
             'validity':data['validity'],'converged_by_prespecified_diagnostic':bool(stop_diagnostic and stop_diagnostic['stop']),
             'reserved_confirmation_or_final_accessed':False}
    native.dump(OUT/f'{run_key}_complete.json',receipt)
    return receipt


ROOT=Path(__file__).resolve().parents[1]
OUTPUT=ROOT/'paper_reports'/'original_comparison'/'extension'
TARGET=19_660_800


def worker(filters, *, smoke=False):
    """Run one method in its own process, fixed additional budget, then evaluate."""
    from cascade_ai import environment as base
    native.core=base
    base.configure_nominal(ROOT/'checkpoints/nominal/solution.npz')
    name='ppo_on' if filters else 'ppo_off'
    out=OUTPUT/('_smoke' if smoke else 'runs')/name
    source=ROOT/'checkpoints/rl'/f'{name}_seed1_best.pt'
    pack=torch.load(source,map_location='cpu',weights_only=False)
    cfg=native.Config(**pack['config']);cfg.device='cuda'
    cfg.transitions=int(pack['transitions'])+cfg.worlds*cfg.rollout if smoke else TARGET
    # Preserve the original schedule: these rates already lie at its fixed floor.
    assert native.lr_multiplier(int(pack['transitions']),cfg)==.1
    assert cfg.actor_lr*.1==pack['actor_optimizer']['param_groups'][0]['lr']
    assert cfg.critic_lr*.1==pack['value_optimizer']['param_groups'][0]['lr']
    manifest=json.loads((ROOT/'metadata/manifest.json').read_text())
    original_paths=[p for p in manifest['files'] if p.startswith(('cascade_ai/','checkpoints/','data/','metadata/'))]
    before={p:native.sha(ROOT/p) for p in original_paths}
    mismatches=[p for p in before if before[p]!=manifest['files'][p]['sha256']]
    if mismatches:raise RuntimeError('Original artifacts changed: '+str(mismatches))
    del pack
    native.dump(out/'protocol.json',dict(config=asdict(cfg),same_original_physical_model=True,
        source_checkpoint=str(source),source_sha256=native.sha(source),seed=1,
        additional_budget=cfg.transitions-15_728_640,full_state_restoration=True,
        physical_filter_count=40,policy_filter_count=40 if filters else 0,
        feature_dimension=46,simulation_dt=.01,decision_dt=.05,proposal_slots=10,
        original_validation_seed=761000001,validation_paths_per_start=1024,
        evaluation_seed=783000000,evaluation_paths_per_start=4096,
        fixed_effective_actor_lr=3e-5,fixed_effective_critic_lr=5e-5,
        early_stop=False,no_hyperparameter_search=True,
        role='additional-budget stability diagnostic; frozen matched-budget table unchanged'))
    receipt=train_ppo(cfg,source,out,early_stop=False,validation_seed=761000001,
                      environment_seed=760000001,source_best_checkpoint=source)
    if not smoke:
        selected=out/f'{name}_seed1_best.pt'
        policy=native.load_policy('ppo',filters=filters,device='cuda',path=selected)
        rows={}
        for label,regime in [('AI',1),('Human',0)]:
            result=base.evaluate(policy,n=4096,seed=783000000,dt=.01,decision_dt=.05,
                                 device='cuda',mode='switching',initial_regime=regime)
            arrays={k:v.detach().cpu().numpy() for k,v in result.items() if torch.is_tensor(v) and v.ndim==1}
            (out/'evaluation').mkdir(exist_ok=True)
            np.savez_compressed(out/'evaluation'/f'{label}.npz',**arrays)
            rows[label]=dict(validity=result['validity'],objective=statistics(result['value']),
                             behavior=behavior_metrics(result))
            del result,arrays
        selection=torch.load(selected,map_location='cpu',weights_only=False)
        native.dump(out/'evaluation_receipt.json',dict(status='complete',rows=rows,
            paths_per_start=4096,seed=783000000,simulation_dt=.01,decision_dt=.05,
            checkpoint=str(selected),checkpoint_sha256=native.sha(selected),
            actual_training_transitions=receipt['actual_transitions'],
            selected_checkpoint_transitions=int(selection['transitions']),
            selected_filters=bool(selection['config']['filters']),source_hashes=before))
    after={p:native.sha(ROOT/p) for p in original_paths}
    if before!=after:raise RuntimeError('Frozen original artifact changed during continuation')
    native.dump(out/'original_artifacts_unchanged.json',dict(passed=True,checked=len(before),sha256=after))
    return receipt


def build_reports():
    """Report old-to-selected-extension paired path differences without retraining."""
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    records=[]; summaries={}
    fig,axes=plt.subplots(1,2,figsize=(10,3.6),sharey=False)
    for name,title,color,ax in [('ppo_off','PPO','#bf6b36',axes[0]),('ppo_on','Hawkes-PPO','#176778',axes[1])]:
        out=OUTPUT/'runs'/name
        training=json.loads((out/f'{name}_seed1_training.json').read_text())
        receipt=json.loads((out/'evaluation_receipt.json').read_text())
        h=training['history']
        ax.plot([r['transitions']/1e6 for r in h],[r['validation']['mean'] for r in h],color=color,lw=1.8)
        ax.axvline(15.72864,color='grey',ls='--',lw=1,label='Original budget')
        ax.scatter([receipt['selected_checkpoint_transitions']/1e6],
                   [training['best_validation_mean']],color=color,marker='*',s=80,zorder=4,label='Selected best')
        ax.set(title=title,xlabel='Cumulative environment transitions (million)',ylabel='Equal-start development objective')
        ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.16);ax.legend(frameon=False,fontsize=8)
        # Ranges concern the last five development checks, not an optimality proof.
        final=training['history'][-1]['plateau']
        behavior_rows=[r for r in h if 'behavior_AI' in r]
        behavior_change={label:{metric:behavior_rows[-1]['behavior_'+label][metric]-behavior_rows[0]['behavior_'+label][metric]
                      for metric in BEHAVIOR_LIMITS} for label in ('AI','Human')}
        summaries[name]=dict(actual_transitions=training['actual_transitions'],
            selected_transitions=receipt['selected_checkpoint_transitions'],best_dev_objective=training['best_validation_mean'],
            final_dev_objective=h[-1]['validation']['mean'],stop_diagnostic=final,
            development_behavior_change_from_original=behavior_change,
            training_validity=training['validity'],evaluation_validity={k:v['validity'] for k,v in receipt['rows'].items()},
            source_state_restoration=training['continuation'],
            finite_gradients_and_losses=training['finite_gradients_and_losses'],
            continuation_training_seconds=training['continuation_training_seconds'],
            selected_checkpoint_sha256=receipt['checkpoint_sha256'])
        for label,suffix in [('AI','A'),('Human','H')]:
            old=np.load(ROOT/'data/evaluation'/f'{name}_{suffix}.npz')
            new=np.load(out/'evaluation'/f'{label}.npz')
            diff=new['value'].astype(float)-old['value'].astype(float)
            gain=float(diff.mean());se=float(diff.std(ddof=1)/np.sqrt(len(diff)))
            records.append(dict(Method=title,Start=label,
                original_objective=float(old['value'].astype(float).mean()),
                extended_objective=float(new['value'].astype(float).mean()),paired_gain=gain,
                paired_se=se,paired_lo90=gain-1.6448536269514722*se,paired_hi90=gain+1.6448536269514722*se,
                selected_transitions=receipt['selected_checkpoint_transitions'],
                actual_transitions=training['actual_transitions'],paths=4096,
                original_human_fraction=float(old['human_fraction'].astype(float).mean()),
                extended_human_fraction=float(new['human_fraction'].astype(float).mean()),
                original_effort=float(old['human_e'].astype(float).sum()/old['human_time'].astype(float).sum()),
                extended_effort=float(new['human_e'].astype(float).sum()/new['human_time'].astype(float).sum()),
                original_switches=float(old['switches'].astype(float).mean()),extended_switches=float(new['switches'].astype(float).mean()),
                original_incidents=float((old['state_events']+old['action_events']).astype(float).mean()),
                extended_incidents=float((new['state_events']+new['action_events']).astype(float).mean()),
                original_x=float(old['x'].astype(float).mean()),extended_x=float(new['x'].astype(float).mean())))
    fig.tight_layout();fig.savefig(OUTPUT/'development_extension.png',dpi=220,bbox_inches='tight');fig.savefig(OUTPUT/'development_extension.pdf',bbox_inches='tight');plt.close(fig)
    df=pd.DataFrame(records);df.to_csv(OUTPUT/'paired_improvements.csv',index=False)
    payload=dict(status='complete',additional_transitions_per_method=3_932_160,
        target_transitions=TARGET,methods=summaries,evaluation_seed=783000000,paths_per_start=4096,
        uncertainty='90% paired Monte Carlo interval over common simulation paths, conditional on two selected fits; one training seed',
        interpretation='Additional-budget stability appendix; no change to the frozen matched-budget algorithm comparison',records=records)
    native.dump(OUTPUT/'summary.json',payload)
    lines=['## Additional-budget PPO stability diagnostic','',
        'Both PPO variants continued from 15,728,640 to 19,660,800 transitions (an equal additional 3,932,160). The original simulator grid, policy architecture, training seed, Adam state, simulator state and RNG streams were preserved. Effective actor/critic learning rates stayed at 0.00003/0.00005; no rate restart or hyperparameter search was used. Original matched-budget checkpoints, evaluation arrays and main tables remain unchanged.','',
        'Selection uses the maximum equal-weight AI/Human development objective over the original and extended checkpoints. Evaluation uses 4,096 common paths per initial regime, seed 783000000. Positive paired gains favor the selected extended fit. Intervals are 90% Monte Carlo intervals conditional on these fits, not uncertainty across training seeds.','',
        '| Method | Start | Original objective | Selected extended objective | Paired gain [90% CI] | Selected transitions |',
        '|---|---|---:|---:|---:|---:|']
    for r in records:
        lines.append(f"| {r['Method']} | {r['Start']} | {r['original_objective']:.3f} | {r['extended_objective']:.3f} | {r['paired_gain']:+.3f} [{r['paired_lo90']:+.3f}, {r['paired_hi90']:+.3f}] | {r['selected_transitions']:,} |")
    lines+=['','Last-five development checks are descriptive stabilization diagnostics. Objective limits are a range below 0.15 for the equal-start mean and below 0.20 for each start. Behavioral range limits are 0.02 for human fraction, 0.02 for conditional human effort, 0.10 switches, 0.15 incidents, and 0.03 terminal state. Two consecutive passing windows support empirical stability; they do not establish global optimality.','']
    for name,title in [('ppo_off','PPO'),('ppo_on','Hawkes-PPO')]:
        q=summaries[name]['stop_diagnostic']
        lines.append(f"- {title}: final objective ranges are {q['mean_range']:.4f} (equal-start), {q['AI_range']:.4f} (AI), {q['Human_range']:.4f} (Human); final objective window passes: {q['objective_passed']}; full objective-and-behavior window passes: {q['window_passed']}; consecutive passing windows: {q['consecutive_passes']}.")
    lines+=['','The study remains a finite-budget, single-training-seed comparison. SAC/DDPG replay contents and CT-DDPG optimizer/RNG state are absent from their bundled best checkpoints; this appendix does not extend those methods or change their matched-budget reported results.']
    (OUTPUT/'interpretation.md').write_text(chr(10).join(lines)+chr(10),encoding='utf-8')
    return payload


def run():
    import subprocess,sys
    OUTPUT.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for flag in ('off','on'):
        complete=OUTPUT/'runs'/('ppo_'+flag)/'evaluation_receipt.json'
        if complete.exists():continue
        log=(OUTPUT/f'ppo_{flag}.log').open('w',encoding='utf-8')
        process=subprocess.Popen([sys.executable,'-m','detailed_analysis.original_extension','worker','--filters',flag],
                                 cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        jobs.append((flag,process,log))
    while any(p.poll() is None for _,p,_ in jobs):time.sleep(2)
    failed=[]
    for flag,p,log in jobs:
        log.close()
        if p.returncode:failed.append((flag,p.returncode))
    if failed:raise RuntimeError('Continuation workers failed: '+str(failed))
    result=build_reports()
    print(json.dumps({'status':result['status'],'output':str(OUTPUT),'rows':len(result['records'])}),flush=True)
    return result


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['run','worker','report'])
    parser.add_argument('--filters',choices=['on','off'],default='on')
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.command=='run':run()
    elif args.command=='worker':worker(args.filters=='on',smoke=args.smoke)
    else:build_reports()
