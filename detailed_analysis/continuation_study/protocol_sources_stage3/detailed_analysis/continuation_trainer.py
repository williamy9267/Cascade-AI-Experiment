"""Continue filtered PPO from fitted weights and Adam states on fresh episodes.

This is explicitly NOT an exact uninterrupted simulator resume. Every scenario
starts fresh balanced episodes using a new reproducible environment stream. The
legacy checkpoints omit private physical Hawkes filters for changed timescales;
resetting all scenarios avoids silently reconstructing missing state. New
checkpoints retain that bank for provenance, while this routine still uses the
same documented fresh-episode strategy on each invocation.

The rollout, GAE, clipped PPO objective, entropy term, minibatching, four epochs,
Adam updates and gradient clipping below are the original native PPO loop.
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
    """Continue to cumulative cfg.transitions; caller configures native.core.

    Architectural and PPO sampling settings must match the source. Learning
    rates and absolute decay/budget/validation milestones can be changed. Each
    invocation preserves model/optimizer/global RNG state but resets episodes.
    Output uses the original ppo_on_seedN_{best,latest,...} naming convention.
    """
    if cfg.method!='ppo' or not cfg.filters or cfg.mode!='switching':
        raise ValueError('Continuation requires filtered Hawkes-PPO in switching mode')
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
    if best_pack['config'].get('seed') != cfg.seed or not best_pack['config'].get('filters'):
        raise ValueError('Source best checkpoint is incompatible')
    initial_transitions=current
    env_seed=int(environment_seed if environment_seed is not None else 860000000+current+cfg.seed)
    dev_seed=int(validation_seed if validation_seed is not None else 761000000+cfg.seed)
    lineage=dict(source_checkpoint=str(source),source_sha256=native.sha(source),
                 source_best_checkpoint=str(source_best),source_best_sha256=native.sha(source_best),
                 source_transitions=current,source_training_seconds=float(pack.get('training_seconds',0)),
                 cumulative_target=cfg.transitions,scenario=scenario.id if hasattr(scenario,'id') else scenario,
                 continuation='actor, critic, Adam states and global RNG restored; all simulation episodes reset',
                 exact_uninterrupted_resume=False,environment_reset=True,training_environment_seed=env_seed,
                 reason='Legacy checkpoint lacks private timescale filter state; identical reset protocol for every scenario',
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
    env._initial[:cfg.worlds//2,2]=0.
    env._initial[cfg.worlds//2:,2]=1.
    raw=env.reset()
    policy=Policy(actor,cfg)
    _restore_global_rng(pack,cfg.device)
    history=copy.deepcopy(pack.get('history',[]))
    actor_updates=int(pack['optimizer_updates']['actor'])
    critic_updates=int(pack['optimizer_updates']['critic'])
    episode_starts=pack.get('episode_starts',dict(AI=0,Human=0)).copy()
    completed_episodes=pack.get('completed_episodes',dict(AI=0,Human=0)).copy()
    old_state=pack['environment']['state']
    old_initial=pack['environment']['initial']
    interrupted=(old_state[:,0]>0)&(old_state[:,0]<8-1e-5)
    lineage['interrupted_episodes_at_boundary']={label:int((interrupted&(old_initial[:,2]==regime)).sum())
                                             for label,regime in [('AI',1),('Human',0)]}
    for label in ('AI','Human'):episode_starts[label]+=cfg.worlds//2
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
            'initialization':'continued actor/value/Adam; reset balanced simulation episodes',
            'episode_starts':episode_starts,'completed_episodes':completed_episodes,'frozen_hashes':hashes,
            'finite_gradients_and_losses':bool(finite),'optimizer_updates':dict(actor=actor_updates,critic=critic_updates),
            'status':'running','training_complete':False,
            'observation':'public t,X,I,Z40,counts,current AI h; Human h masked, E and nominal m absent',
            'reserved_confirmation_or_final_accessed':False})
        print(json.dumps({'model':run_key,**row}),flush=True)
        return row['plateau']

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
