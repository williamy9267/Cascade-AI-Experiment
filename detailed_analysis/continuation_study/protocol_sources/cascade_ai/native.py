"""Balanced-start PPO, SAC and DDPG training with optional Hawkes filters.

The default budget is 15,728,640 environment transitions per fitted policy.
Training outputs are separate from the frozen checkpoints used for reporting.
"""
from __future__ import annotations
import json, math, time, hashlib, random, copy
from pathlib import Path
from dataclasses import dataclass, asdict
import numpy as np
import torch
from torch import nn
from . import environment as core
from . import nominal as nominal_model
from .networks import RegimeNet, GaussianActor, Policy, feature, physical, DeterministicActor, Replay
from .paths import ROOT, CHECKPOINTS, RUNS

OUT = RUNS / 'native'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

@dataclass
class Config:
    method:str='ppo'
    filters:bool=False
    mode:str='switching'
    seed:int=1
    initial_nu:float=.1
    worlds:int=1024
    transitions:int=15728640
    minimum_transitions:int=11796480
    matched_transitions:int=3932160
    decay_end:int=11796480
    validate_every:int=786432
    validation_worlds:int=1024
    replay:int=262144
    warmup:int=32
    updates:int=2
    tau:float=.005
    alpha_lr:float=.0003
    hidden:int=128
    batch:int=4096
    rollout:int=32
    epochs:int=4
    gae_lambda:float=.95
    gamma:float=1.
    reward_scale:float=50.
    actor_lr:float=.0003
    critic_lr:float=.0005
    entropy:float=.003
    dt:float=.01
    decision_dt:float=.05
    plateau_checks:int=5
    plateau_mean_range:float=.15
    plateau_start_range:float=.20
    device:str=DEVICE

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def dump(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)
def frozen_hashes():
    """Record the local implementation and nominal-map digests for provenance."""
    return {
        'environment': sha(core.__file__),
        'networks': sha(Path(__file__).with_name('networks.py')),
        'nominal': sha(core._NOMINAL.path if core._NOMINAL is not None else nominal_model.DEFAULT_PATH),
    }


def initialize_switching_rate(actor,initial_nu):
    """Change only switching-mean intercepts; preserve weights, std and RNG."""
    if not 0.<initial_nu<4.:raise ValueError('Initial rate must be interior to(0,4).')
    bias=math.atanh(initial_nu/2.-1.)
    with torch.no_grad():
        for head in actor.net.heads:head[-1].bias[2]=bias

def lr_multiplier(transitions,cfg):
    if transitions<=cfg.matched_transitions:return 1.
    fraction=min(1.,(transitions-cfg.matched_transitions)/(cfg.decay_end-cfg.matched_transitions))
    return .1+.9*(1+math.cos(math.pi*fraction))/2

def balanced_environment(cfg):
    if cfg.worlds%2:raise ValueError('Exactly balanced starts require an even number of worlds.')
    env=core.DynamicEnv(cfg.worlds,760000000+cfg.seed,cfg.dt,cfg.decision_dt,cfg.device,cfg.mode)
    env._initial[:cfg.worlds//2,2]=0.
    env._initial[cfg.worlds//2:,2]=1.
    return env

def compute_gae(rew,done,oldv,nextv,gamma,lam):
    adv=torch.zeros_like(rew);last=torch.zeros_like(rew[0])
    for t in reversed(range(len(rew))):
        delta=rew[t]+gamma*(1-done[t])*nextv[t]-oldv[t]
        last=delta+gamma*lam*(1-done[t])*last
        adv[t]=last
    return adv,adv+oldv

def plateau_status(history,cfg):
    result={'eligible':False,'stop':False,'checks':cfg.plateau_checks,'mean_range':None,'AI_range':None,'Human_range':None}
    if len(history)<cfg.plateau_checks or history[-1]['transitions']<cfg.minimum_transitions:return result
    rows=history[-cfg.plateau_checks:]
    avg=[r['validation']['mean'] for r in rows]
    ai=[r['validation_AI']['mean'] for r in rows];hu=[r['validation_Human']['mean'] for r in rows]
    result.update(eligible=True,mean_range=max(avg)-min(avg),AI_range=max(ai)-min(ai),Human_range=max(hu)-min(hu))
    result['stop']=result['mean_range']<cfg.plateau_mean_range and result['AI_range']<cfg.plateau_start_range and result['Human_range']<cfg.plateau_start_range
    return result

def statistics(x):
    y=x.detach().double();return dict(mean=float(y.mean()),se=float(y.std(unbiased=True)/math.sqrt(len(y))),n=len(y))

def explained_variance(pred,target):
    if pred.numel()<2:return None
    return float(1-(target-pred).var()/(target.var()+1e-8))

def snapshot_rng(env):
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch_cpu=torch.get_rng_state(),
        torch_cuda=torch.cuda.get_rng_state_all() if env.device.type=='cuda' else None,
        environment={name:getattr(env,name).get_state() for name in ['g_normal','g_prm','g_mark']})

def key(cfg):return f'{cfg.method}_{"on" if cfg.filters else "off"}_seed{cfg.seed}'

def checkpoint_path(method, filters, seed=1, which='best', frozen=False):
    """Return a fresh-run path, or the packaged frozen path when requested."""
    if method not in ('ppo', 'sac', 'ddpg'):
        raise ValueError(method)
    if which not in ('best', 'latest', 'matched'):
        raise ValueError(which)
    folder = CHECKPOINTS / 'rl' if frozen else OUT
    return folder / f'{method}_{"on" if filters else "off"}_seed{seed}_{which}.pt'


def load_policy(method='ppo', filters=True, seed=1, device=DEVICE, which='best', path=None):
    """Load a frozen reporting policy unless an explicit checkpoint is provided."""
    source = checkpoint_path(method, filters, seed, which, frozen=True) if path is None else Path(path)
    data = torch.load(source, map_location=device, weights_only=False)
    cfg = Config(**data['config']); cfg.device = device
    if cfg.method != method or bool(cfg.filters) != bool(filters):
        raise ValueError('Requested method/filter setting does not match checkpoint configuration.')
    actor = (DeterministicActor(cfg.hidden) if method == 'ddpg' else GaussianActor(cfg.hidden)).to(device)
    actor.load_state_dict(data['actor']); actor.eval()
    return Policy(actor, cfg)


def train_ppo(cfg):
    assert cfg.method=='ppo' and cfg.mode=='switching'
    assert cfg.transitions%cfg.worlds==0 and cfg.validate_every%(cfg.worlds*cfg.rollout)==0
    assert cfg.matched_transitions%(cfg.worlds*cfg.rollout)==0
    OUT.mkdir(parents=True,exist_ok=True);hashes=frozen_hashes()
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    torch.manual_seed(760000000+1000*cfg.seed);np.random.seed(cfg.seed);random.seed(cfg.seed)
    actor=GaussianActor(cfg.hidden).to(cfg.device)
    initialize_switching_rate(actor,cfg.initial_nu)
    env=balanced_environment(cfg);raw=env.reset();policy=Policy(actor,cfg)
    value=RegimeNet(46,1,cfg.hidden,output_gain=1.).to(cfg.device)
    ao=torch.optim.Adam(actor.parameters(),lr=cfg.actor_lr,fused=cfg.device.startswith('cuda'))
    vo=torch.optim.Adam(value.parameters(),lr=cfg.critic_lr,fused=cfg.device.startswith('cuda'))
    current=0;history=[];best=-float('inf');best_at=0;actor_updates=0;critic_updates=0
    episode_starts={'AI':cfg.worlds//2,'Human':cfg.worlds//2}
    completed_episodes={'AI':0,'Human':0}
    finite=torch.ones((),device=cfg.device,dtype=torch.bool)
    start=time.perf_counter();run_key=key(cfg)
    stop_reason='maximum_transition_budget';stop_diagnostic=None

    def save_checkpoint(which):
        pack={'format_version':1,'actor':actor.state_dict(),'value':value.state_dict(),
            'actor_optimizer':ao.state_dict(),'value_optimizer':vo.state_dict(),'rng':snapshot_rng(env),
            'config':asdict(cfg),'history':history,'transitions':current,'training_seconds':time.perf_counter()-start,
            'best_validation_mean':best,'best_checkpoint_transitions':best_at,
            'optimizer_updates':dict(actor=actor_updates,critic=critic_updates),
            'episode_starts':episode_starts.copy(),'completed_episodes':completed_episodes.copy(),
            'environment':{'state':env.state.clone(),'initial':env._initial.clone(),'steps':env.steps,
                'stats':{k:v.clone() for k,v in env.stats.items()},'invalid':env.invalid.clone(),'max_lambda':env.max_lambda.clone()},
            'frozen_hashes':hashes}
        tmp=OUT/f'{run_key}_{which}.tmp';torch.save(pack,tmp);tmp.replace(OUT/f'{run_key}_{which}.pt')

    def validate(metrics):
        nonlocal best,best_at
        cpu_state=torch.get_rng_state();cuda_state=torch.cuda.get_rng_state_all() if cfg.device.startswith('cuda') else None
        results={}
        try:
            for regime,label in [(1,'AI'),(0,'Human')]:
                ev=core.evaluate(policy,n=cfg.validation_worlds,seed=761000000+cfg.seed,dt=cfg.dt,
                    decision_dt=cfg.decision_dt,device=cfg.device,mode='switching',initial_regime=regime)
                results[label]=statistics(ev['value'])
        finally:
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:torch.cuda.set_rng_state_all(cuda_state)
        row={'transitions':current,'seconds':time.perf_counter()-start,
            'validation_AI':results['AI'],'validation_Human':results['Human'],
            'validation':{'mean':.5*(results['AI']['mean']+results['Human']['mean']),'weight_AI':.5,'weight_Human':.5},
            'mixture_mean':.5*(results['AI']['mean']+results['Human']['mean']),
            'actor_lr':ao.param_groups[0]['lr'],'critic_lr':vo.param_groups[0]['lr'],
            'episode_starts':episode_starts.copy(),'completed_episodes':completed_episodes.copy(),
            'actor_updates':actor_updates,'critic_updates':critic_updates,**metrics}
        history.append(row)
        row['plateau']=plateau_status(history,cfg)
        if row['validation']['mean']>best:
            best=row['validation']['mean'];best_at=current;save_checkpoint('best')
        save_checkpoint('latest')
        if current==cfg.matched_transitions:save_checkpoint('matched')
        dump(OUT/f'{run_key}_training.json',{'config':asdict(cfg),'history':history,'best_validation_mean':best,
            'best_checkpoint_transitions':best_at,'actual_transitions':current,'training_seconds':row['seconds'],
            'training_environment_seed':760000000+cfg.seed,'actor_initialization_seed':760000000+1000*cfg.seed,
            'validation_seed':761000000+cfg.seed,'selection':'maximum equal-weight AI/Human development mean',
            'initialization':'fresh random weights; no prior checkpoint loaded','episode_starts':episode_starts,
            'completed_episodes':completed_episodes,'frozen_hashes':hashes,'finite_gradients_and_losses':bool(finite),
            'optimizer_updates':dict(actor=actor_updates,critic=critic_updates),'status':'running','training_complete':False,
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
            # Training uses the fixed transition budget; the plateau diagnostic does not stop it.
    assert frozen_hashes()==hashes
    data=json.loads((OUT/f'{run_key}_training.json').read_text(encoding='utf-8'))
    data.update(status='complete',training_complete=True,stop_reason=stop_reason,stop_diagnostic=stop_diagnostic,
        training_seconds=time.perf_counter()-start,validity=env.check(),source_sha256=sha(__file__))
    dump(OUT/f'{run_key}_training.json',data)
    receipt={'seed':cfg.seed,'passed':True,'actual_transitions':current,'best_validation_mean':best,
        'best_checkpoint_transitions':best_at,'training_seconds':data['training_seconds'],'stop_reason':stop_reason,
        'stop_diagnostic':stop_diagnostic,'episode_starts':episode_starts,'completed_episodes':completed_episodes,
        'optimizer_updates':dict(actor=actor_updates,critic=critic_updates),'frozen_hashes':hashes,'source_sha256':sha(__file__),
        'reserved_confirmation_or_final_accessed':False}
    dump(OUT/f'{run_key}_complete.json',receipt)
    return receipt

def temperature_loss(logalpha,logprob):
    # SAC target entropy is -3 in normalized three-action coordinates.
    return -(logalpha*(logprob.detach()-3.)).mean()

def train_offpolicy(cfg):
    assert cfg.method in ('sac','ddpg') and cfg.mode=='switching'
    assert cfg.transitions%cfg.worlds==0 and cfg.validate_every%cfg.worlds==0
    OUT.mkdir(parents=True,exist_ok=True);hashes=frozen_hashes()
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    torch.manual_seed(760000000+1000*cfg.seed+{'sac':100,'ddpg':200}[cfg.method]);np.random.seed(cfg.seed);random.seed(cfg.seed)
    actor=(GaussianActor(cfg.hidden) if cfg.method=='sac' else DeterministicActor(cfg.hidden)).to(cfg.device)
    initialize_switching_rate(actor,cfg.initial_nu)
    env=balanced_environment(cfg);raw=env.reset();policy=Policy(actor,cfg)
    base_actor_lr=cfg.actor_lr if cfg.method=='sac' else cfg.actor_lr/3.
    ao=torch.optim.Adam(actor.parameters(),lr=base_actor_lr,fused=cfg.device.startswith('cuda'))
    q1=RegimeNet(49,1,cfg.hidden,output_gain=1.).to(cfg.device);qt1=copy.deepcopy(q1)
    q2=RegimeNet(49,1,cfg.hidden,output_gain=1.).to(cfg.device) if cfg.method=='sac' else None
    qt2=copy.deepcopy(q2) if q2 is not None else None
    target_actor=copy.deepcopy(actor) if cfg.method=='ddpg' else None
    qparams=list(q1.parameters())+(list(q2.parameters()) if q2 is not None else [])
    qo=torch.optim.Adam(qparams,lr=cfg.critic_lr,fused=cfg.device.startswith('cuda'))
    buffer=Replay(cfg.replay,cfg.device)
    if cfg.method=='sac':
        logalpha=torch.tensor(math.log(.01),device=cfg.device,requires_grad=True)
        alpha_o=torch.optim.Adam([logalpha],lr=cfg.alpha_lr,fused=cfg.device.startswith('cuda'))
    else:logalpha=None;alpha_o=None
    updates=dict(actor=0,critic=0,target=0,temperature=0)
    current=0;steps=cfg.transitions//cfg.worlds;history=[];best=-float('inf');best_at=0;run_key=key(cfg)
    starts=dict(AI=cfg.worlds//2,Human=cfg.worlds//2);completed=dict(AI=0,Human=0)
    finite=torch.ones((),device=cfg.device,dtype=torch.bool);start=time.perf_counter();metrics={}

    def save_checkpoint(which,include_replay=False):
        pack={'format_version':1,'actor':actor.state_dict(),'q1':q1.state_dict(),'qt1':qt1.state_dict(),
            'q2':q2.state_dict() if q2 is not None else None,'qt2':qt2.state_dict() if qt2 is not None else None,
            'target_actor':target_actor.state_dict() if target_actor is not None else None,
            'actor_optimizer':ao.state_dict(),'critic_optimizer':qo.state_dict(),
            'logalpha':logalpha.detach().clone() if logalpha is not None else None,
            'temperature_optimizer':alpha_o.state_dict() if alpha_o is not None else None,
            'rng':snapshot_rng(env),'config':asdict(cfg),'history':history,'transitions':current*cfg.worlds,
            'training_seconds':time.perf_counter()-start,'best_validation_mean':best,'best_checkpoint_transitions':best_at,
            'optimizer_updates':updates.copy(),'episode_starts':starts.copy(),'completed_episodes':completed.copy(),
            'environment':{'state':env.state.clone(),'initial':env._initial.clone(),'steps':env.steps,
                'stats':{k:v.clone() for k,v in env.stats.items()},'invalid':env.invalid.clone(),'max_lambda':env.max_lambda.clone()},
            'replay_metadata':dict(size=buffer.size,ptr=buffer.ptr,count=buffer.count,contents_saved=include_replay),
            'exact_continuation_state_available':include_replay,'frozen_hashes':hashes}
        if include_replay:
            pack['replay']={name:getattr(buffer,name)[:buffer.count].clone() for name in ['obs','nxt','act','rew','done']}
        else:pack['replay_omission']='Intermediate/best/matched snapshots omit replay contents to reduce repeated disk writes; final latest includes full replay.'
        tmp=OUT/f'{run_key}_{which}.tmp';torch.save(pack,tmp);tmp.replace(checkpoint_path(cfg.method,cfg.filters,cfg.seed,which))

    def validate():
        nonlocal best,best_at
        cpu_state=torch.get_rng_state();cuda_state=torch.cuda.get_rng_state_all() if cfg.device.startswith('cuda') else None
        results={}
        try:
            for regime,label in [(1,'AI'),(0,'Human')]:
                ev=core.evaluate(policy,n=cfg.validation_worlds,seed=761000000+cfg.seed,dt=cfg.dt,
                    decision_dt=cfg.decision_dt,device=cfg.device,mode='switching',initial_regime=regime)
                results[label]=statistics(ev['value'])
        finally:
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:torch.cuda.set_rng_state_all(cuda_state)
        transitions=current*cfg.worlds;mean=.5*(results['AI']['mean']+results['Human']['mean'])
        row={'transitions':transitions,'seconds':time.perf_counter()-start,'validation_AI':results['AI'],
            'validation_Human':results['Human'],'validation':{'mean':mean,'weight_AI':.5,'weight_Human':.5},'mixture_mean':mean,
            'actor_lr':ao.param_groups[0]['lr'],'critic_lr':qo.param_groups[0]['lr'],
            'temperature_lr':cfg.alpha_lr if cfg.method=='sac' else None,'episode_starts':starts.copy(),
            'completed_episodes':completed.copy(),'optimizer_updates':updates.copy(),
            'finite_gradients_and_losses':bool(finite),**{k:float(v.detach()) if torch.is_tensor(v) else v for k,v in metrics.items()}}
        history.append(row)
        if mean>best:best=mean;best_at=transitions;save_checkpoint('best')
        save_checkpoint('latest')
        if transitions==cfg.matched_transitions:save_checkpoint('matched')
        data={'config':asdict(cfg),'history':history,'best_validation_mean':best,'best_checkpoint_transitions':best_at,
            'actual_transitions':transitions,'training_seconds':row['seconds'],'training_environment_seed':760000000+cfg.seed,
            'actor_initialization_seed':760000000+1000*cfg.seed+{'sac':100,'ddpg':200}[cfg.method],
            'validation_seed':761000000+cfg.seed,'selection':'maximum equal-weight AI/Human development mean',
            'initialization':'fresh random weights; no prior checkpoint loaded','episode_starts':starts.copy(),
            'completed_episodes':completed.copy(),'frozen_hashes':hashes,'finite_gradients_and_losses':bool(finite),
            'optimizer_updates':updates.copy(),'status':'running','training_complete':False,
            'observation':'public t,X,I,AI-only h,counts; Z40 retained iff filters=True; hidden E and nominal m never supplied',
            'reserved_confirmation_or_final_accessed':False,
            'checkpoint_replay':'Only final latest includes full replay; other snapshots contain actor, critics, targets, optimizers, RNG and replay metadata.',
            'temperature_learning_rate':'constant 3e-4; actor/Q learning rates use predeclared cosine decay'}
        dump(OUT/f'{run_key}_training.json',data);print(json.dumps({'model':run_key,**row}),flush=True)

    while current<steps:
        with torch.no_grad():
            obs=feature(raw,cfg.filters)
            if current<cfg.warmup:act=torch.rand(cfg.worlds,3,device=cfg.device)*2-1
            elif cfg.method=='sac':act=actor.sample(obs)[0]
            else:
                noise=.25-.20*min(1.,current/max(1,steps*.8))
                act=(actor(obs)+noise*torch.randn(cfg.worlds,3,device=cfg.device)).clamp(-1,1)
            nxt,reward,done,info=env.step(physical(act));nextobs=feature(nxt,cfg.filters)
            buffer.add(obs,act,reward/cfg.reward_scale,nextobs,done.float())
            if bool(done.any()):
                indices=env._initial[done,2];na=int((indices>.5).sum());nh=int((indices<.5).sum())
                completed['AI']+=na;completed['Human']+=nh;starts['AI']+=na;starts['Human']+=nh
                raw=env.reset_done(done)
            else:raw=nxt
        current+=1
        multiplier=lr_multiplier(current*cfg.worlds,cfg)
        ao.param_groups[0]['lr']=base_actor_lr*multiplier;qo.param_groups[0]['lr']=cfg.critic_lr*multiplier
        if current>=cfg.warmup:
            for _ in range(cfg.updates):
                o,a,r,ns,dn=buffer.sample(cfg.batch)
                with torch.no_grad():
                    if cfg.method=='sac':
                        na,nlp,_=actor.sample(ns)
                        tq=torch.minimum(qt1(ns,na),qt2(ns,na)).squeeze(-1)-logalpha.exp().detach()*nlp
                    else:tq=qt1(ns,target_actor(ns)).squeeze(-1)
                    target=r+cfg.gamma*(1-dn)*tq
                qpred=q1(o,a).squeeze(-1);qloss=(qpred-target).square().mean()
                if q2 is not None:qloss=qloss+(q2(o,a).squeeze(-1)-target).square().mean()
                qo.zero_grad(set_to_none=True);qloss.backward();qg=nn.utils.clip_grad_norm_(qparams,10.);qo.step();updates['critic']+=1
                for p in qparams:p.requires_grad_(False)
                if cfg.method=='sac':
                    aa,alog,_=actor.sample(o)
                    actor_loss=(logalpha.exp().detach()*alog-torch.minimum(q1(o,aa),q2(o,aa)).squeeze(-1)).mean()
                else:actor_loss=-q1(o,actor(o)).mean()
                ao.zero_grad(set_to_none=True);actor_loss.backward();ag=nn.utils.clip_grad_norm_(actor.parameters(),2.);ao.step();updates['actor']+=1
                for p in qparams:p.requires_grad_(True)
                finite.logical_and_(torch.isfinite(qloss)&torch.isfinite(actor_loss)&torch.isfinite(qg)&torch.isfinite(ag))
                if cfg.method=='sac':
                    alpha_loss=temperature_loss(logalpha,alog)
                    alpha_o.zero_grad(set_to_none=True);alpha_loss.backward();alpha_o.step();updates['temperature']+=1
                    finite.logical_and_(torch.isfinite(alpha_loss)&torch.isfinite(logalpha))
                    with torch.no_grad():logalpha.clamp_(math.log(1e-5),math.log(.2))
                with torch.no_grad():
                    for p,q in zip(qt1.parameters(),q1.parameters()):p.lerp_(q,cfg.tau)
                    if qt2 is not None:
                        for p,q in zip(qt2.parameters(),q2.parameters()):p.lerp_(q,cfg.tau)
                    if target_actor is not None:
                        for p,q in zip(target_actor.parameters(),actor.parameters()):p.lerp_(q,cfg.tau)
                updates['target']+=1
                metrics={'actor_loss':actor_loss.detach(),'critic_loss':qloss.detach(),
                    'td_rmse':(qpred.detach()-target).square().mean().sqrt(),
                    'actor_gradient_norm':ag.detach(),'critic_gradient_norm':qg.detach(),
                    'alpha':logalpha.exp().detach() if cfg.method=='sac' else 0.}
        transitions=current*cfg.worlds
        if transitions%cfg.validate_every==0 or current==steps or transitions==cfg.matched_transitions:
            if not bool(finite):raise RuntimeError('Nonfinite loss or gradient')
            validate()
    save_checkpoint('latest',include_replay=True)
    assert frozen_hashes()==hashes
    data=json.loads((OUT/f'{run_key}_training.json').read_text())
    data.update(status='complete',training_complete=True,stop_reason='maximum_transition_budget',
        training_seconds=time.perf_counter()-start,validity=env.check(),source_sha256=sha(__file__))
    dump(OUT/f'{run_key}_training.json',data)
    receipt={'method':cfg.method,'filters':cfg.filters,'seed':cfg.seed,'passed':True,'actual_transitions':cfg.transitions,
        'best_validation_mean':best,'best_checkpoint_transitions':best_at,'training_seconds':data['training_seconds'],
        'stop_reason':'maximum_transition_budget','episode_starts':starts,'completed_episodes':completed,
        'optimizer_updates':updates,'frozen_hashes':hashes,'source_sha256':sha(__file__),
        'reserved_confirmation_or_final_accessed':False}
    dump(OUT/f'{run_key}_complete.json',receipt)
    return receipt

def train(cfg):
    if cfg.method=='ppo':
        return train_ppo(cfg)
    if cfg.method in ('sac','ddpg'):return train_offpolicy(cfg)
    raise ValueError(cfg.method)


def main():
    """Train one method; small explicit budgets are useful for smoke checks."""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['ppo', 'sac', 'ddpg'], default='ppo')
    parser.add_argument('--filters', choices=['on', 'off'], default='on')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--device', default=DEVICE)
    parser.add_argument('--worlds', type=int, default=1024)
    parser.add_argument('--transitions', type=int, default=15728640)
    parser.add_argument('--validate-every', type=int, default=786432)
    parser.add_argument('--validation-worlds', type=int, default=1024)
    parser.add_argument('--rollout', type=int, default=32)
    parser.add_argument('--batch', type=int, default=4096)
    parser.add_argument('--replay', type=int, default=262144)
    parser.add_argument('--warmup', type=int, default=32)
    parser.add_argument('--updates', type=int, default=2)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--matched-transitions', type=int, default=3932160,
                        help='Learning-rate decay start and optional milestone checkpoint.')
    parser.add_argument('--decay-end', type=int, default=11796480)
    args = vars(parser.parse_args())
    args['filters'] = args['filters'] == 'on'
    cfg = Config(**args)
    if cfg.worlds <= 0 or cfg.worlds % 2 or cfg.transitions <= 0:
        parser.error('worlds must be positive and even; transitions must be positive.')
    if cfg.replay < cfg.worlds or cfg.decay_end <= cfg.matched_transitions:
        parser.error('replay must fit one vector step and decay-end must exceed matched-transitions.')
    train(cfg)


if __name__ == '__main__':
    main()
