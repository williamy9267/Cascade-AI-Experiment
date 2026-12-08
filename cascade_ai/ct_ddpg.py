"""Regime-specific CT-DDPG with an integrated martingale critic.

The actor, value and advantage-rate networks use balanced AI/Human-start
episodes and optional event filters. Training checkpoints are kept separate
from the frozen reporting policies.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, math, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from . import environment as core
from . import nominal as nominal_model
from .paths import ROOT, CHECKPOINTS, RUNS

OUT = RUNS / 'ct'
DIM = 46
RAW_DIM = 47
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def physics_hashes():
    return dict(
        environment=hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),
        nominal=hashlib.sha256(Path(core._NOMINAL.path if core._NOMINAL is not None else nominal_model.DEFAULT_PATH).read_bytes()).hexdigest(),
    )


SCALE=50.
BOUNDS=(1.,1.,4.)
DEFAULTS=dict(width=128,depth=2,activation='silu',actor_lr=1e-4,critic_lr=1e-3,
 tau=.02,batch=512,actor_batch=1024,actor_delay=4,warmup_updates=512,
 min_steps=4,max_steps=20,actor_clip=.5,critic_clip=2.,n_env=1024,rounds=96,
 updates_per_round=128,capacity_episodes=2048,eval_episodes=1024,eval_every=6,
 initial_controls=[.35,.45,.1],scale=SCALE,decision_dt=.05,sim_dt=.01,
 lr_decay_start_round=24,lr_decay_end_round=72,minimum_lr_factor=.1,matched_round=24)


def lr_multiplier(completed_rounds,settings=None):
    s=DEFAULTS if settings is None else settings
    start,end=s['lr_decay_start_round'],s['lr_decay_end_round']
    if completed_rounds<=start:return 1.
    fraction=min(1.,max(0.,(completed_rounds-start)/(end-start)))
    minimum=s['minimum_lr_factor']
    return minimum+(1-minimum)*(1+math.cos(math.pi*fraction))/2


def terminal(x): return 1.2*(x+.5*torch.tanh(x-1.))


def observed(raw):
    """Mask private E in both regimes and private Human recommendation before replay."""
    assert raw.shape[-1]==RAW_DIM
    result=raw.detach().clone()
    result[...,46]=0.
    result[...,43]=torch.where(result[...,2]>.5,result[...,43],0.)
    return result


def _mlp(nin,nout,width=128,depth=2):
    layers=[]
    for _ in range(depth):
        layers.extend((nn.Linear(nin,width),nn.SiLU()));nin=width
    layers.append(nn.Linear(nin,nout))
    nn.init.uniform_(layers[-1].weight,-.001,.001)
    nn.init.zeros_(layers[-1].bias)
    with torch.no_grad(): layers[0].weight[:,3:43].zero_()
    return nn.Sequential(*layers)


class RegimeNet(nn.Module):
    def __init__(self,nin,nout,settings):
        super().__init__()
        first=_mlp(nin,nout,settings['width'],settings['depth'])
        self.heads=nn.ModuleList([first,copy.deepcopy(first)])
    def forward(self,x,regime):
        # Both branches in one large CUDA batch; no CPU routing synchronization.
        return torch.where(regime[...,None]>.5,self.heads[1](x),self.heads[0](x))


class Actor(nn.Module):
    def __init__(self,filters,settings):
        super().__init__();self.filters=bool(filters)
        self.register_buffer('bounds',torch.tensor(BOUNDS))
        self.net=RegimeNet(DIM,3,settings)
        bias=torch.atanh(2*torch.tensor(settings['initial_controls'])/self.bounds-1)
        with torch.no_grad():
            for head in self.net.heads: head[-1].bias.copy_(bias)
    def forward(self,raw):
        x=core.features(raw,filters=self.filters,oracle=False)
        return self.bounds*(1+self.net(x,raw[...,2]).tanh())/2


class Value(nn.Module):
    def __init__(self,filters,settings):
        super().__init__();self.filters=bool(filters)
        self.net=RegimeNet(DIM,1,settings)
    def forward(self,raw):
        x=core.features(raw,filters=self.filters,oracle=False)
        return terminal(raw[...,1])/SCALE+(8-raw[...,0]).clamp_min(0)*self.net(x,raw[...,2]).squeeze(-1)


class Rate(nn.Module):
    def __init__(self,filters,settings):
        super().__init__();self.filters=bool(filters)
        self.register_buffer('bounds',torch.tensor(BOUNDS))
        self.net=RegimeNet(DIM+3,1,settings)
    def forward(self,raw,action):
        # Every finite cell commits a/e too: a later switch can activate them.
        x=core.features(raw,filters=self.filters,oracle=False)
        return self.net(torch.cat((x,2*action/self.bounds-1),-1),raw[...,2]).squeeze(-1)


class Replay:
    def __init__(self,capacity,device='cuda'):
        self.capacity=capacity;self.device=device;self.count=0;self.cursor=0
        self.obs=torch.empty(capacity,161,RAW_DIM,device=device)
        self.actions=torch.empty(capacity,160,3,device=device)
        self.rewards=torch.empty(capacity,160,device=device)
    def add(self,obs,actions,rewards):
        n=obs.shape[0]
        if n>self.capacity: raise ValueError('Batch larger than replay capacity')
        ids=(torch.arange(n,device=self.device)+self.cursor)%self.capacity
        self.obs[ids]=obs;self.actions[ids]=actions;self.rewards[ids]=rewards
        self.cursor=(self.cursor+n)%self.capacity;self.count=min(self.capacity,self.count+n)
    def sample(self,n,length):
        ep=torch.randint(self.count,(n,),device=self.device)
        start=torch.randint(161-length,(n,),device=self.device)
        cells=start[:,None]+torch.arange(length,device=self.device)
        return (self.obs[ep,start],self.obs[ep,start+length],
                self.obs[ep[:,None],cells],self.actions[ep[:,None],cells],self.rewards[ep[:,None],cells])
    def sample_actor(self,n):
        return self.obs[torch.randint(self.count,(n,),device=self.device),torch.randint(160,(n,),device=self.device)]


class Learner:
    def __init__(self,filters,seed,settings=None,device='cuda'):
        self.filters=bool(filters);self.seed=int(seed);self.settings=copy.deepcopy(DEFAULTS)
        self.settings.update(settings or {});s=self.settings
        torch.manual_seed(760000000+1000*self.seed);self.device=device
        self.actor=Actor(filters,s).to(device);self.value=Value(filters,s).to(device);self.rate=Rate(filters,s).to(device)
        self.target_value=copy.deepcopy(self.value).requires_grad_(False)
        self.critic_params=list(self.value.parameters())+list(self.rate.parameters())
        self.actor_params=list(self.actor.parameters())
        self.critic_opt=torch.optim.Adam(self.critic_params,lr=s['critic_lr'],fused=device=='cuda')
        self.actor_opt=torch.optim.Adam(self.actor_params,lr=s['actor_lr'],fused=device=='cuda')
        self.replay=Replay(s['capacity_episodes'],device=device)
        self.rng=np.random.default_rng(seed+157);self.updates=0;self.actor_updates=0
    def critic_residual(self,batch):
        start,end,obs,actions,rewards=batch
        flat=obs.reshape(-1,RAW_DIM)
        with torch.no_grad():
            reference=self.actor(flat)
            continuation=self.target_value(end)
        both=self.rate(torch.cat((flat,flat)),torch.cat((actions.reshape(-1,3),reference)))
        behavior,baseline=both.chunk(2)
        centered=(behavior-baseline).reshape_as(rewards)
        return continuation-self.value(start)+(rewards/SCALE-self.settings['decision_dt']*centered).sum(1)
    def actor_objective(self,states):
        # Only critic centering is subtracted; actor maximizes uncentered q rate.
        return -(self.settings['decision_dt']*self.rate(states,self.actor(states))).mean()
    def step(self):
        s=self.settings
        factor=lr_multiplier((self.updates+1)/s['updates_per_round'],s)
        for group in self.actor_opt.param_groups: group['lr']=s['actor_lr']*factor
        for group in self.critic_opt.param_groups: group['lr']=s['critic_lr']*factor
        length=int(self.rng.integers(s['min_steps'],s['max_steps']+1))
        residual=self.critic_residual(self.replay.sample(s['batch'],length))
        loss=residual.square().mean()
        self.critic_opt.zero_grad(set_to_none=True);loss.backward()
        gn=nn.utils.clip_grad_norm_(self.critic_params,s['critic_clip'])
        self.critic_opt.step()
        al=an=torch.zeros((),device=self.device)
        if self.updates>=s['warmup_updates'] and self.updates%s['actor_delay']==0:
            for p in self.rate.parameters():p.requires_grad_(False)
            self.actor_opt.zero_grad(set_to_none=True)
            al=self.actor_objective(self.replay.sample_actor(s['actor_batch']))
            al.backward();an=nn.utils.clip_grad_norm_(self.actor_params,s['actor_clip'])
            self.actor_opt.step()
            for p in self.rate.parameters():p.requires_grad_(True)
            self.actor_updates+=1
        with torch.no_grad():
            for target,online in zip(self.target_value.parameters(),self.value.parameters()):
                target.lerp_(online,s['tau'])
        self.updates+=1
        return torch.stack((loss.detach(),residual.detach().square().mean().sqrt()*SCALE,gn.detach(),al.detach(),an.detach()))
    def pack(self):
        result=dict(algorithm='CT_DDPG_integrated_martingale_switching_jump_extension',filters=self.filters,seed=self.seed,
          settings=self.settings,updates=self.updates,actor_updates=self.actor_updates,
          initialization_seed=760000000+1000*self.seed,training_starts=f"{self.settings['n_env']//2} AI and {self.settings['n_env']//2} Human per episode batch",
          data_access='Observed balanced full-start paths; E masked in both regimes and raw recommendation masked in Human; no nominal/generator queries',
          architecture='Separate Human/AI actor, value and raw advantage-rate MLPs',
          terminal='Exact known g/50 scaffold; terminal payoff removed from integrated rewards once',
          target='Only Polyak target V; current detached actor centers q in critic loss',
          core_sha256=hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),
          nominal_sha256=physics_hashes()['nominal'],raw_dimension=RAW_DIM,feature_dimension=DIM,
          learner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        for name in ('actor','value','rate','target_value'):
            result[name]={k:v.detach().cpu() for k,v in getattr(self,name).state_dict().items()}
        return result


class Policy:
    def __init__(self,actor):self.actor=actor.eval()
    @torch.no_grad()
    def act(self,raw):return self.actor(raw)


def checkpoint_path(filters, seed=1, which='best', frozen=False):
    if which not in ('best', 'latest', 'matched'):
        raise ValueError(which)
    folder = CHECKPOINTS / 'rl' if frozen else OUT
    return folder / f'ct_{"on" if filters else "off"}_seed{seed}_{which}.pt'


def load_policy(filters=True, seed=1, device=DEVICE, which='best', path=None):
    """Load a frozen reporting policy unless an explicit checkpoint is provided."""
    source = checkpoint_path(filters, seed, which, frozen=True) if path is None else Path(path)
    pack = torch.load(source, map_location=device, weights_only=False)
    if bool(pack['filters']) != bool(filters):
        raise ValueError('Requested filter setting does not match checkpoint configuration.')
    actor = Actor(pack['filters'], pack['settings']).to(device)
    actor.load_state_dict(pack['actor'])
    return Policy(actor)


@torch.no_grad()
def collect(learner,round_index):
    s=learner.settings;n=s['n_env']
    if n%2:raise ValueError('Balanced starts require an even number of environments')
    env=core.DynamicEnv(n=n,seed=760000000+learner.seed+round_index,
      dt=s['sim_dt'],decision_dt=s['decision_dt'],device=learner.device,mode='switching')
    env._initial[:n//2,2]=0.;env._initial[n//2:,2]=1.;env.reset()
    obs=torch.empty(n,161,RAW_DIM,device=learner.device)
    actions=torch.empty(n,160,3,device=learner.device);rewards=torch.empty(n,160,device=learner.device)
    total=torch.zeros(n,device=learner.device);bounds=torch.tensor(BOUNDS,device=learner.device)
    for k in range(160):
        raw=env.state;obs[:,k]=observed(raw)
        if round_index==0:action=torch.rand(n,3,device=learner.device)*bounds
        else:
            fraction=round_index/max(1,s['rounds']-1);sd=.2*(1-fraction)+.05*fraction
            action=(learner.actor(raw)+sd*bounds*torch.randn(n,3,device=learner.device)).clamp_min(0).minimum(bounds)
        nxt,reward,done,info=env.step(action);actions[:,k]=action;total+=reward
        rewards[:,k]=reward-done.float()*terminal(nxt[:,1])
    obs[:,160]=observed(env.state);env.check()
    assert (obs[:,0,2]<.5).sum()==n//2 and (obs[:,0,2]>.5).sum()==n//2
    learner.replay.add(obs,actions,rewards)
    return float(total.mean())


@torch.no_grad()
def evaluate(policy,seed,n=1024,device='cuda',initial_regime=1):
    result=core.evaluate(policy,n=n,seed=int(seed),dt=.01,decision_dt=.05,device=device,mode='switching',initial_regime=initial_regime)
    returns=result['value'].double()
    return dict(mean=float(returns.mean()),se=float(returns.std(unbiased=True)/math.sqrt(n)),
                human_fraction=float(result['human_fraction'].mean()),n=n,validity=result['validity'])


def dump(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8');temporary.replace(path)


def save_pack(learner,round_number,history,which,best):
    pack=learner.pack();n=learner.settings['n_env'];episodes=round_number*n//2
    pack.update(round=round_number,transitions=round_number*n*160,history=history,
                episode_starts={'AI':episodes,'Human':episodes},completed_episodes={'AI':episodes,'Human':episodes},
                best_mixture_mean=best,development_seed=761000000+learner.seed,
                exploration='Round 1 uniform; physical Gaussian noise decays linearly from .2 to .05 of action bounds over declared rounds')
    path=checkpoint_path(learner.filters,learner.seed,which);temporary=path.with_suffix('.tmp')
    torch.save(pack,temporary);temporary.replace(path)


def train(filters=True,seed=1,overrides=None,device=DEVICE):
    hashes=physics_hashes();torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=True
    learner=Learner(filters,seed,overrides,device=device);s=learner.settings;OUT.mkdir(parents=True,exist_ok=True)
    if s['decision_dt'] != .05 or s['sim_dt'] != .01:
        raise ValueError('The CT replay layout is defined for decision_dt=.05 and sim_dt=.01.')
    tag=f'ct_{"on" if filters else "off"}_seed{seed}'
    history=[];best=-math.inf;best_round=0;t0=time.perf_counter()
    for r in range(s['rounds']):
        train_return=collect(learner,r)
        metric_batch=torch.stack([learner.step() for _ in range(s['updates_per_round'])])
        if not bool(torch.isfinite(metric_batch).all()):raise RuntimeError('Nonfinite CT loss or gradient')
        metrics=metric_batch.mean(0).cpu().tolist();episodes=(r+1)*s['n_env']//2
        row=dict(round=r+1,transitions=(r+1)*s['n_env']*160,updates=learner.updates,
          actor_updates=learner.actor_updates,seconds=time.perf_counter()-t0,train_return=train_return,
          episode_starts={'AI':episodes,'Human':episodes},completed_episodes={'AI':episodes,'Human':episodes},
          **dict(zip(('critic_loss','martingale_rmse_return_units','critic_grad_norm','actor_loss','actor_grad_norm'),metrics)),
          actor_lr=learner.actor_opt.param_groups[0]['lr'],critic_lr=learner.critic_opt.param_groups[0]['lr'])
        is_eval=(r+1)%s['eval_every']==0 or r==s['rounds']-1 or (r+1)==s['matched_round']
        if is_eval:
            policy=Policy(learner.actor)
            row['validation_AI']=evaluate(policy,761000000+seed,n=s['eval_episodes'],device=device,initial_regime=1)
            row['validation_Human']=evaluate(policy,761000000+seed,n=s['eval_episodes'],device=device,initial_regime=0)
            row['mixture_mean']=.5*(row['validation_AI']['mean']+row['validation_Human']['mean'])
            row['validation']={'mean':row['mixture_mean'],'weight_AI':.5,'weight_Human':.5}
            if row['mixture_mean']>best:best=row['mixture_mean'];best_round=r+1;row['best']=True
        history.append(row)
        if row.get('best'):save_pack(learner,r+1,history,'best',best)
        save_pack(learner,r+1,history,'latest',best)
        if (r+1)==s['matched_round']:save_pack(learner,r+1,history,'matched',best)
        report=dict(method='Hawkes CT-DDPG' if filters else 'CT-DDPG',filters=bool(filters),seed=seed,
          settings=s,history=history,best_dev_mean=best if math.isfinite(best) else None,
          best_mixture_mean=best if math.isfinite(best) else None,best_round=best_round,
          best_checkpoint_transitions=best_round*s['n_env']*160,actual_transitions=(r+1)*s['n_env']*160,
          development_seed=761000000+seed,training_seed_base=760000000+seed,initialization_seed=760000000+1000*seed,
          core_sha256=physics_hashes()['environment'],nominal_sha256=physics_hashes()['nominal'],source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          episode_starts=row['episode_starts'],completed_episodes=row['completed_episodes'],
          wall_seconds=time.perf_counter()-t0,training_seconds=time.perf_counter()-t0,
          training_complete=r==s['rounds']-1,status='complete' if r==s['rounds']-1 else 'running',
          stop_reason='fixed_predeclared_transition_budget',finite_gradients_and_losses=True,
          selection='Highest equal-weight AI/Human development mean at predeclared six-round checks',
          reserved_confirmation_or_final_accessed=False,
          algorithm_caveat='Integrated squared martingale residual contains simulation noise; fixed budget does not establish convergence.')
        dump(OUT/f'{tag}_training.json',report);print(json.dumps(dict(method=tag,**row)),flush=True)
    assert physics_hashes()==hashes;return report


@torch.no_grad()
def audit(filters,seed=1,n=1024,device=DEVICE,path=None):
    source=checkpoint_path(filters,seed,frozen=True) if path is None else Path(path)
    pack=torch.load(source,map_location=device,weights_only=False)
    actor=Actor(filters,pack['settings']).to(device);actor.load_state_dict(pack['actor'])
    value=Value(filters,pack['settings']).to(device);value.load_state_dict(pack['value']);results=[]
    OUT.mkdir(parents=True,exist_ok=True)
    for initial,label in ((1,'AI'),(0,'Human')):
        env=core.DynamicEnv(n=n,seed=761000000+seed,device=device,initial_regime=initial)
        initial_value=value(env.state)*SCALE;total=torch.zeros(n,device=device);residuals=[];regimes=[]
        for _ in range(160):
            s=env.state.clone();old=value(s)*SCALE;regimes.append(s[:,2].clone())
            nxt,reward,_,info=env.step(actor(s));total+=reward
            residuals.append(value(nxt)*SCALE-old+info['reward_running'])
        res=torch.stack(residuals);regimes=torch.stack(regimes);gap=initial_value-total
        stats=lambda x:dict(mean=float(x.double().mean()),se=float(x.double().std(unbiased=True)/math.sqrt(len(x))),n=len(x))
        row=dict(filters=filters,seed=seed,initial_regime=label,checkpoint_round=pack['round'],
          checkpoint_transitions=pack['transitions'],development_seed=761000000+seed,
          development_return=stats(total),initial_value_prediction=float(initial_value.mean()),
          critic_minus_development_return=stats(gap),integrated_martingale=stats(res.sum(0)),
          one_step_residual_rmse=float(res.square().mean().sqrt()),validity=env.check(),
          regime={},reserved_confirmation_or_final_accessed=False,
          note='Same development panel used for checkpoint selection; diagnostic only. Centering the rate at the policy is algebraic, not evidence of accuracy.')
        for i,name in ((0,'Human'),(1,'AI')):
            rr=res[regimes==i];row['regime'][name]=dict(occupancy=float((regimes==i).float().mean()),mean_residual_rate=float(rr.mean()/.05) if len(rr) else None,one_step_rmse=float(rr.square().mean().sqrt()) if len(rr) else None)
        results.append(row)
    dump(OUT/f'ct_{"on" if filters else "off"}_seed{seed}_development_diagnostics.json',results)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--filters', choices=['on', 'off'], default='on')
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--device', default=DEVICE)
    parser.add_argument('--rounds', type=int, default=96)
    parser.add_argument('--worlds', type=int, default=1024)
    parser.add_argument('--updates-per-round', type=int, default=128)
    parser.add_argument('--batch', type=int, default=512)
    parser.add_argument('--actor-batch', type=int, default=1024)
    parser.add_argument('--capacity-episodes', type=int, default=2048)
    parser.add_argument('--eval-episodes', type=int, default=1024)
    parser.add_argument('--eval-every', type=int, default=6)
    args = parser.parse_args()
    if args.worlds <= 0 or args.worlds % 2 or args.rounds <= 0:
        parser.error('worlds must be positive and even; rounds must be positive.')
    settings = {name: getattr(args, name) for name in (
        'rounds', 'updates_per_round', 'batch', 'actor_batch',
        'capacity_episodes', 'eval_episodes', 'eval_every')}
    settings['n_env'] = args.worlds
    train(args.filters == 'on', args.seed, settings, device=args.device)


if __name__ == '__main__':
    main()
