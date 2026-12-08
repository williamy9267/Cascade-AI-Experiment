"""GPU-batched project dynamics with Hawkes risk and a corrupted AI recommender.
Raw47 = [t,x,I,Z(20,2),h,NS,NA,E], where h is the raw AI recommendation.
RL features46 exclude E and the nominal action; raw h is hidden in Human mode.
Physical model is the common finite positive exponential Hawkes lift.
GPU integration freezes coefficients on microsteps only, uses common Poisson
embedding proposals/marks, exact linear decay, and charges mathematical QV.
"""
from __future__ import annotations
from dataclasses import dataclass,asdict
from pathlib import Path
import json,math,time
import numpy as np
import torch
from .kernel import fit_lift,BETAS as _BETAS
from .nominal import NominalAI
from .paths import ROOT, CHECKPOINTS, RUNS
OUT=RUNS/'environment'
AI_BASE=1.5
DIM=47
T=8.
THETA=2.
BETAS=np.asarray(_BETAS,dtype=np.float32)
WEIGHTS,KERNEL_AUDIT=fit_lift()
_NOMINAL=None
_CACHE={}
@dataclass
class Config:
    T:float=8.
    theta:float=2.
    dt:float=.01
    decision_dt:float=.05
    rho_half:float=25.
    human_base:float=3.25
    ai_base:float=AI_BASE
    switch_cost:float=.2
    intensity_cost:float=.15

def tensors(device='cuda',dtype=torch.float32):
    key=(str(device),dtype)
    if key not in _CACHE:
        beta=torch.as_tensor(BETAS,device=device,dtype=dtype)
        w=torch.as_tensor(WEIGHTS,device=device,dtype=dtype)
        _CACHE[key]=(beta,w,torch.tensor([.35,.25],device=device,dtype=dtype),torch.tensor([[.4,.1],[.1,.4]],device=device,dtype=dtype))
    return _CACHE[key]
def nominal(t,x):
    global _NOMINAL
    if _NOMINAL is None:_NOMINAL=NominalAI()
    return _NOMINAL.tensor_center(t,x)
def configure_nominal(path):
    """Use an explicitly supplied DGM action table for subsequent simulations.

    Also configures newly created oracle equations in the current process.
    Frozen published checkpoints are never modified.
    """
    global _NOMINAL
    from . import nominal as nominal_module
    nominal_module.DEFAULT_PATH=Path(path).resolve()
    _NOMINAL=NominalAI(nominal_module.DEFAULT_PATH)
    return _NOMINAL

def utility(x):return x+.5*torch.tanh(x-1.)
def terminal(x):return 1.2*utility(x)
def rates(z,e):
    if z.shape[-1]==40:z=z.reshape(*z.shape[:-1],20,2)
    _,w,mu,B=tensors(z.device,z.dtype)
    return mu+(1-e[...,None])*((z*w[:,None]).sum(-2)@B.T)
def noise_scale(L):return .0125+.0775*L/(.75+L)
def features(raw,filters=True,oracle=False):
    """Only allowed policy information, including exact raw-recommendation masking."""
    if raw.shape[-1]!=DIM:raise ValueError('Expected raw47, including private error state')
    beta,_,_,_=tensors(raw.device,raw.dtype)
    scale=torch.maximum(torch.ones_like(beta),-torch.expm1(-8*beta)/beta).repeat_interleave(2)
    z=(raw[...,3:43]/scale).clamp(0,12)
    if not filters:z=z*0
    h=raw[...,43:44]
    if not oracle:h=torch.where(raw[...,2:3]>.5,h,torch.zeros_like(h))
    return torch.cat((raw[...,:1]/4-1,(raw[...,1:2]/3).clamp(-8,8),2*raw[...,2:3]-1,z,h.clamp(-8,4),torch.log1p(raw[...,44:46].clamp_min(0))/math.log(51)),-1)
def spec():
    return dict(model='DGM_nominal_plus_OU_jump_error',theta=THETA,initial=dict(t=0,x=0,I=1,Z=0,E=0,raw_recommendation='a_star(0,0)+E0'),
       bounds=[1,1,4],T=8.,simulation_dt=.01,decision_dt=.05,mu=[.35,.25],B=[[.4,.1],[.1,.4]],
       beta=BETAS.tolist(),weights=np.asarray(WEIGHTS).tolist(),kernel=KERNEL_AUDIT,
       sigma='.16+.04*applied_action',gamma='.1+1.1*L/(1+L)',E_drift='-theta*E',E_noise='sqrt(2*theta)*(.0125+.0775*L/(.75+L))',recommendation='a_hat_raw=a_star(t,x)+E; a_hat=clip(a_hat_raw,0,1)',nominal_method='project-only HJB with intrinsic QV penalty25*sigma(a)^2 solved by DGM; fast DGM-derived action table',
       state_marks=[.1,.45],action_marks=[.35,.85],cost_H='3.25+.75*a^2+1.25*e^2',cost_A=f'{AI_BASE}+a_hat^2',
       qv_penalty=25.,switch_cost=.2,intensity_cost=.15,oracle_info='current E in both regimes and known model, including frozen DGM nominal policy',
       RL_info='t,x,I,counts,same40filters; raw recommendation only in AI; no nominal action or E input',
       integration='coefficient-frozen microsteps, common PRM thinning, event-age exact filter decay, OU exact zero-center error step; h recomputed from current t,x,E; approximate within-microstep feedback',
       reward='undiscounted running reward minus actual continuous+jump QV and switching costs plus g once',
       raw_state_dimension=47,RL_feature_dimension=46)

class DynamicEnv:
    def __init__(self,n=512,seed=0,dt=.01,decision_dt=.05,device='cuda',mode='switching',config=None,initial_regime=None):
        self.n=int(n);self.device=torch.device(device);self.dt=float(dt);self.decision_dt=float(decision_dt)
        self.config=config or Config(dt=dt,decision_dt=decision_dt)
        self.mode=mode;self.seed=int(seed);self.substeps=int(round(decision_dt/dt))
        if abs(self.substeps*dt-decision_dt)>1e-9:raise ValueError('decision_dt must be multiple of dt')
        self.beta,self.weights,self.mu,self.B=tensors(self.device)
        self.dom=32.;self.slots=10
        self.slot=torch.arange(self.slots,device=self.device)[None,:]
        self.g_normal=torch.Generator(device=self.device).manual_seed(self.seed+11003)
        self.g_prm=torch.Generator(device=self.device).manual_seed(self.seed+22003)
        self.g_mark=torch.Generator(device=self.device).manual_seed(self.seed+33003)
        self.proposal_means=torch.full((self.n,3),self.dom*self.dt,device=self.device)
        self.proposal_means[:,2]=4*self.dt
        self._initial=torch.zeros((self.n,DIM),device=self.device)
        self._initial[:,2]=0. if mode in ('human','directed_only') else 1.
        if initial_regime is not None:
            if initial_regime not in (0,1):raise ValueError('initial_regime must be Human0 or AI1')
            if mode in ('human','directed_only') and initial_regime!=0:raise ValueError('Fixed Human starts in Human')
            if mode in ('ai','autonomous') and initial_regime!=1:raise ValueError('Fixed AI starts in AI')
            self._initial[:,2]=float(initial_regime)
        self._initial[:,43]=nominal(self._initial[:,0],self._initial[:,1])
        self.state=self._initial.clone();self.steps=0
        self.invalid=torch.zeros((),dtype=torch.bool,device=self.device)
        self.max_lambda=torch.zeros((),device=self.device)
        self._init_stats()
    def _init_stats(self):
        self.stats={k:torch.zeros(self.n,device=self.device) for k in ('value','qv','qv_diff','qv_jump','operating','running','rate_cost','switch_cost','human_time','switches','human_a','human_e','human_nu','ai_nu','state_events','action_events','h_negative_time')}
    def reset(self):
        self.state=self._initial.clone();self._init_stats();return self.state
    def reset_done(self,mask):
        self.state[mask]=self._initial[mask]
        for v in self.stats.values():v[mask]=0
        return self.state
    def check(self):
        if bool(self.invalid):raise RuntimeError('PRM bound/slots exceeded or nonfinite dynamics; results invalid, increase domination and rerun.')
        return {'status':'passed','max_intensity':float(self.max_lambda),'dominating_rate':self.dom,'slots':self.slots}
    @torch.no_grad()
    def step(self,actions):
        u=actions.to(device=self.device,dtype=torch.float32).clamp_min(0).minimum(torch.tensor([1.,1.,4.],device=self.device))
        if u.shape!=(self.n,3):raise ValueError('physical actions must be n by3')
        s=self.state.clone();reward=torch.zeros(self.n,device=self.device)
        a,e,nu=u.unbind(-1)
        if self.mode!='switching':nu=nu*0
        dt=self.dt;beta_decay=torch.exp(-self.beta*dt)
        xd=math.exp(-.18*dt);xf=(1-xd)/.18;xnoise=math.sqrt((1-xd*xd)/.36)
        hd=math.exp(-self.config.theta*dt);hnoise=math.sqrt(1-hd*hd)
        for _ in range(self.substeps):
            t,x,I=s[:,0],s[:,1],s[:,2];h=s[:,43];error=s[:,46];z=s[:,3:43].reshape(self.n,20,2)
            active=t<8-1e-5
            human=I<.5;alpha=torch.where(human,a,h.clamp(0,1));eff=torch.where(human,e,.01)
            lam=rates(z,eff);L=lam.sum(-1);sig=.16+.04*alpha;gam=.1+1.1*L/(1+L);var=sig.square()+gam.square()
            self.max_lambda=torch.maximum(self.max_lambda,lam.max())
            self.invalid|=(lam>self.dom).any()
            normals=torch.randn((self.n,3),device=self.device,generator=self.g_normal)
            # Fixed candidate-independent proposal count and mark streams are a common PRM.
            counts=torch.poisson(self.proposal_means,generator=self.g_prm).long()
            self.invalid|=(counts>self.slots).any()
            uniforms=torch.rand((self.n,3,self.slots,3),device=self.device,generator=self.g_mark)
            present=self.slot[:,None,:]<counts[:,:,None]
            threshold=torch.cat((lam/self.dom,nu[:,None]/4),-1)
            accepted=present&(uniforms[:,:,:,0]<threshold[:,:,None])&active[:,None,None]
            state_marks=.1+.35*uniforms[:,0,:,1]
            action_marks=.35+.5*uniforms[:,1,:,1]
            S=accepted[:,0,:];A=accepted[:,1,:];switch=accepted[:,2,:].sum(-1).float()
            jumpq=(state_marks.square()*S).sum(-1)
            remS=dt*(1-uniforms[:,0,:,2]);remA=dt*(1-uniforms[:,1,:,2])
            dxjump=(state_marks*S*torch.exp(-.18*remS)).sum(-1)
            dEjump=(action_marks*A*torch.exp(-self.config.theta*remA)).sum(-1)
            continuous=var*dt;oper=torch.where(human,self.config.human_base+.75*a.square()+1.25*e.square(),self.config.ai_base+alpha.square())*dt
            running=.1*utility(x)*dt;ratecost=.15*nu.square()*dt;swcost=.2*switch
            dr=(running-oper-ratecost-25*(continuous+jumpq)-swcost)*active
            reward+=dr
            xnew=x*xd+alpha*xf+xnoise*(sig*normals[:,0]+gam*normals[:,1])-dxjump
            Enew=error*hd+noise_scale(L)*hnoise*normals[:,2]-dEjump
            hnew=nominal((t+dt).clamp_max(8),xnew)+Enew
            znew=z*beta_decay[None,:,None]
            znew[:,:,0]+=(torch.exp(-self.beta[None,:,None]*remS[:,None,:])*S[:,None,:]).sum(-1)
            znew[:,:,1]+=(torch.exp(-self.beta[None,:,None]*remA[:,None,:])*A[:,None,:]).sum(-1)
            Inew=torch.remainder(I+switch,2.)
            if self.mode in ('human','directed_only'):Inew=I*0
            elif self.mode in ('ai','autonomous'):Inew=I*0+1
            nS=S.sum(-1).float();nA=A.sum(-1).float()
            s[:,0]=torch.where(active,t+dt,t);s[:,1]=torch.where(active,xnew,x);s[:,2]=Inew
            s[:,3:43]=torch.where(active[:,None,None],znew,z).reshape(self.n,40);s[:,43]=torch.where(active,hnew,h);s[:,46]=torch.where(active,Enew,error)
            s[:,44]+=nS;s[:,45]+=nA
            additions={'qv':continuous+jumpq,'qv_diff':continuous,'qv_jump':jumpq,'operating':oper,'running':running,
                'rate_cost':ratecost,'switch_cost':swcost,'human_time':human.float()*dt,'switches':switch,
                'human_a':human*a*dt,'human_e':human*e*dt,'human_nu':human*nu*dt,'ai_nu':(~human)*nu*dt,
                'state_events':nS,'action_events':nA,'h_negative_time':(h<0).float()*dt}
            for k,v in additions.items():self.stats[k]+=v*active
        # Set decision times by rounding to avoid accumulated float drift.
        s[:,0]=(torch.round(s[:,0]/self.decision_dt)*self.decision_dt).clamp_max(8)
        s[:,43]=nominal(s[:,0],s[:,1])+s[:,46]
        done=s[:,0]>=8-1e-5
        newly_done=done&(self.state[:,0]<8-1e-5)
        reward+=terminal(s[:,1])*newly_done
        self.state=s;self.stats['value']+=reward;self.steps+=1
        self.invalid|=(~torch.isfinite(s)).any()
        if self.steps%200==0:self.check()
        info={'dt':self.decision_dt,'reward_running':reward-terminal(s[:,1])*newly_done,'terminal_reward':terminal(s[:,1])*newly_done,
              'qv':self.stats['qv'],'human_time':self.stats['human_time'],'switches':self.stats['switches']}
        return self.state,reward,done,info

class FixedPolicy:
    def __init__(self,a=.5,e=.5,nu=0):self.u=[a,e,nu]
    def act(self,s):return torch.tensor(self.u,device=s.device).expand(len(s),3)

@torch.no_grad()
def evaluate(policy,n=1024,seed=641000000,dt=.01,decision_dt=.05,mode='switching',trace=False,device='cuda',initial_regime=None):
    env=DynamicEnv(n,seed,dt,decision_dt,device,mode,initial_regime=initial_regime)
    states=[];actions=[];values=[];qvs=[]
    for _ in range(int(round(8/decision_dt))):
        if trace:states.append(env.state.clone());values.append(env.stats['value'].clone());qvs.append(env.stats['qv'].clone())
        # Oracle policy enables autograd internally for HJB derivatives.
        u=policy.act(env.state)
        if trace:actions.append(u.detach().clone())
        env.step(u)
    validity=env.check()
    result={k:v.detach().clone() for k,v in env.stats.items()}
    result.update(x=env.state[:,1].clone(),h=env.state[:,43].clone(),E=env.state[:,46].clone(),terminal_project=terminal(env.state[:,1]),
                  human_fraction=env.stats['human_time']/8,volatility=(env.stats['qv']/8).sqrt(),validity=validity)
    if trace:
        states.append(env.state.clone());values.append(env.stats['value'].clone());qvs.append(env.stats['qv'].clone())
        result['trace']={'state':torch.stack(states),'action':torch.stack(actions),'value':torch.stack(values),'qv':torch.stack(qvs)}
    return result

def summary(result):
    out={}
    for k,v in result.items():
        if torch.is_tensor(v) and v.ndim==1:
            v=v.double();out[k]=dict(mean=float(v.mean()),se=float(v.std(unbiased=True)/math.sqrt(len(v))))
    return out

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'protocol.json').write_text(json.dumps(spec(),indent=2),encoding='utf-8')
    torch.set_num_threads(1)
    start=time.perf_counter();r=evaluate(FixedPolicy(),n=1024)
    print(json.dumps(dict(seconds=time.perf_counter()-start,summary=summary(r),validity=r['validity']),indent=2))
