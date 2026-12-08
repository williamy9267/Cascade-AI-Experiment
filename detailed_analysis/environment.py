"""Scenario-aware replica of the frozen baseline simulator, with evaluation logs.

The policy always observes the ORIGINAL 40 event-history filters beta=k/4.
For tau != 1 a separate, private filter bank generates physical intensities:
weights_tau=weights/tau, beta_tau=beta/tau. Thus the entire fitted kernel is
rescaled in time and its infinite-horizon integral remains unchanged. Neither
the private bank nor intensities are added to raw47 or the policy features.

All integration, PRM random streams, microstep regime accounting, actor inputs,
and baseline numerical operation order match cascade_ai.environment. At a
microstep, coefficients/regime are frozen at its left endpoint; all accepted
switches affect the endpoint regime. Sparse incident regimes therefore refer to
that coefficient-frozen regime, not a hypothetical within-step re-simulation.
"""
from __future__ import annotations

from dataclasses import replace
from numbers import Integral
import math
import numpy as np
import torch

from cascade_ai import environment as base
from .specs import Scenario, get_scenario

Config = base.Config
DIM, T, THETA = base.DIM, base.T, base.THETA
BETAS, WEIGHTS = base.BETAS, base.WEIGHTS
features, utility, terminal, noise_scale = base.features, base.utility, base.terminal, base.noise_scale
FixedPolicy, summary = base.FixedPolicy, base.summary
_NOMINAL = base._NOMINAL
_SCENARIO = get_scenario("baseline")
_PROPOSAL_SLOTS = 10


def _validate_proposal_slots(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError("proposal_slots must be an integer >= 1")
    return int(value)


def configure(scenario: str | Scenario = "baseline", proposal_slots=10) -> Scenario:
    """Select scenario and explicit PRM capacity for subsequent environments.

    Capacity changes do not change the Poisson law but do change the random mark
    stream layout. Use one declared capacity across every compared configuration.
    """
    global _SCENARIO, _PROPOSAL_SLOTS
    selected = get_scenario(scenario)
    slots = _validate_proposal_slots(proposal_slots)
    _SCENARIO, _PROPOSAL_SLOTS = selected, slots
    return _SCENARIO


def configure_nominal(path):
    global _NOMINAL
    _NOMINAL = base.configure_nominal(path)
    return _NOMINAL


def nominal(t, x):
    global _NOMINAL
    result = base.nominal(t, x)
    _NOMINAL = base._NOMINAL
    return result


class DynamicEnv(base.DynamicEnv):
    """Drop-in training environment; set record=True only for final evaluation.

    finish_trace returns NumPy arrays with dense fields shaped [microstep,path].
    ``t`` gives the microstep left endpoints. ``I``, ``X``, ``e``, ``nu``,
    ``alpha`` and intensities are left-endpoint values; event count fields count
    events inside that microstep. Sparse arrays ``event_path``, ``event_time``,
    ``event_kind``, ``event_regime`` and ``event_proposal_time`` have one row
    per accepted event, with
    kind 0=state, 1=action, 2=takeover (AI->Human), 3=delegation (Human->AI).
    Incident event_time is its sampled accepted event time. Switch event_time
    is the actual microstep endpoint when the regime update is applied; the
    original sampled time is retained separately as event_proposal_time.
    Multiple switches at an endpoint are ordered by their proposal times.
    Every accepted switch is logged, including multiple switches in one step.
    Device tensors are copied in bounded blocks instead of at every microstep.
    """

    DENSE_KEYS = ("I", "X", "e", "nu", "alpha", "lambda_S", "lambda_A",
                  "state_events", "action_events", "takeovers", "delegations")
    EXTRA_STATS = ("human_fixed", "human_action_cost", "human_effort_cost", "ai_fixed", "ai_action_cost",
                   "state_events_human", "state_events_ai", "action_events_human", "action_events_ai",
                   "takeovers", "delegations")

    def __init__(self, n=512, seed=0, dt=.01, decision_dt=.05, device="cuda", mode="switching",
                 config=None, initial_regime=None, *, scenario=None, record=False, trace_flush_steps=50,
                 detailed_stats=False, proposal_slots=None):
        self.scenario = get_scenario(scenario) if scenario is not None else _SCENARIO
        selected_slots = _validate_proposal_slots(_PROPOSAL_SLOTS if proposal_slots is None else proposal_slots)
        cfg = config or Config(dt=dt, decision_dt=decision_dt)
        cfg = replace(cfg, human_base=cfg.human_base*self.scenario.human_cost,
                      switch_cost=cfg.switch_cost*self.scenario.switch_fee)
        super().__init__(n, seed, dt, decision_dt, device, mode, cfg, initial_regime)
        self.slots = selected_slots
        self.slot = torch.arange(self.slots, device=self.device)[None,:]
        self.physical_beta = self.beta if self.scenario.timescale == 1 else self.beta/self.scenario.timescale
        self.physical_weights = self.weights if self.scenario.timescale == 1 else self.weights/self.scenario.timescale
        self.B = self.B if self.scenario.excitation == 1 else self.B*self.scenario.excitation
        self._physical_z = torch.zeros((self.n, 20, 2), device=self.device)
        self.record = bool(record)
        self.detailed_stats = bool(detailed_stats or record)
        self.trace_flush_steps = int(trace_flush_steps)
        if self.trace_flush_steps < 1:
            raise ValueError("trace_flush_steps must be positive")
        self._clear_trace()
        # Synchronize this public module pointer for native.frozen_hashes().
        global _NOMINAL
        _NOMINAL = base._NOMINAL

    def _init_stats(self):
        super()._init_stats()
        self.stats.update({k:torch.zeros(self.n, device=self.device) for k in self.EXTRA_STATS})

    def _clear_trace(self):
        self._trace_pending = []
        self._trace_blocks = []
        self._event_blocks = []

    def reset(self):
        state = super().reset()
        self._physical_z.zero_()
        self._clear_trace()
        return state

    def reset_done(self, mask):
        if self.record:
            raise RuntimeError("Tracing supports complete evaluation episodes only; do not reset individual paths")
        state = super().reset_done(mask)
        self._physical_z[mask] = 0
        return state

    def physical_rates(self, z, effort):
        return self.mu + (1-effort[...,None])*((z*self.physical_weights[:,None]).sum(-2)@self.B.T)

    def _record_step(self, t, I, x, eff, nu, alpha, lam, nS, nA, takeovers, delegations, accepted, uniforms):
        dense = torch.stack((I, x, eff, nu, alpha, lam[:,0], lam[:,1], nS, nA, takeovers, delegations), 0)
        times = t[:,None,None] + self.dt*uniforms[:,:,:,2]
        self._trace_pending.append((t[0].detach().clone(), dense.detach(), accepted.detach(), times.detach()))
        if len(self._trace_pending) >= self.trace_flush_steps:
            self._flush_trace()

    def _flush_trace(self):
        if not self._trace_pending:
            return
        rows = self._trace_pending
        times = torch.stack([r[0] for r in rows]).cpu().numpy()
        dense = torch.stack([r[1] for r in rows]).cpu().numpy()
        accepted = torch.stack([r[2] for r in rows]).cpu().numpy()
        event_times = torch.stack([r[3] for r in rows]).cpu().numpy()
        self._trace_pending = []
        self._trace_blocks.append((times, dense))
        step, path, kind, slot = np.nonzero(accepted)
        if not len(path):
            return
        event_time = event_times[step,path,kind,slot]
        event_proposal_time = event_time.copy()
        regime = dense[step,0,path].astype(np.int8)
        event_kind = kind.astype(np.int8)
        switches = np.flatnonzero(kind == 2)
        if len(switches):
            # Consecutive switch directions must alternate even when two or more
            # switches fall inside one microstep. Candidate slots are unordered.
            order = np.lexsort((event_time[switches], path[switches], step[switches]))
            idx = switches[order]
            group = step[idx]*self.n + path[idx]
            starts = np.r_[True, group[1:] != group[:-1]]
            rank = np.arange(len(idx)) - np.maximum.accumulate(np.where(starts,np.arange(len(idx)),0))
            pre_regime = np.remainder(regime[idx] + rank, 2).astype(np.int8)
            regime[idx] = pre_regime
            event_kind[idx] = np.where(pre_regime == 1, 2, 3)
            event_time[idx] = times[step[idx]] + self.dt
        self._event_blocks.append({"event_path":path.astype(np.int32), "event_time":event_time,
                                   "event_proposal_time":event_proposal_time,
                                   "event_kind":event_kind, "event_regime":regime})

    def finish_trace(self):
        if not self.record:
            raise RuntimeError("Construct DynamicEnv with record=True to collect a trace")
        self._flush_trace()
        if not self._trace_blocks:
            out = {"t":np.empty(0,dtype=np.float32)}
            out.update({k:np.empty((0,self.n),dtype=np.float32) for k in self.DENSE_KEYS})
        else:
            out = {"t":np.concatenate([b[0] for b in self._trace_blocks])}
            dense = np.concatenate([b[1] for b in self._trace_blocks],axis=0)
            out.update({k:dense[:,j,:] for j,k in enumerate(self.DENSE_KEYS)})
        for k, dtype in (("event_path",np.int32),("event_time",np.float32),("event_proposal_time",np.float32),("event_kind",np.int8),("event_regime",np.int8)):
            out[k] = np.concatenate([b[k] for b in self._event_blocks]) if self._event_blocks else np.empty(0,dtype=dtype)
        return out

    @torch.no_grad()
    def step(self, actions):
        # Keep baseline arithmetic and random draw ordering for reproducible reuse.
        u=actions.to(device=self.device,dtype=torch.float32).clamp_min(0).minimum(torch.tensor([1.,1.,4.],device=self.device))
        if u.shape!=(self.n,3):raise ValueError('physical actions must be n by3')
        s=self.state.clone();reward=torch.zeros(self.n,device=self.device)
        a,e,nu=u.unbind(-1)
        if self.mode!='switching':nu=nu*0
        dt=self.dt;beta_decay=torch.exp(-self.beta*dt)
        physical_decay=torch.exp(-self.physical_beta*dt) if self.scenario.timescale != 1 else beta_decay
        xd=math.exp(-.18*dt);xf=(1-xd)/.18;xnoise=math.sqrt((1-xd*xd)/.36)
        hd=math.exp(-self.config.theta*dt);hnoise=math.sqrt(1-hd*hd)
        for _ in range(self.substeps):
            t,x,I=s[:,0],s[:,1],s[:,2];h=s[:,43];error=s[:,46];z=s[:,3:43].reshape(self.n,20,2)
            active=t<8-1e-5
            human=I<.5;alpha=torch.where(human,a,h.clamp(0,1));eff=torch.where(human,e,.01)
            physical_z=z if self.scenario.timescale == 1 else self._physical_z
            lam=self.physical_rates(physical_z,eff);L=lam.sum(-1);sig=.16+.04*alpha;gam=.1+1.1*L/(1+L);var=sig.square()+gam.square()
            self.max_lambda=torch.maximum(self.max_lambda,lam.max())
            self.invalid|=(lam>self.dom).any()
            normals=torch.randn((self.n,3),device=self.device,generator=self.g_normal)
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
            running=.1*utility(x)*dt;ratecost=.15*nu.square()*dt;swcost=self.config.switch_cost*switch
            dr=(running-oper-ratecost-25*(continuous+jumpq)-swcost)*active
            reward+=dr
            xnew=x*xd+alpha*xf+xnoise*(sig*normals[:,0]+gam*normals[:,1])-dxjump
            Enew=error*hd+noise_scale(L)*hnoise*normals[:,2]-dEjump
            hnew=nominal((t+dt).clamp_max(8),xnew)+Enew
            znew=z*beta_decay[None,:,None]
            znew[:,:,0]+=(torch.exp(-self.beta[None,:,None]*remS[:,None,:])*S[:,None,:]).sum(-1)
            znew[:,:,1]+=(torch.exp(-self.beta[None,:,None]*remA[:,None,:])*A[:,None,:]).sum(-1)
            if self.scenario.timescale != 1:
                physical_new=physical_z*physical_decay[None,:,None]
                physical_new[:,:,0]+=(torch.exp(-self.physical_beta[None,:,None]*remS[:,None,:])*S[:,None,:]).sum(-1)
                physical_new[:,:,1]+=(torch.exp(-self.physical_beta[None,:,None]*remA[:,None,:])*A[:,None,:]).sum(-1)
                self._physical_z=torch.where(active[:,None,None],physical_new,physical_z)
            Inew=torch.remainder(I+switch,2.)
            if self.mode in ('human','directed_only'):Inew=I*0
            elif self.mode in ('ai','autonomous'):Inew=I*0+1
            nS=S.sum(-1).float();nA=A.sum(-1).float()
            if self.detailed_stats:
                takeovers=torch.floor((switch+(~human).float())/2)
                delegations=switch-takeovers
            if self.record:
                self._record_step(t,I,x,eff,nu,alpha,lam,nS,nA,takeovers,delegations,accepted,uniforms)
            s[:,0]=torch.where(active,t+dt,t);s[:,1]=torch.where(active,xnew,x);s[:,2]=Inew
            s[:,3:43]=torch.where(active[:,None,None],znew,z).reshape(self.n,40);s[:,43]=torch.where(active,hnew,h);s[:,46]=torch.where(active,Enew,error)
            s[:,44]+=nS;s[:,45]+=nA
            additions={'qv':continuous+jumpq,'qv_diff':continuous,'qv_jump':jumpq,'operating':oper,'running':running,
                'rate_cost':ratecost,'switch_cost':swcost,'human_time':human.float()*dt,'switches':switch,
                'human_a':human*a*dt,'human_e':human*e*dt,'human_nu':human*nu*dt,'ai_nu':(~human)*nu*dt,
                'state_events':nS,'action_events':nA,'h_negative_time':(h<0).float()*dt}
            if self.detailed_stats:
                additions.update({
                'human_fixed':human*self.config.human_base*dt,'human_action_cost':human*.75*a.square()*dt,
                'human_effort_cost':human*1.25*e.square()*dt,'ai_fixed':(~human)*self.config.ai_base*dt,
                'ai_action_cost':(~human)*alpha.square()*dt,'state_events_human':human*nS,'state_events_ai':(~human)*nS,
                'action_events_human':human*nA,'action_events_ai':(~human)*nA,'takeovers':takeovers,'delegations':delegations})
            for k,v in additions.items():self.stats[k]+=v*active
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


@torch.no_grad()
def evaluate(policy,n=1024,seed=641000000,dt=.01,decision_dt=.05,mode='switching',trace=False,
             device='cuda',initial_regime=None,*,record=False,scenario=None,trace_flush_steps=50,proposal_slots=None):
    """Trainer-compatible evaluation, with optional richer microstep traces."""
    env=DynamicEnv(n,seed,dt,decision_dt,device,mode,initial_regime=initial_regime,
                   scenario=scenario,record=record or trace,trace_flush_steps=trace_flush_steps,detailed_stats=True,
                   proposal_slots=proposal_slots)
    for _ in range(int(round(8/decision_dt))):
        env.step(policy.act(env.state))
    result={k:v.detach().clone() for k,v in env.stats.items()}
    result.update(x=env.state[:,1].clone(),h=env.state[:,43].clone(),E=env.state[:,46].clone(),
                  terminal_project=terminal(env.state[:,1]),human_fraction=env.stats['human_time']/8,
                  volatility=(env.stats['qv']/8).sqrt(),validity=env.check())
    if record or trace:
        result['trace']=env.finish_trace()
    return result
