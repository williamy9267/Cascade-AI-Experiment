"""Reproduce the selected GPU sample path with dense observation-only tracing."""
from pathlib import Path
import inspect,textwrap,json,math,time
import numpy as np
import pandas as pd
import torch
from . import environment as C
from . import native as P
from .networks import RegimeNet, feature
from .paths import DATA, RUNS, CHECKPOINTS
BATCH = 4096

def sha(path):
    return __import__('hashlib').sha256(Path(path).read_bytes()).hexdigest()

def dump(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2),encoding='utf-8')

def guards():
    return dict(checkpoint='checkpoints/rl/ppo_on_seed1_best.pt',
                checkpoint_sha256=sha(CHECKPOINTS/'rl/ppo_on_seed1_best.pt'),
                nominal_sha256=sha(CHECKPOINTS/'nominal/solution.npz'))

class TraceEnv(C.DynamicEnv):
    def setup_trace(self,lane):
        self.lane=lane;self.before=[];self.after=[]
    def _trace_before(self,s,u,lam,alpha,eff,accepted,state_marks,action_marks,uniforms,reward):
        k=self.lane
        self.before.append(dict(state=s[k].clone(),u=u[k].clone(),lam=lam[k].clone(),alpha=alpha[k].clone(),eff=eff[k].clone(),accepted=accepted[k].clone(),marks=torch.stack((state_marks[k],action_marks[k])),offset=uniforms[k,:,:,2].clone(),value=(self.stats['value'][k]+reward[k]).clone(),qv=self.stats['qv'][k].clone(),qv_diff=self.stats['qv_diff'][k].clone(),qv_jump=self.stats['qv_jump'][k].clone()))
    def _trace_after(self,s,reward):
        k=self.lane
        self.after.append(dict(state=s[k].clone(),value=(self.stats['value'][k]+reward[k]).clone(),qv=self.stats['qv'][k].clone(),qv_diff=self.stats['qv_diff'][k].clone(),qv_jump=self.stats['qv_jump'][k].clone()))

def instrument():
    source=textwrap.dedent(inspect.getsource(C.DynamicEnv.step))
    before='        self._trace_before(s,u,lam,alpha,eff,accepted,state_marks,action_marks,uniforms,reward)\n'
    after='        self._trace_after(s,reward)\n'
    s=source.replace('        jumpq=(state_marks.square()*S).sum(-1)\n',before+'        jumpq=(state_marks.square()*S).sum(-1)\n')
    s=s.replace('        for k,v in additions.items():self.stats[k]+=v*active\n','        for k,v in additions.items():self.stats[k]+=v*active\n'+after)
    assert s!=source and s.replace(before,'').replace(after,'')==source
    ns=dict(C.__dict__);exec(compile(s,'instrumented_original_DynamicEnv.step','exec'),ns);TraceEnv.step=ns['step']
    return dict(original_step_sha256=__import__('hashlib').sha256(source.encode()).hexdigest(),only_observer_calls_added=True)

@torch.no_grad()
def replay(output_dir=None):
    if not torch.cuda.is_available():raise RuntimeError('Exact selected-path replay requires CUDA')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True
    C.configure_nominal(CHECKPOINTS/'nominal/solution.npz')
    output=Path(output_dir or RUNS/'sample_path');output.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter();frozen=guards();selected=json.loads((DATA/'sample_path/summary.json').read_text());seed=selected['batch_seed'];lane=selected['lane'];policy=P.load_policy('ppo',True)
    checks=instrument();env=TraceEnv(BATCH,seed,initial_regime=1);plain=C.DynamicEnv(BATCH,seed,initial_regime=1);env.setup_trace(lane)
    for decision in range(160):
        assert torch.equal(env.state,plain.state)
        u=policy.act(env.state);v=policy.act(plain.state);assert torch.equal(u,v)
        a,r,d,i=env.step(u);b,rr,dd,ii=plain.step(v)
        assert torch.equal(a,b) and torch.equal(r,rr) and torch.equal(d,dd)
    for k in env.stats:assert torch.equal(env.stats[k],plain.stats[k]),k
    for k in ('g_normal','g_prm','g_mark'):assert torch.equal(getattr(env,k).get_state(),getattr(plain,k).get_state())
    validity=env.check();assert len(env.before)==800
    pre={k:torch.stack([r[k] for r in env.before]).cpu().numpy() for k in env.before[0]}
    post={k:torch.stack([r[k] for r in env.after]).cpu().numpy() for k in env.after[0]}
    raw=np.concatenate((pre['state'],post['state'][-1:]),axis=0)
    # Exact numerical states are retained; displayed grid times remove float accumulation only.
    t=np.arange(801)*.01
    pack=torch.load(CHECKPOINTS/'rl/ppo_on_seed1_best.pt',map_location='cuda',weights_only=False);net=RegimeNet(46,1,pack['config']['hidden'],output_gain=1.).cuda();net.load_state_dict(pack['value']);net.eval()
    critic=np.full(801,np.nan);critic[np.arange(0,800,5)]=(50*net(feature(torch.as_tensor(raw[::5][:-1],device='cuda'),True)).squeeze(-1)).cpu().numpy()
    finalg=float(C.terminal(env.state[lane,1]));score=np.r_[pre['value']+C.terminal(torch.as_tensor(raw[:-1,1],device='cuda')).cpu().numpy(),float(env.stats['value'][lane])]
    effective_e=np.r_[pre['eff'],float(pre['eff'][-1])];effective_a=np.r_[pre['alpha'],float(raw[-1,43].clip(0,1)) if raw[-1,2]>.5 else pre['u'][-1,0]]
    lam=np.concatenate((pre['lam'],C.rates(env.state[lane:lane+1,3:43],torch.tensor(effective_e[-1:],device='cuda')).cpu().numpy()),axis=0)
    potential=C.rates(torch.as_tensor(raw[:,3:43],device='cuda'),torch.full((801,),.01,device='cuda')).sum(-1).cpu().numpy()
    df=pd.DataFrame(dict(t=t,X=raw[:,1],I=raw[:,2].astype(int),h=raw[:,43],E=raw[:,46],lambda_S=lam[:,0],lambda_A=lam[:,1],lambda_potential_AI=potential,nu=np.r_[pre['u'][:,2],pre['u'][-1,2]],a=effective_a,e=effective_e,qv=np.r_[pre['qv'],post['qv'][-1]],qv_diff=np.r_[pre['qv_diff'],post['qv_diff'][-1]],qv_jump=np.r_[pre['qv_jump'],post['qv_jump'][-1]],score=score,critic=critic,is_decision=np.r_[np.arange(800)%5==0,False],NS=raw[:,44],NA=raw[:,45]))
    events=[];switches=[]
    for j in range(800):
        acc=pre['accepted'][j];count=int(acc[2].sum());assert count<=1,'Selected illustration must not hide multiple within-step switches'
        if count:
            switches.append(dict(time=float(t[j+1]),from_regime=int(raw[j,2]),to_regime=int(raw[j+1,2]),nu_preswitch=float(pre['u'][j,2]),proposal_time=float(t[j]+.01*pre['offset'][j,2,np.flatnonzero(acc[2])[0]])))
        for kind in (0,1):
            for slot in np.flatnonzero(acc[kind]):
                mark=float(pre['marks'][j,kind,slot]);et=float(t[j]+.01*pre['offset'][j,kind,slot]); nextdec=min(800,int(math.ceil((j+1)/5)*5));sw=next((x for x in range(j+1,800) if pre['accepted'][x,2].any()),None)
                events.append(dict(time=et,kind='state' if kind==0 else 'action',regime=int(raw[j,2]),mark=mark,direct_qv_jump=mark**2 if kind==0 else 0.,t_left=float(t[j]),t_right=float(t[j+1]),X_step_change=float(raw[j+1,1]-raw[j,1]),score_step_change=float(score[j+1]-score[j]),lambda_before=float(pre['lam'][j].sum()),lambda_after=float(lam[j+1].sum()),nu_before=float(pre['u'][j,2]),next_decision_time=float(t[nextdec]),nu_next_decision=float(df.nu.iloc[nextdec]),nu_change=float(df.nu.iloc[nextdec]-pre['u'][j,2]),next_switch_time=float(t[sw+1]) if sw is not None else None,next_switch_delay=float(t[sw+1]-et) if sw is not None else None))
    bounds=[0]+[round(s['time']/.01) for s in switches]+[800];spells=[]
    for k,(left,right) in enumerate(zip(bounds[:-1],bounds[1:])):
        reg=int(raw[left,2]);decision_rows=df.iloc[left:right].query('is_decision');first=decision_rows.head(4);last=decision_rows.tail(4)
        er=[ev for ev in events if t[left]<=ev['time']<t[right]];pre_nu=float(pre['u'][right-1,2]);nu_early=float(first.nu.mean());nu_rise=pre_nu-nu_early;e_early=float(first.e.mean());e_late=float(last.e.mean());complete=right<800
        spells.append(dict(index=k,start=float(t[left]),end=float(t[right]),duration=float(t[right]-t[left]),regime=reg,completed=complete,event_count=len(er),nu_early=nu_early,nu_preswitch=pre_nu,nu_rise=nu_rise,e_early=e_early,e_late=e_late,e_drop=e_early-e_late,a_early=float(first.a.mean()),a_late=float(last.a.mean()),potential_AI_risk_start=float(potential[left]),potential_AI_risk_end=float(potential[right-1]),human_pattern=bool(reg==0 and complete and not er and e_early-e_late>=.04 and nu_rise>=.15 and pre_nu>=.3)))
    full=all(b['nu_rise']>=.1 for b in spells if b['completed']) and sum(b['human_pattern'] for b in spells)>=1 and 3<=len(switches)<=4 and min(b['duration'] for b in spells)>=.45
    assert full,spells
    stats={k:float(v[lane]) for k,v in env.stats.items()};assert np.diff(df.qv).min()>=0
    assert abs(stats['qv']-float((pre['marks'][:,0,:]**2*pre['accepted'][:,0,:]).sum())-stats['qv_diff'])<1e-4
    identity=finalg+stats['running']-stats['operating']-stats['rate_cost']-stats['switch_cost']-25*stats['qv'];assert abs(identity-stats['value'])<.003
    assert len(switches)==stats['switches'] and abs(df.score.iloc[-1]-stats['value'])<1e-6
    df.to_csv(output/'trace.csv',index=False);pd.DataFrame(events).to_csv(output/'events.csv',index=False);pd.DataFrame(switches).to_csv(output/'switches.csv',index=False);pd.DataFrame(spells).to_csv(output/'spells.csv',index=False)
    np.savez_compressed(output/'raw_trace.npz',raw=raw,**{'pre_'+k:v for k,v in pre.items()},**{'post_'+k:v for k,v in post.items()})
    search=selected;summary=dict(status='complete',path_id=f'{seed}:{lane}',path_seed=seed,batch_seed=seed,lane=lane,batch_size=BATCH,model='Controlled Hawkes risk with project-only DGM recommendation and persistent error',policy=frozen,dt=.01,decision_dt=.05,initial_regime=1,paths_searched=search['paths_searched'],coarse_full_shape_candidates=search['coarse_full_shape_candidates'],switches=switches,spells=spells,events=events,stats=stats,terminal_project=finalg,full_shape_verified=bool(full),selected_for_illustration=True,selection_note='Selected for switching/event/mitigation shape, not return. Path identity requires the batch seed, batch size and zero-based lane together.',value_note='score is accrued net reward plus g(X_t), ending at realized objective; critic is50 times public PPO continuation estimate at scheduled decisions, not a certified deterministic value.',time_note='Risk proposal times lie within microsteps; state effects and regime changes are represented at simulation endpoints. Controls recomputed every0.05, held until next decision; no smoothing, forced switches or altered noise.',validity=validity,checks=dict(checks,whole_batch_state_reward_done_parity=True,whole_batch_all_stats_and_generator_states_equal=True,monotone_QV=True,objective_identity_error=abs(identity-stats['value']),all_switches_after_nu_rise=True,source_sha256=sha(__file__)),seconds=time.perf_counter()-start)
    dump(output/'summary.json',summary);assert guards()==frozen;print(json.dumps({'path_id':summary['path_id'],'switches':[x['time'] for x in switches],'output':str(output),'checks':summary['checks']},indent=2),flush=True);return summary

if __name__=='__main__':
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=True;torch.backends.cudnn.allow_tf32=True;replay()
