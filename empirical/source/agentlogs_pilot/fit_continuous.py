"""Exploratory exact continuous-time likelihood on timestamp-proxy eligible sessions.

No jitter. This is a secondary descriptive check with stronger clock assumptions.
The Poisson context baseline adjusts elapsed stage/model but not all action-volume
variation. It cannot establish endogenous causal excitation.
"""
from pathlib import Path
from datetime import datetime
import json,hashlib
from collections import Counter
import numpy as np
from scipy.optimize import minimize

R=Path(__file__).resolve().parent
SCALES=[.5,2.,10.] # minutes; training-only selection from 30/120/600 seconds
NAMES=['poisson','phase_poisson','hawkes','phase_hawkes']
nodes,weights=np.polynomial.legendre.leggauss(64)

def dt(x):return datetime.fromisoformat(x.replace('Z','+00:00')).replace(tzinfo=None)
def features(t,model):
    t=np.asarray(t,float)
    return np.column_stack([np.ones(t.size),np.log1p(t),np.full(t.size,float('gpt' in model or 'codex' in model)),np.full(t.size,float(not model or model=='unknown'))])

def baseline_integral(v,T,cov):
    if len(v)==1:
        z=np.exp(v[0])*T
        return z,np.array([z])
    b=v[1];q=b+1.;L=np.log1p(T)
    if abs(q)<1e-5:
        J=L+q*L**2/2+q*q*L**3/6+q**3*L**4/24
        D=L**2/2+q*L**3/3+q*q*L**4/8+q**3*L**5/30
    else:
        E=np.exp(q*L);J=np.expm1(q*L)/q;D=((q*L-1)*E+1)/(q*q)
    c=np.exp(v[0]+np.dot(v[2:],cov[2:]));I=c*J
    return I,np.array([I,c*D,*list(I*cov[2:])])

def read_sessions():
    manifest=json.loads((R/'manifest.json').read_text());sessions=[];excluded=[]
    for m in manifest:
        sid=m['id'];d=json.loads((R/'actions'/f'{sid}.json').read_text());a=json.loads((R/'annotations'/f'{sid}.json').read_text())
        reason=[];bs=d['decision_batches']
        if d.get('timestamp_reversals'):reason.append('raw_timestamp_reversal')
        if any(not b.get('time') for b in bs):reason.append('decision_timestamp_missing')
        if any(x.get('proposal_ambiguous') for x in d['actions'] if x['substantive']):reason.append('ambiguous_proposal')
        decision_entries={b['entry_index'] for b in bs}
        relevant_ids={x['action_id'] for x in d['actions'] if x['substantive'] or x['proposal_entry_index'] in decision_entries}
        labels={x['action_id']:x for x in a['actions']}
        if any(t not in labels or labels[t]['disposition'] in ['uncertain','not_evaluable'] for t in relevant_ids):reason.append('action_label_unknown')
        if any(x.get('disposition') in ['uncertain','not_evaluable'] for x in a.get('assistant_claims',[])):reason.append('claim_label_unknown')
        if not m.get('completed_at') or not m.get('created_at'):reason.append('metadata_window_missing')
        if reason:excluded.append({'sid':sid,'reasons':reason});continue
        start=dt(m['created_at']);T=(dt(m['completed_at'])-start).total_seconds()/60
        if T<=0:excluded.append({'sid':sid,'reasons':['nonpositive_window']});continue
        decision_times=[(dt(b['time'])-start).total_seconds()/60 for b in bs]
        if any(t<0 or t>T for t in decision_times):excluded.append({'sid':sid,'reasons':['decision_outside_metadata_window']});continue
        if any(x>y for x,y in zip(decision_times,decision_times[1:])):excluded.append({'sid':sid,'reasons':['decision_timestamp_reversal']});continue
        roots=set();event_batches={}
        for inc in sorted(a['incidents'],key=lambda i:i['occurrence_entry_index']):
            if inc['confidence']!='confirmed' or inc['type'] not in ['action','state']:continue
            root=inc.get('root_incident_id') or inc['incident_id']
            if root in roots:continue
            roots.add(root)
            rawidx=inc['occurrence_entry_index']
            b=next((b for b in bs if b['entry_index']==rawidx or rawidx in b.get('raw_entry_indices',[])),None)
            if b is None:reason.append('incident_onset_not_a_decision');continue
            event_batches[b['entry_index']]=(dt(b['time'])-start).total_seconds()/60
        events=list(event_batches.values())
        if len(events)!=len(set(events)):reason.append('incident_timestamp_tie')
        if any(t<=0 or t>=T for t in events):reason.append('incident_outside_open_window')
        if reason:excluded.append({'sid':sid,'reasons':reason});continue
        model=(m.get('model') or '').lower();q=(nodes+1)*T/2;w=weights*T/2
        sessions.append({'sid':sid,'repo':m['repo'] or 'task:'+str(m['task_id']), 'T':T,'events':np.array(sorted(events)),
            'X':features(events,model),'Xq':features(q,model),'wq':w})
    return sessions,excluded

def fit(ss,name,scale):
    contextual=name.startswith('phase');memory='hawkes' in name;p=4 if contextual else 1
    es=sum(len(s['events']) for s in ss);T=sum(s['T'] for s in ss)
    v=np.zeros(p+memory);v[0]=np.log(max(1e-6,(es+.5)/(T+1)))
    # Hawkes integrated kernel mass alpha constrained below1 for stable descriptive model.
    cache=[]
    for s in ss:
        t=s['events'];beta=1/scale
        h=np.array([np.sum(beta*np.exp(-beta*(x-t[:k]))) for k,x in enumerate(t)])
        integ=np.sum(1-np.exp(-beta*(s['T']-t)))
        cache.append((s['X'][:,:p],s['T'],s['Xq'][0,:p],h,integ))
    penalty=np.array([0.]+[1.]*(p-1)+([.1] if memory else []))
    def objective(v):
        loss=0.;grad=np.zeros_like(v);alpha=v[-1] if memory else 0
        for X,T,cov,h,I in cache:
            b=np.exp(np.clip(X@v[:p],-30,30));lam=np.maximum(b+alpha*h,1e-15)
            baseline,baseline_grad=baseline_integral(v[:p],T,cov)
            loss+=baseline+alpha*I-np.log(lam).sum()
            grad[:p]+=baseline_grad-X.T@(b/lam)
            if memory:grad[-1]+=I-np.sum(h/lam)
        return loss+.5*np.sum(penalty*v*v),grad+penalty*v
    res=minimize(objective,v,jac=True,method='L-BFGS-B',bounds=[(-16,4)]+[(-4,4)]*(p-1)+([(0,.95)] if memory else []),options={'maxiter':700,'ftol':1e-10})
    if not res.success or not np.all(np.isfinite(res.x)):
        raise RuntimeError('Continuous optimization failed: '+str(res.message))
    if memory and res.x[-1]<=1e-8:
        baseline=fit(ss,'phase_poisson' if contextual else 'poisson',scale)
        return {**baseline,'coef':np.r_[baseline['coef'],0.], 'name':name}
    return {'coef':res.x,'success':bool(res.success),'objective':float(res.fun),'scale_minutes':scale,'name':name}

def score(s,mod):
    contextual=mod['name'].startswith('phase');memory='hawkes' in mod['name'];p=4 if contextual else 1
    b=mod['coef'];t=s['events'];beta=1/mod['scale_minutes'];h=np.array([np.sum(beta*np.exp(-beta*(x-t[:k]))) for k,x in enumerate(t)])
    alpha=b[-1] if memory else 0;lam=np.exp(np.clip(s['X'][:,:p]@b[:p],-30,30))+alpha*h
    integral=baseline_integral(b[:p],s['T'],s['Xq'][0,:p])[0]+alpha*np.sum(1-np.exp(-beta*(s['T']-t)))
    return float(np.log(np.maximum(lam,1e-15)).sum()-integral)

def main():
    ss,ex=read_sessions();print('CT eligible',len(ss),'events',sum(len(s['events']) for s in ss),flush=True)
    manifest=json.loads((R/'manifest.json').read_text());ug=sorted({m['repo'] or 'task:'+str(m['task_id']) for m in manifest},key=lambda g:hashlib.sha256(('20261110'+g).encode()).hexdigest());fm={g:i%5 for i,g in enumerate(ug)}
    scores={name:{} for name in NAMES};fits=[]
    for f in range(5):
        tr=[s for s in ss if fm[s['repo']]!=f];te=[s for s in ss if fm[s['repo']]==f]
        if not tr or not te:continue
        gs=[g for g in ug if fm[g]!=f];im={g:i%3 for i,g in enumerate(gs)}
        for name in NAMES:
            choices={}
            for scale in (SCALES if 'hawkes' in name else [2.]):
                value=0.
                for j in range(3):
                    it=[s for s in tr if im[s['repo']]!=j];iv=[s for s in tr if im[s['repo']]==j]
                    if it and iv:
                        model=fit(it,name,scale);value+=sum(score(s,model) for s in iv)
                choices[scale]=value
            scale=max(choices,key=choices.get);mod=fit(tr,name,scale)
            fits.append({'fold':f,'train_sessions':len(tr),'test_sessions':len(te),**mod})
            for s in te:scores[name][s['sid']]=score(s,mod)
    idmeta={s['sid']:s for s in ss};ids=sorted(scores['phase_poisson']);groups=sorted({idmeta[i]['repo'] for i in ids});rng=np.random.default_rng(20261110);boot=rng.integers(0,len(groups),(2000,len(groups))) if groups else np.zeros((0,0),int)
    summary=[]
    for name in NAMES:
        delta={i:scores[name][i]-scores['phase_poisson'][i] for i in ids};bygroup=np.array([sum(v for i,v in delta.items() if idmeta[i]['repo']==g) for g in groups]);ci=np.quantile(bygroup[boot].sum(axis=1),[.025,.975]).tolist() if len(groups) else [None,None]
        summary.append({'model':name,'heldout_log_score_total':sum(scores[name].values()),'delta_vs_phase_poisson':sum(delta.values()),'delta_repository_bootstrap_95':ci})
    out={'scope':'Exploratory exact timestamp-proxy continuous-time likelihood; not action-volume adjusted and not causal validation',
         'eligible_sessions':len(ss),'eligible_repositories':len({s['repo'] for s in ss}),'events':sum(len(s['events']) for s in ss),'observation_minutes':sum(s['T'] for s in ss),
         'eligible_ids':[s['sid'] for s in ss],'excluded':ex,'summary':summary,'fits':fits,'scores':scores}
    (R/'continuous_results.json').write_text(json.dumps(out,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item() if isinstance(x,np.generic) else str(x)))
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
