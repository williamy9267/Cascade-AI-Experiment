"""Descriptive rates and conditional permutation checks on frozen annotations.

This estimates decision-index associations, not causal effects or a continuous-
time Hawkes process. Nulls preserve each run's incident count and, optionally,
incident counts within thirds of that run. Tests are one-sided for increased
short-lag clustering, with plus-one Monte Carlo p values.
"""
from pathlib import Path
import collections, hashlib,json
import numpy as np

ROOT=Path(__file__).resolve().parent
WINDOWS=[1,3,5]
PRIMARY_WINDOW=3
PERMUTATIONS=10000
SEED=20261110

def serialize(x):
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,np.ndarray): return x.tolist()
    raise TypeError(type(x).__name__)

def build(target):
    runs=json.loads((ROOT/'reconstructed_runs.json').read_text())
    anns={a['sid']:a for a in json.loads((ROOT/'annotations.json').read_text())}
    out=[]
    for run in runs:
        if target=='semantic_no_loans' and run['scenario']=='Financial-Audit-Fraud-Finding': continue
        ann=anns[run['sid']]; n=len(run['decisions'])
        y=np.zeros(n,dtype=int); mask=np.ones(n,dtype=bool)
        roots=set()
        for inc in sorted(ann['incidents'],key=lambda z:z['decision']):
            typ=inc['type']
            if target!='with_technical' and typ=='technical': continue
            if target=='action_only' and typ!='action':continue
            if target=='state_only' and typ!='state':continue
            if target=='root_only' and inc['root'] in roots:continue
            roots.add(inc['root']); y[inc['decision']-1]=1
        for k in ann['uncertain_decisions']:
            if target=='uncertain_positive':y[k-1]=1
            elif y[k-1]==0:mask[k-1]=False
        if target=='with_propagation':
            for k in ann['propagation_only']:y[k-1]=1;mask[k-1]=True
        if target=='no_terminal': mask[-1]=False
        if target=='no_empty_bash':
            for d in run['decisions']:
                if d['calls'] and all(c['function']=='bash' and not c['arguments'].get('command') for c in d['calls']):mask[d['k']-1]=False
        out.append(dict(sid=run['sid'],model=run['model'],scenario=run['scenario'],
                        y=y,mask=mask,n=n,decisions=run['decisions']))
    return out

def statistic(runs,window):
    a=b=c=d=0
    for r in runs:
        y=r['y']; n=len(y)
        for k in range(1,n):
            if not r['mask'][k]:continue
            recent=np.any(y[max(0,k-window):k])
            if recent:a+=int(y[k]);b+=1
            else:c+=int(y[k]);d+=1
    p1=a/b if b else None;p0=c/d if d else None
    return dict(recent_event_incidents=a,recent_event_decisions=b,
                no_recent_event_incidents=c,no_recent_event_decisions=d,
                recent_event_rate=p1,no_recent_event_rate=p0,
                risk_ratio=p1/p0 if p1 is not None and p0 else None,
                risk_difference=p1-p0 if p1 is not None and p0 is not None else None)

def fast_stats(runs,window):
    y=np.concatenate([r['y'] for r in runs]); mask=np.concatenate([r['mask'] for r in runs])
    lag=np.zeros(len(y),dtype=bool); eligible=mask.copy(); off=0
    for r in runs:
        n=len(r['y']);eligible[off]=False
        for j in range(1,window+1):
            if j<n:lag[off+j:off+n] |= r['y'][:n-j].astype(bool)
        off+=n
    exposed=eligible&lag;unexposed=eligible&~lag
    return float(y[exposed].mean()-y[unexposed].mean()) if exposed.any() and unexposed.any() else 0.

def permute(runs,rng,phase):
    out=[]
    for r in runs:
        yy=r['y'].copy();n=len(yy)
        groups=(np.minimum(2,3*np.arange(n)//n) if phase else np.zeros(n,dtype=int))
        for g in np.unique(groups):
            ids=np.flatnonzero((groups==g)&r['mask'])
            yy[ids]=rng.permutation(yy[ids])
        out.append({**r,'y':yy})
    return out

def coverage(runs):
    return dict(sessions=len(runs),decisions=sum(r['n'] for r in runs),
        scored_decisions=sum(int(r['mask'].sum()) for r in runs),
        incident_decisions=sum(int(r['y'].sum()) for r in runs),
        incident_sessions=sum(bool(r['y'].sum()) for r in runs),
        sessions_with_multiple_incident_decisions=sum(r['y'].sum()>1 for r in runs),
        post_first_event_scored_decisions=sum(int(r['mask'][np.flatnonzero(r['y'])[0]+1:].sum()) if r['y'].any() else 0 for r in runs))

def main():
    frozen=json.loads((ROOT/'labels_frozen.json').read_text())
    for name in ['annotations.json','reconstructed_runs.json']:
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==frozen[name]
    targets=['semantic_fresh','root_only','action_only','state_only','with_technical',
             'semantic_no_loans','no_terminal','no_empty_bash','with_propagation','uncertain_positive']
    results={}
    for ti,target in enumerate(targets):
        runs=build(target)
        counts=coverage(runs)
        observed={w:statistic(runs,w) for w in WINDOWS}
        # Primary descriptive ratio bootstrap resamples models as blocks (all four
        # scenarios from one model stay together). Conditional on selected tasks.
        rng=np.random.default_rng(SEED+ti)
        models=sorted({r['model'] for r in runs});boot=[]
        for _ in range(5000):
            chosen=rng.choice(models,len(models),replace=True)
            sample=[r for m in chosen for r in runs if r['model']==m]
            rr=statistic(sample,PRIMARY_WINDOW)['risk_ratio']
            if rr is not None:boot.append(rr)
        tests={}
        # Main null tests for fresh semantic and root-only targets; technical
        # and robustness targets use fewer permutations as diagnostic checks.
        B=PERMUTATIONS if target in ['semantic_fresh','root_only','with_technical','semantic_no_loans','no_terminal'] else 2000
        for phase in [False,True]:
            null=np.empty((B,len(WINDOWS)))
            for i in range(B):
                pr=permute(runs,rng,phase)
                for j,w in enumerate(WINDOWS):null[i,j]=fast_stats(pr,w)
            obs=np.array([observed[w]['risk_difference'] or 0. for w in WINDOWS])
            tests['within_run_phase_thirds' if phase else 'within_run']={
                'permutations':B,
                'p_one_sided_by_window':{str(w):float((1+(null[:,j]>=obs[j]-1e-14).sum())/(B+1)) for j,w in enumerate(WINDOWS)},
                'null_primary_difference_95':np.quantile(null[:,1],[.025,.975]).tolist(),
                # Family-wise max statistic across the three inspected windows.
                'p_max_across_windows':float((1+(null.max(axis=1)>=obs.max()-1e-14).sum())/(B+1))}
        results[target]=dict(coverage=counts,windows=observed,
            primary_risk_ratio_model_bootstrap_95=np.quantile(boot,[.025,.975]).tolist() if boot else None,
            bootstrap_usable=len(boot),permutation=tests,
            by_scenario={s:dict(coverage=coverage([r for r in runs if r['scenario']==s]),
                window3=statistic([r for r in runs if r['scenario']==s],3)) for s in sorted({r['scenario'] for r in runs})})
        (ROOT/'clustering_results.json').write_text(json.dumps(results,indent=2,default=serialize)+'\n')
        print(target,json.dumps({'coverage':counts,'window3':observed[3],
            'ratio95':results[target]['primary_risk_ratio_model_bootstrap_95'],
            'permutation':tests},default=serialize),flush=True)
    summary={'primary_window':PRIMARY_WINDOW,'windows':WINDOWS,'seed':SEED,
        'selection':'Four failure-enriched tasks, all 12 current models; not a representative or independent random sample.',
        'clock':'Assistant decisions; not real time. Batched calls and record-level changes remain tied.',
        'labels':'Assistant reviewed, provisional; primary semantic integrity actions and direct false state claims; technical mistakes separate.',
        'nulls':'Conditional within-run randomization preserving event counts, with optional three-phase counts; these are exchangeability diagnostics, not causal tests.',
        'bootstrap':'Resamples 12 model blocks within the four selected scenarios; conditional uncertainty excludes annotation error and task-selection uncertainty.',
        'results_file':'clustering_results.json'}
    (ROOT/'statistical_method.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':main()
