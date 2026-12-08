"""Conditional occurrence diagnostics and paired held-out model contrasts."""
from pathlib import Path
import collections,json,sys
import numpy as np
from fit_models import dataset,serial

ROOT=Path(__file__).resolve().parent

def recent(y,sid,w):
    h=np.zeros(y.shape,dtype=bool)
    for lag in range(1,w+1):
        same=sid[lag:]==sid[:-lag]
        if y.ndim==1:h[lag:]|=y[:-lag].astype(bool)&same
        else:h[:,lag:]|=y[:,:-lag].astype(bool)&same[None,:]
    return h

def conditional_samples(p,m,B,rng):
    """Exact weighted Bernoulli-subset sampling conditional on event count m."""
    n=len(p)
    if m==0:return np.zeros((B,n),dtype=np.uint8)
    if m==n:return np.ones((B,n),dtype=np.uint8)
    odds=np.clip(p,1e-10,1-1e-10)/(1-np.clip(p,1e-10,1-1e-10))
    odds=odds/max(odds.max(),1e-300) # common scaling cancels conditional on m
    E=np.zeros((n+1,m+1));E[:,0]=1.
    for i in range(1,n+1):
        E[i,1:]=E[i-1,1:]+odds[i-1]*E[i-1,:-1]
    sample=np.zeros((B,n),dtype=np.uint8);remaining=np.full(B,m,dtype=int)
    for i in range(n,0,-1):
        prob=np.zeros(B);active=remaining>0;j=remaining[active]
        prob[active]=odds[i-1]*E[i-1,j-1]/np.maximum(E[i,j],1e-300)
        include=(rng.random(B)<np.clip(prob,0,1)) | (remaining==i)
        sample[:,i-1]=include;remaining-=include
    assert np.all(sample.sum(axis=1)==m)
    return sample

def diagnose(target,B=5000):
    d=dataset(target);a=np.load(ROOT/f'heldout_predictions_{target}.npz');ids=a['ids'];mask=d['mask'];y=d['y'].astype(np.uint8)
    p=np.zeros(len(y));p[ids]=a['phase_poisson']
    # Keep the first decision out of short-lag comparisons, not out of fitting.
    eligible=mask.copy();sid=np.zeros(len(y),dtype=int)
    for j,indices in enumerate(d['groups'].values()):sid[indices]=j;eligible[indices[0]]=False
    observed={}
    for w in [1,3,5]:
        h=recent(y,sid,w);ex=eligible&h;un=eligible&~h
        r1=float(y[ex].mean()) if ex.any() else None;r0=float(y[un].mean()) if un.any() else None
        observed[w]=dict(recent_incidents=int(y[ex].sum()),recent_opportunities=int(ex.sum()),
            no_recent_incidents=int(y[un].sum()),no_recent_opportunities=int(un.sum()),
            recent_rate=r1,no_recent_rate=r0,raw_ratio=r1/r0 if r0 and r1 is not None else None,
            excess_events_vs_phase=float(np.dot(h[eligible],y[eligible]-p[eligible])))
    rng=np.random.default_rng(20261113);nulls={}
    for thirds in [False,True]:
        sim=np.tile(y,(B,1))
        for indices in d['groups'].values():
            groups=np.minimum(2,3*np.arange(len(indices))//max(1,len(indices))) if thirds else np.zeros(len(indices),dtype=int)
            indices=np.asarray(indices)
            for g in np.unique(groups):
                take=indices[(groups==g)&mask[indices]]
                if len(take):sim[:,take]=conditional_samples(p[take],int(y[take].sum()),B,rng)
        scores=[]
        for w in [1,3,5]:
            hh=recent(sim,sid,w);hh[:,~eligible]=False
            score=(hh*sim).sum(axis=1)-hh@p
            scores.append(score)
        scores=np.asarray(scores).T;obs=np.array([observed[w]['excess_events_vs_phase'] for w in [1,3,5]])
        nulls['within_run_thirds' if thirds else 'within_run']={
            'B':B,'weighted_by_phase_poisson_odds':True,
            'p_by_window':{str(w):float((1+np.sum(scores[:,j]>=obs[j]-1e-12))/(B+1)) for j,w in enumerate([1,3,5])},
            'primary_null_excess95':np.quantile(scores[:,1],[.025,.975]).tolist(),
            'max_window_p':float((1+np.sum(scores.max(axis=1)>=obs.max()-1e-12))/(B+1))}
    # Independent-event calibration conditional on recorded opportunity schedules.
    # Observed stopping is not re-simulated; these are descriptive diagnostics.
    count_observed=[];count_mean=[];count_var=[]
    for indices in d['groups'].values():
        take=np.array([i for i in indices if mask[i]],dtype=int)
        if len(take):count_observed.append(int(y[take].sum()));count_mean.append(float(p[take].sum()));count_var.append(float((p[take]*(1-p[take])).sum()))
    count_stat=float(np.mean((np.array(count_observed)-count_mean)**2/np.maximum(count_var,.01)))
    out=dict(target=target,coverage=dict(runs_with_decisions=len(d['groups']),opportunities=int(mask.sum()),events=int(y[mask].sum())),
        windows=observed,conditional_randomization=nulls,
        episode_standardized_count_dispersion=count_stat,
        caveat='Weighted conditional rearrangements preserve each run and optional thirds, using fitted baseline odds. Recorded opportunity schedules and endogenous stopping are held fixed; not a universal or continuous-time Poisson goodness-of-fit test.')
    (ROOT/f'clustering_diagnostics_{target}.json').write_text(json.dumps(out,indent=2,default=serial)+'\n')
    print(target,json.dumps(out,default=serial),flush=True)

def contrasts(target):
    d=dataset(target);a=np.load(ROOT/f'heldout_predictions_{target}.npz');y=a['y'];ids=a['ids']
    scenarios=sorted({r['scenario'] for r in d['rows']});g=np.array([scenarios.index(d['rows'][i]['scenario']) for i in ids]);counts=np.bincount(g,minlength=len(scenarios))
    rng=np.random.default_rng(20261114);boot=rng.integers(0,len(scenarios),(10000,len(scenarios)))
    pairs=[('phase_poisson','constant'),('exponential','phase_poisson'),('power_law','phase_poisson'),('exponential','frailty'),('exponential','last_step'),('exponential','power_law')]
    out=[]
    for first,second in pairs:
        p=a[first];q=a[second];delta=y*np.log(p/q)+(1-y)*np.log((1-p)/(1-q))
        totals=np.bincount(g,weights=delta,minlength=len(scenarios));bb=1000*totals[boot].sum(axis=1)/counts[boot].sum(axis=1)
        out.append(dict(first=first,second=second,log_likelihood_difference=float(delta.sum()),
            difference_per1000=float(1000*delta.mean()),scenario_bootstrap95=np.quantile(bb,[.025,.975]).tolist()))
    (ROOT/f'paired_contrasts_{target}.json').write_text(json.dumps(out,indent=2)+'\n')
    print('CONTRASTS',target,json.dumps(out),flush=True)

if __name__=='__main__':
    target=sys.argv[1] if len(sys.argv)>1 else 'execution'
    diagnose(target);contrasts(target)
