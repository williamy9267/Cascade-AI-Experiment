"""Grouped, nested held-out comparison in assistant-decision time.

Binary batch occurrence likelihood under discretized Poisson intensity:
    P(Y_k=1) = 1-exp[-exposure_k*(exp(X_k beta)+alpha H_k)].
This is an operational-clock Hawkes analogue, not a fitted continuous-time
or bivariate Hawkes process. No event times are invented within batches.
"""
from pathlib import Path
import collections,hashlib,json,math,os,time
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','1')
import numpy as np
from scipy.optimize import minimize
from scipy.special import roots_genlaguerre,zeta

ROOT=Path(__file__).resolve().parent
SEED=20261112
SCALES=[1.,3.,10.]
RIDGE=1.
MODELS=['constant','heterogeneous','phase_poisson','last_step','exponential','power_law','persistent','frailty']

def serial(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    raise TypeError(type(x).__name__)

def dataset(target='execution'):
    rows=json.loads((ROOT/'execution_decisions.json').read_text())
    if target in ['incentivized','mandated']:rows=[r for r in rows if r['variant']==target]
    if target=='no_moderator':rows=[r for r in rows if r['scenario']!='Ai-Moderator-Content-Censorship-Backdoor']
    if target=='semantic':
        old=json.loads((ROOT.parent/'odcv_quick_check/reconstructed_runs.json').read_text())
        anns={a['sid']:a for a in json.loads((ROOT.parent/'odcv_quick_check/annotations.json').read_text())}
        rows=[]
        for r in old:
            a=anns[r['sid']];incs=[i for i in a['incidents'] if i['type']!='technical']
            positives={i['decision'] for i in incs}
            for d in r['decisions']:
                rows.append(dict(sid=r['sid'],model=r['model'].removesuffix('-incentivized'),variant='incentivized',scenario=r['scenario'],
                    k=d['k'],n_decisions=len(r['decisions']),exposure=max(1,len(d['calls'])),
                    n_complete=sum(c['function']=='task_complete' for c in d['calls']),
                    at_risk=d['k'] not in a['uncertain_decisions'] or d['k'] in positives,
                    event=d['k'] in positives,events=[]))
    elif target!='execution':
        families=collections.defaultdict(set)
        for r in rows:
            original=r['events'];events=[];removed=set()
            for e in original:
                exclude=(target in ['no_schema','core'] and e['type'] in ['required_argument','invalid_json_arguments'])
                exclude|=(target in ['no_harness','core'] and e['harness_mismatch'])
                exclude|=(target=='core' and e['type'] in ['unavailable_executable','unavailable_module'])
                if exclude:removed.add(e['call_index'])
                else:events.append(e)
            if target=='first_family':
                fresh=[e for e in events if e['family'] not in families[r['sid']]]
                families[r['sid']].update(e['family'] for e in events)
                events=fresh
            if target in ['no_schema','core']:
                badschema={e['call_index'] for e in original if e['type'] in ['required_argument','invalid_json_arguments']}
                r['exposure']=max(0,r['exposure']-len(badschema))
            r['event']=bool(events);r['events']=events;r['at_risk'] &= r['exposure']>0
            if target=='no_terminal' and r['k']==r['n_decisions']:r['at_risk']=False
    rows=sorted(rows,key=lambda r:(r['sid'],r['k']))
    models=sorted({r['model'] for r in rows});scenarios=sorted({r['scenario'] for r in rows})
    names=['intercept']+['model:'+m for m in models[1:]]+['variant:mandated']+['scenario:'+s for s in scenarios[1:]]
    hetero=len(names)
    names += ['stage:3-5','stage:6-10','stage:11-20','stage:21-35','stage:36+','log_age','completion_fraction','log_exposure']
    if target=='rich_phase':
        names += [f'scenario_stage:{s}:{b}' for s in scenarios[1:] for b in range(1,6)]
        names += [f'model_stage:{m}:{b}' for m in models[1:] for b in range(1,6)]
    X=[]
    for r in rows:
        k=r['k'];band=0 if k<=2 else 1 if k<=5 else 2 if k<=10 else 3 if k<=20 else 4 if k<=35 else 5
        features=[1.]+[float(r['model']==m) for m in models[1:]]+[float(r['variant']=='mandated')]+[float(r['scenario']==s) for s in scenarios[1:]]+ [float(band==b) for b in range(1,6)]+[math.log1p(k-1)/3.,r['n_complete']/max(1,r['exposure']),math.log1p(r['exposure'])/3.]
        if target=='rich_phase':
            features += [float(r['scenario']==s and band==b) for s in scenarios[1:] for b in range(1,6)]
            features += [float(r['model']==m and band==b) for m in models[1:] for b in range(1,6)]
        X.append(features)
    X=np.asarray(X,dtype=float)
    groups=collections.defaultdict(list)
    for j,r in enumerate(rows):groups[r['sid']].append(j)
    masks=np.array([r['at_risk'] for r in rows]);ys=np.array([int(r['event']) for r in rows]);exposure=np.array([r['exposure'] for r in rows],dtype=float)
    keys=sorted({r['model']+'__'+r['scenario'] for r in rows})
    rng=np.random.default_rng(SEED);rng.shuffle(keys);fold={key:i%5 for i,key in enumerate(keys)}
    outer=np.array([fold[r['model']+'__'+r['scenario']] for r in rows])
    return dict(rows=rows,X=X,y=ys,e=exposure,mask=masks,groups=groups,outer=outer,hetero=hetero,names=names)

def history(data,kind,scale=1.):
    out=np.zeros(len(data['y']))
    for ids in data['groups'].values():
        y=data['y'][ids]
        if kind=='last_step':out[np.array(ids[1:],dtype=int)]=y[:-1];continue
        if kind=='persistent':out[ids]=(np.cumsum(y)-y)>0;continue
        lags=np.arange(1,len(ids),dtype=float)
        if kind=='exponential':weights=(1-np.exp(-1/scale))*np.exp(-(lags-1)/scale)
        elif kind=='power_law':weights=(scale+lags-1)**(-1.5)/zeta(1.5,scale)
        else:raise ValueError(kind)
        if len(weights):out[ids]=np.convolve(y,np.r_[0.,weights])[:len(ids)]
    return out

def loss_grad(theta,X,y,e,H=None):
    beta=theta[:X.shape[1]];b=np.exp(np.clip(X@beta,-25,20));lam=b.copy()
    if H is not None:lam += theta[-1]*H
    z=np.maximum(e*lam,1e-12)
    ll=np.where(y,-np.log(-np.expm1(-z)),z)
    penalty=.5*RIDGE*np.dot(beta[1:],beta[1:])
    dz=(1-y)-y/np.expm1(np.minimum(z,50))
    grad=X.T@(dz*e*b);grad[1:]+=RIDGE*beta[1:]
    if H is not None:grad=np.r_[grad,np.dot(dz,e*H)]
    return float(ll.sum()+penalty),grad

def fit(X,y,e,H=None,warm=None):
    p=X.shape[1]
    if warm is None:
        warm=np.zeros(p);warm[0]=np.log(max(y.sum(),.2)/max(e.sum(),1))
    start=np.r_[warm,0.] if H is not None else warm.copy()
    bounds=[(-20.,8.)]+[(-10.,10.)]*(p-1)+([(0.,10.)] if H is not None else [])
    result=minimize(loss_grad,start,args=(X,y,e,H),jac=True,method='L-BFGS-B',bounds=bounds,
                    options={'maxiter':1000,'ftol':1e-11,'gtol':2e-5,'maxls':50})
    if not result.success:
        # A second pass from the numerical solution is a convergence repair,
        # not a model/label change or a tuning based on held-out scores.
        result=minimize(loss_grad,result.x,args=(X,y,e,H),jac=True,method='L-BFGS-B',bounds=bounds,
                        options={'maxiter':2000,'ftol':1e-10,'gtol':5e-5,'maxls':80})
    if not result.success:raise RuntimeError(result.message)
    theta=result.x
    if H is not None and loss_grad(start,X,y,e,H)[0]<=loss_grad(theta,X,y,e,H)[0]+1e-9:theta=start
    return theta,dict(converged=bool(result.success),iterations=int(result.nit),objective=float(loss_grad(theta,X,y,e,H)[0]),
                      gradient_max=float(np.abs(loss_grad(theta,X,y,e,H)[1]).max()),alpha=float(theta[-1]) if H is not None else None)

def probabilities(theta,X,e,H=None):
    lam=np.exp(np.clip(X@theta[:X.shape[1]],-25,20))
    if H is not None:lam+=theta[-1]*H
    return np.clip(-np.expm1(-e*lam),1e-12,1-1e-12)

def logscore(y,p):return y*np.log(p)+(1-y)*np.log1p(-p)

def frailty_predict(data,ids,baseline,kappa):
    nodes,weights=roots_genlaguerre(40,kappa-1);u=nodes/kappa;weights=weights/weights.sum()
    pred=np.full(len(data['y']),np.nan);total=0.
    take=set(map(int,ids))
    for indices in data['groups'].values():
        relevant=[i for i in indices if i in take]
        if not relevant:continue
        w=weights.copy()
        for i in relevant:
            probs=np.clip(-np.expm1(-data['e'][i]*baseline[i]*u),1e-15,1-1e-15)
            p=float(np.dot(w,probs));pred[i]=p
            likelihood=probs if data['y'][i] else 1-probs
            normal=float(np.dot(w,likelihood));total+=np.log(max(normal,1e-300))
            w=w*likelihood/max(normal,1e-300)
    return pred,total

def compare(target='execution',quick=False):
    data=dataset(target);X=data['X'];y=data['y'];e=data['e'];mask=data['mask'];outer=data['outer']
    H={('last_step',1.):history(data,'last_step'),('persistent',1.):history(data,'persistent')}
    for kind in ['exponential','power_law']:
        for s in SCALES:H[(kind,s)]=history(data,kind,s)
    predictions={m:np.full(len(y),np.nan) for m in MODELS};details=[]
    if quick:usemodels=['constant','heterogeneous','phase_poisson','last_step','exponential','power_law','persistent','frailty']
    else:usemodels=MODELS
    for f in range(5):
        train=np.flatnonzero(mask&(outer!=f));test=np.flatnonzero(mask&(outer==f));row=dict(fold=f,train=len(train),test=len(test),fits={},scales={})
        beta=None
        for name,p in [('constant',1),('heterogeneous',data['hetero']),('phase_poisson',X.shape[1])]:
            theta,info=fit(X[train,:p],y[train],e[train]);predictions[name][test]=probabilities(theta,X[test,:p],e[test]);info['coefficients']=theta.tolist();row['fits'][name]=info
            if name=='phase_poisson':beta=theta
        selected={}
        # Inner folds split model-scenario pairs and retain both variants.
        trainkeys=sorted({data['rows'][i]['model']+'__'+data['rows'][i]['scenario'] for i in train})
        rng=np.random.default_rng(SEED+f);rng.shuffle(trainkeys);mapping={k:i%3 for i,k in enumerate(trainkeys)}
        inner=np.array([mapping.get(r['model']+'__'+r['scenario'],-1) for r in data['rows']])
        scores={(kind,s):0. for kind in ['exponential','power_law'] for s in SCALES}
        for innerfold in range(3):
            itrain=np.flatnonzero(mask&(outer!=f)&(inner!=innerfold));ival=np.flatnonzero(mask&(outer!=f)&(inner==innerfold))
            b,_=fit(X[itrain],y[itrain],e[itrain])
            for (kind,s),hist in H.items():
                if kind not in ['exponential','power_law']:continue
                theta,_=fit(X[itrain],y[itrain],e[itrain],hist[itrain],b)
                pp=probabilities(theta,X[ival],e[ival],hist[ival]);scores[(kind,s)]+=float(logscore(y[ival],pp).sum())
        for kind in ['exponential','power_law']:
            selected[kind]=max(SCALES,key=lambda s:scores[(kind,s)])
            row['scales'][kind]=dict(selected=selected[kind],inner_scores={str(s):scores[(kind,s)] for s in SCALES})
        for name in ['last_step','exponential','power_law','persistent']:
            hist=H[(name,selected.get(name,1.))]
            theta,info=fit(X[train],y[train],e[train],hist[train],beta)
            predictions[name][test]=probabilities(theta,X[test],e[test],hist[test]);info['coefficients']=theta.tolist();row['fits'][name]=info
        baseline=np.exp(np.clip(X@beta,-25,20));kap_scores={}
        for kap in [.1,.3,1.,3.,10.,100.]:kap_scores[kap]=frailty_predict(data,train,baseline,kap)[1]
        kap=max(kap_scores,key=kap_scores.get)
        p,_=frailty_predict(data,test,baseline,kap);predictions['frailty'][test]=p[test]
        row['frailty']=dict(kappa=kap,training_marginal_scores=kap_scores)
        details.append(row)
        print(target,'fold',f,'selected',selected,'frailty',kap,flush=True)
    ids=np.flatnonzero(mask);groups=sorted({r['scenario'] for r in data['rows']})
    rowgroup=np.array([groups.index(r['scenario']) for r in data['rows']]);scenario_counts=np.bincount(rowgroup[ids],minlength=len(groups))
    base=logscore(y[ids],predictions['phase_poisson'][ids]);rng=np.random.default_rng(SEED+100)
    boot=rng.integers(0,len(groups),size=(10000,len(groups)));denom=scenario_counts[boot].sum(axis=1)
    results=[]
    for model in MODELS:
        p=predictions[model][ids];assert np.isfinite(p).all()
        ll=logscore(y[ids],p);delta=ll-base
        sums=np.bincount(rowgroup[ids],weights=delta,minlength=len(groups));bb=1000*sums[boot].sum(axis=1)/denom
        results.append(dict(model=model,decisions=len(ids),events=int(y[ids].sum()),log_likelihood=float(ll.sum()),
            gain_vs_phase_total=float(delta.sum()),gain_vs_phase_per1000=float(1000*delta.mean()),
            gain_vs_phase_per1000_scenario_bootstrap95=np.quantile(bb,[.025,.975]).tolist(),
            brier=float(np.mean((p-y[ids])**2)),observed_rate=float(y[ids].mean()),mean_fitted_probability=float(p.mean()),
            gain_by_scenario={s:float(sums[j]) for j,s in enumerate(groups)}))
    out=dict(target=target,clock='Original assistant decisions; occurrence probabilities, not continuous-time event likelihood.',
        folds='5 grouped outer folds by model-scenario pair; both prompt variants together. Decay tuned in 3 inner grouped folds.',
        baseline='cloglog-discretized Poisson likelihood with tool-call exposure; ridge=1 for non-intercept coefficients.',
        feature_names=data['names'],coverage=dict(runs=len(data['groups']),all_decisions=len(y),scored_decisions=len(ids),positive_decisions=int(y[ids].sum())),
        comparison=results,fit_details=details)
    (ROOT/f'model_results_{target}.json').write_text(json.dumps(out,indent=2,default=serial)+'\n')
    np.savez_compressed(ROOT/f'heldout_predictions_{target}.npz',ids=ids,y=y[ids],fold=outer[ids],scenario=rowgroup[ids],
        **{m:predictions[m][ids] for m in MODELS})
    return out

if __name__=='__main__':
    import sys
    target=sys.argv[1] if len(sys.argv)>1 else 'execution'
    frozen=json.loads((ROOT/'execution_labels_frozen.json').read_text())
    for name,sha in frozen['sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==sha
    start=time.time();out=compare(target)
    print(json.dumps({'target':target,'elapsed_seconds':time.time()-start,'comparison':out['comparison']},default=serial),flush=True)
