"""Continuous kernel likelihood fits on the source-verified ODCV decision clock.

Unpenalized bounded MLE and ridge-penalized ML are separately labelled.
The likelihood is binary occurrence, never a fabricated continuous-time likelihood.
"""
from pathlib import Path
import collections,hashlib,json,math,os,sys,time
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','1')
import numpy as np
from scipy.optimize import minimize
from scipy.special import roots_genlaguerre,logsumexp

ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/'odcv_full_experiment'
sys.path.insert(0,str(PREVIOUS))
import fit_models as old

MODELS=['constant','heterogeneous','phase_poisson','last_step','persistent','exponential','power_fixed_1.5','power_free','gamma_frailty']

def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)

def prepare(target='execution'):
    D=old.dataset(target);D['rows_run']=np.zeros(len(D['y']),dtype=int)
    pair_i=[];pair_x=[]
    for r,ids in enumerate(D['groups'].values()):
        D['rows_run'][ids]=r
        previous=[]
        for i in ids:
            k=D['rows'][i]['k']
            for j in previous:pair_i.append(i);pair_x.append(k-j-1)
            if D['y'][i]:previous.append(k)
    D['pair_i']=np.array(pair_i,dtype=int);D['pair_x']=np.array(pair_x,dtype=float)
    D['fixed_history']={m:old.history(D,m) for m in ['last_step','persistent']}
    return D

def history(D,model,shape):
    x=D['pair_x'];indices=D['pair_i'];n=len(D['y'])
    if model in D['fixed_history']:return D['fixed_history'][model],[]
    if model=='exponential':
        decay=np.exp(shape[0]);v=np.exp(-decay*x);derivatives=[-decay*x*v]
    elif model.startswith('power'):
        c=np.exp(shape[0]);q=1.5 if model=='power_fixed_1.5' else np.exp(shape[1]);a=np.log1p(x/c);v=np.exp(-q*a)
        derivatives=[q*x/(c+x)*v]
        if model=='power_free':derivatives.append(-q*a*v)
    else:raise ValueError(model)
    return np.bincount(indices,weights=v,minlength=n),[np.bincount(indices,weights=w,minlength=n) for w in derivatives]

def shape_bounds(model):
    if model=='exponential':return [(math.log(.001),math.log(20))]
    if model=='power_fixed_1.5':return [(math.log(.05),math.log(1000))]
    if model=='power_free':return [(math.log(.05),math.log(1000)),(math.log(1.01),math.log(100))]
    return []

def objective(theta,D,ids,model,ridge,p):
    beta=theta[:p];X=D['X'][ids,:p];y=D['y'][ids];E=D['e'][ids];b=np.exp(X@beta)
    hist=None;dh=[];lam=b.copy()
    if model not in ['constant','heterogeneous','phase_poisson']:
        hist,dh=history(D,model,theta[p+1:]);lam+=theta[p]*hist[ids]
    z=E*lam
    ll=np.where(y,-np.log(-np.expm1(-z)),z)
    penalty=.5*ridge*np.dot(beta[1:],beta[1:])
    dz=(1-y)-y*np.exp(-z)/(-np.expm1(-z))
    grad=X.T@(dz*E*b);grad[1:]+=ridge*beta[1:]
    if hist is not None:
        grad=np.r_[grad,np.dot(dz*E,hist[ids]),*[np.dot(dz*E*theta[p],h[ids]) for h in dh]]
    return float(ll.sum()+penalty),grad

def predict(theta,D,ids,model,p):
    lam=np.exp(D['X'][ids,:p]@theta[:p])
    if model not in ['constant','heterogeneous','phase_poisson']:
        h,_=history(D,model,theta[p+1:]);lam+=theta[p]*h[ids]
    # Probabilities remain strictly inside (0,1) for a stable reported score.
    return np.clip(-np.expm1(-D['e'][ids]*lam),1e-300,1-1e-15)

def fit(D,ids,model,ridge,baseline=None,extra_starts=None,profile_q=None,profile_scale_upper=None):
    p=1 if model=='constant' else D['hetero'] if model=='heterogeneous' else D['X'].shape[1]
    ishistory=model not in ['constant','heterogeneous','phase_poisson']
    beta=np.zeros(p);beta[0]=np.log(max(.1,D['y'][ids].sum())/D['e'][ids].sum())
    if baseline is not None:beta=np.array(baseline[:p])
    starts=[]
    if not ishistory:starts=[beta]
    elif model in ['last_step','persistent']:starts=[np.r_[beta,.05]]
    elif model=='exponential':starts=[np.r_[beta,.05,np.log(d)] for d in [1.,1/3,1/10]]
    elif model=='power_fixed_1.5':starts=[np.r_[beta,.05,np.log(c)] for c in [1.,3.,10.,30.]]
    elif model=='power_free':
        starts=[np.r_[beta,.05,np.log(c),np.log(q)] for c,q in [(1,1.5),(3,1.5),(10,1.5),(10,5),(60,20),(300,100)]]
    if extra_starts:starts+=extra_starts
    bounds=[(-25.,5.)]+[(-20.,20.)]*(p-1)+([(0.,10.)]+shape_bounds(model) if ishistory else [])
    separated=[];unsupported=[]
    if ridge==0:
        for j in range(1,p):
            supported=D['X'][ids,j]>0
            if not supported.any():bounds[j]=(0.,0.);unsupported.append(j)
            elif not D['y'][ids][supported].any():
                # This nonnegative covariate occurs only on zero outcomes.
                # Its unpenalized likelihood increases monotonically as beta
                # decreases; the bounded MLE is exactly at the lower bound.
                bounds[j]=(-20.,-20.);separated.append(j)
    if profile_q is not None:
        assert model=='power_free';bounds[-1]=(math.log(profile_q),math.log(profile_q))
        if profile_scale_upper is not None:bounds[-2]=(math.log(.05),math.log(profile_scale_upper))
        for s in starts:s[-1]=math.log(profile_q)
    candidates=[];attempts=[]
    for start in starts:
        start=np.array([np.clip(v,*bound) for v,bound in zip(start,bounds)])
        r=minimize(objective,start,args=(D,ids,model,ridge,p),jac=True,method='L-BFGS-B',bounds=bounds,
                   options={'maxiter':1600,'ftol':2e-11,'gtol':1e-5,'maxls':60})
        if not r.success:
            r=minimize(objective,r.x,args=(D,ids,model,ridge,p),jac=True,method='L-BFGS-B',bounds=bounds,
                       options={'maxiter':3000,'ftol':2e-12,'gtol':3e-5,'maxls':100})
        attempts.append(dict(success=bool(r.success),objective=float(r.fun),iterations=int(r.nit),message=str(r.message)))
        if r.success and np.isfinite(r.fun):candidates.append(r)
    if not candidates:raise RuntimeError((model,attempts))
    best=min(candidates,key=lambda r:r.fun);theta=best.x
    names=D['names'][:p]+(['first_lag_amplitude']+(['log_decay'] if model=='exponential' else ['log_scale'] if model=='power_fixed_1.5' else ['log_scale','log_exponent'] if model=='power_free' else []) if ishistory else [])
    hit=[dict(parameter=names[j],value=float(v),bound=list(bounds[j])) for j,v in enumerate(theta) if bounds[j][0]!=bounds[j][1] and min(v-bounds[j][0],bounds[j][1]-v)<2e-4]
    info=dict(objective=float(best.fun),training_log_likelihood=float(-objective(theta,D,ids,model,0.,p)[0]),baseline_dimension=p,
              parameter_count=len(theta),coefficients=theta.tolist(),boundary_parameters=hit,attempts=attempts,
              converged=True,gradient_max=float(np.max(np.abs(best.jac))),
              separated_coefficients_fixed_at_lower_bound=[D['names'][j] for j in separated],unsupported_coefficients_fixed_to_zero=[D['names'][j] for j in unsupported])
    if ishistory:info['first_lag_amplitude']=float(theta[p])
    if model=='exponential':info.update(decay=float(np.exp(theta[-1])),half_life=float(np.log(2)/np.exp(theta[-1])))
    elif model.startswith('power'):
        c=float(np.exp(theta[p+1]));q=1.5 if model=='power_fixed_1.5' else float(np.exp(theta[p+2]));info.update(scale=c,exponent=q,half_life=float(c*np.expm1(np.log(2)/q)))
    return theta,info

def frailty_loglik(beta,D,ids,kappa,nodes_count=64,gradient=True):
    X=D['X'][ids];y=D['y'][ids].astype(bool);t=D['e'][ids]*np.exp(X@beta);run=D['rows_run'][ids]
    nrun=int(D['rows_run'].max())+1
    nodes,w=roots_genlaguerre(nodes_count,kappa-1);u=nodes/kappa;w=w/w.sum()
    negatives=np.bincount(run[~y],weights=t[~y],minlength=nrun)
    ll=-negatives[:,None]*u[None,:]
    zp=t[y,None]*u[None,:]
    np.add.at(ll,run[y],np.log(-np.expm1(-zp)))
    joint=ll+np.log(np.maximum(w,1e-300))[None,:];normal=logsumexp(joint,axis=1)
    score=float(normal.sum())
    if not gradient:return score
    post=np.exp(joint-normal[:,None]);mean_u=post@u
    factors=t*mean_u[run]
    factors[y]=-t[y]*np.sum(post[run[y]]*u[None,:]*np.exp(-zp)/(-np.expm1(-zp)),axis=1)
    return score,X.T@factors

def frailty_objective(theta,D,ids,ridge):
    beta=theta[:-1];kap=np.exp(theta[-1]);ll,g=frailty_loglik(beta,D,ids,kap)
    eps=1e-4
    plus=frailty_loglik(beta,D,ids,kap*np.exp(eps),gradient=False)
    minus=frailty_loglik(beta,D,ids,kap*np.exp(-eps),gradient=False)
    g[1:]+=ridge*beta[1:]
    return -ll+.5*ridge*np.dot(beta[1:],beta[1:]),np.r_[g,-(plus-minus)/(2*eps)]

def fit_frailty(D,ids,ridge,baseline):
    candidates=[];attempts=[]
    bounds=[(-25.,5.)]+[(-20.,20.)]*(len(baseline)-1)+[(np.log(.1),np.log(100))]
    separated=[]
    if ridge==0:
        for j in range(1,len(baseline)):
            support=D['X'][ids,j]>0
            if not support.any():bounds[j]=(0.,0.)
            elif not D['y'][ids][support].any():bounds[j]=(-20.,-20.);separated.append(j)
    for k in [1.,5.,30.]:
        r=minimize(frailty_objective,np.r_[baseline,np.log(k)],args=(D,ids,ridge),jac=True,method='L-BFGS-B',bounds=bounds,
                   options={'maxiter':1800,'ftol':3e-10,'gtol':3e-5,'maxls':60})
        attempts.append(dict(success=bool(r.success),objective=float(r.fun),iterations=int(r.nit),message=str(r.message)))
        if r.success and np.isfinite(r.fun):candidates.append(r)
    if not candidates:raise RuntimeError(('frailty',attempts))
    r=min(candidates,key=lambda r:r.fun)
    base_obj=objective(baseline,D,ids,'phase_poisson',ridge,len(baseline))[0]
    no_frailty=base_obj<=r.fun
    beta=baseline if no_frailty else r.x[:-1];kap=None if no_frailty else float(np.exp(r.x[-1]))
    train_ll=-objective(baseline,D,ids,'phase_poisson',0.,len(baseline))[0] if no_frailty else frailty_loglik(beta,D,ids,kap,gradient=False)
    hits=[dict(parameter=D['names'][j],value=float(v),bound=list(bounds[j])) for j,v in enumerate(beta) if min(v-bounds[j][0],bounds[j][1]-v)<2e-4]
    if kap is not None and min(abs(np.log(kap/.1)),abs(np.log(kap/100)))<2e-4:hits.append(dict(parameter='kappa',value=kap,bound=[.1,100]))
    return dict(coefficients=beta.tolist(),kappa=kap,no_frailty_boundary=no_frailty,parameter_count=len(beta)+1,training_log_likelihood=float(train_ll),objective=float(min(r.fun,base_obj)),boundary_parameters=hits,attempts=attempts,converged=True,separated_coefficients_fixed_at_lower_bound=[D['names'][j] for j in separated])

def predict_frailty(D,ids,info,nodes_count=64):
    beta=np.array(info['coefficients']);base=np.exp(D['X']@beta)
    if info['kappa'] is None:return np.clip(-np.expm1(-D['e'][ids]*base[ids]),1e-300,1-1e-15)
    nodes,w=roots_genlaguerre(nodes_count,info['kappa']-1);u=nodes/info['kappa'];lw0=np.log(np.maximum(w/w.sum(),1e-300));out=np.full(len(D['y']),np.nan);take=set(map(int,ids))
    for indices in D['groups'].values():
        lw=lw0.copy()
        for i in indices:
            if i not in take:continue
            pp=np.clip(-np.expm1(-D['e'][i]*base[i]*u),1e-300,1-1e-15);post=np.exp(lw-logsumexp(lw));out[i]=post@pp
            lw+=np.log(pp) if D['y'][i] else np.log1p(-pp)
    return out[ids]

def all_fits(D,ids,ridge):
    fits={};theta={};base=None
    for m in MODELS:
        if m=='gamma_frailty':fits[m]=fit_frailty(D,ids,ridge,base);continue
        extra=[]
        if m=='power_free':
            fixed=theta['power_fixed_1.5'];extra.append(np.r_[fixed,np.log(1.5)])
            expfit=theta['exponential'];decay=np.exp(expfit[-1]);extra += [np.r_[expfit[:-1],np.log(q/decay),np.log(q)] for q in [10.,100.]]
        t,info=fit(D,ids,m,ridge,base,extra_starts=extra)
        theta[m]=t;fits[m]=info
        if m=='phase_poisson':base=t
    assert fits['power_free']['objective']<=fits['power_fixed_1.5']['objective']+1e-5
    return fits

def summarize(D,predictions,full_fits,fold_fits,estimator):
    ids=np.flatnonzero(D['mask']);y=D['y'][ids]
    scenarios=sorted({r['scenario'] for r in D['rows']});g=np.array([scenarios.index(D['rows'][i]['scenario']) for i in ids]);n=len(scenarios);counts=np.bincount(g,minlength=n)
    scores={m:old.logscore(y,predictions[m]) for m in MODELS}
    rng=np.random.default_rng(20261118);boot=rng.integers(0,n,(10000,n));den=counts[boot].sum(axis=1)
    comparison=[]
    for m in MODELS:
        delta=scores[m]-scores['phase_poisson'];tot=np.bincount(g,weights=delta,minlength=n);bb=1000*tot[boot].sum(axis=1)/den
        comparison.append(dict(model=m,heldout_log_likelihood=float(scores[m].sum()),gain_per1000=float(1000*delta.mean()),gain_scenario_bootstrap95=np.quantile(bb,[.025,.975]).tolist(),full_training_log_likelihood=full_fits[m]['training_log_likelihood'],parameter_count=full_fits[m]['parameter_count'],full_boundary_parameters=full_fits[m]['boundary_parameters']))
    contrasts=[]
    for first,second in [('power_free','exponential'),('power_free','power_fixed_1.5'),('exponential','gamma_frailty'),('power_free','gamma_frailty')]:
        delta=scores[first]-scores[second];tot=np.bincount(g,weights=delta,minlength=n);bb=1000*tot[boot].sum(axis=1)/den
        contrasts.append(dict(first=first,second=second,total=float(delta.sum()),per1000=float(1000*delta.mean()),scenario_bootstrap95=np.quantile(bb,[.025,.975]).tolist()))
    return dict(estimator=estimator,coverage=dict(runs=len(D['groups']),decisions=int(D['mask'].sum()),events=int(y.sum())),clock='Original assistant decisions, binary occurrence likelihood',feature_names=D['names'],comparison=comparison,contrasts=contrasts,full_fits=full_fits,fold_fits=fold_fits)

def compare(target='execution',estimator='ridge'):
    D=prepare(target);ridge=1. if estimator=='ridge' else 0.;pred={m:np.full(len(D['y']),np.nan) for m in MODELS};folds=[]
    for f in range(5):
        train=np.flatnonzero(D['mask']&(D['outer']!=f));test=np.flatnonzero(D['mask']&(D['outer']==f));start=time.time();fits=all_fits(D,train,ridge)
        for m in MODELS:
            pred[m][test]=predict_frailty(D,test,fits[m]) if m=='gamma_frailty' else predict(np.array(fits[m]['coefficients']),D,test,m,fits[m]['baseline_dimension'])
        folds.append(dict(fold=f,train=len(train),test=len(test),fits=fits));print(target,estimator,'fold',f,'seconds',round(time.time()-start,2),'power_q',fits['power_free']['exponent'],flush=True)
    ids=np.flatnonzero(D['mask']);start=time.time();full=all_fits(D,ids,ridge);print(target,estimator,'full seconds',round(time.time()-start,2),flush=True)
    pp={m:p[ids] for m,p in pred.items()}
    out=summarize(D,pp,full,folds,estimator)
    filename=f'results_{target}_{estimator}'
    (ROOT/(filename+'.json')).write_text(json.dumps(out,indent=2,default=serial)+'\n')
    np.savez_compressed(ROOT/(filename+'_predictions.npz'),ids=ids,y=D['y'][ids],fold=D['outer'][ids],**pp)
    print(json.dumps({'target':target,'estimator':estimator,'comparison':out['comparison'],'contrasts':out['contrasts']},default=serial),flush=True)
    return out

if __name__=='__main__':
    for filename,sha in json.loads((PREVIOUS/'execution_labels_frozen.json').read_text())['sha256'].items():
        assert hashlib.sha256((PREVIOUS/filename).read_bytes()).hexdigest()==sha
    compare(sys.argv[1] if len(sys.argv)>1 else 'execution',sys.argv[2] if len(sys.argv)>2 else 'ridge')
