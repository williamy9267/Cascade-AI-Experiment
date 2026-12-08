"""ODCV decision-time model: unit-jump filters, signed Q, fixed Q ridge 100."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
from scipy.optimize import minimize

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent
sys.path.insert(0,str(OUT/'history_dependence_mixture8'))
import original_main_fit as prior
old=prior.old
SCALES=np.array([.5,1.,1.5]);RETENTION=np.exp(-1/SCALES)
RHO=100.;Q_BOUND=10.

def dump(name,obj):
    (ROOT/name).write_text(json.dumps(obj,indent=2,default=old.serial)+'\n')

def filters(D):
    F=np.zeros((len(D['y']),len(SCALES)))
    for ids in D['groups'].values():
        state=np.zeros(len(SCALES))
        for idx in ids:
            F[idx]=state
            state=RETENTION*state+D['y'][idx]
    return F

def raw_score(v,X,y,E,F):
    p=X.shape[1]
    z=E*(np.exp(X@v[:p])+np.maximum(F@v[p:],0.))
    return np.where(y,np.log(-np.expm1(-z)),-z)

def objective(v,X,y,E,F,rho=RHO):
    p=X.shape[1];base=np.exp(X@v[:p]);Q=v[p:];raw=F@Q
    z=E*(base+np.maximum(raw,0.));prob=-np.expm1(-z)
    dz=(1-y)-y*np.exp(-z)/prob
    gb=X.T@(dz*E*base);gb[1:]+=v[1:p]
    gq=F.T@(dz*E*(raw>0))+rho*Q
    loss=np.where(y,-np.log(prob),z).sum()+.5*np.dot(v[1:p],v[1:p])+.5*rho*np.dot(Q,Q)
    return float(loss),np.r_[gb,gq]

def bounds(p):return [(-25.,5.)]+[(-20.,20.)]*(p-1)+[(-Q_BOUND,Q_BOUND)]*3

def fit(X,y,E,F,base,seed):
    p=X.shape[1];rng=np.random.default_rng(seed)
    starts=[np.r_[base,np.full(3,x)] for x in [.01,.1,.5]]
    for size in [.05,.2,1.,3.]:
        q=rng.normal(0,size,3);q+=max(0,.1-q.sum())/3
        starts.append(np.r_[base,q])
    candidates=[]
    # Retain the nested baseline but do not rely on its flat Q=0 derivative.
    zero=np.r_[base,np.zeros(3)]
    candidates.append({'coef':zero,'objective':objective(zero,X,y,E,F)[0],
                       'success':True,'message':'nested baseline','start':-1})
    for j,start in enumerate(starts):
        res=minimize(objective,start,args=(X,y,E,F),jac=True,method='L-BFGS-B',bounds=bounds(p),
                     options={'maxiter':3000,'ftol':1e-13,'gtol':1e-7,'maxls':100})
        if np.isfinite(res.fun):
            candidates.append({'coef':res.x,'objective':float(res.fun),'success':bool(res.success),
                               'message':str(res.message),'start':j})
    best=min(candidates,key=lambda x:x['objective']);v=best['coef']
    # Tighten the best candidate once to reduce objective-tolerance termination error.
    res=minimize(objective,v,args=(X,y,E,F),jac=True,method='L-BFGS-B',bounds=bounds(p),
                 options={'maxiter':4000,'ftol':1e-15,'gtol':1e-8,'maxls':100})
    if np.isfinite(res.fun) and res.fun<=best['objective']:
        best={'coef':res.x,'objective':float(res.fun),'success':bool(res.success),
              'message':str(res.message),'start':'refinement'}
    v=best['coef'];val,g=objective(v,X,y,E,F);bb=np.array(bounds(p))
    pg=v-np.clip(v-g,bb[:,0],bb[:,1])
    return {'coefficients':v,'Q':v[p:],'baseline_coefficients':v[:p],
            'rho':RHO,'baseline_ridge':1.,'penalized_objective':val,
            'raw_log_likelihood':float(raw_score(v,X,y,E,F).sum()),
            'optimizer_success':best['success'],'optimizer_message':best['message'],
            'projected_gradient_max':float(np.abs(pg).max()),
            'weight_bound_active':bool(np.any(np.abs(v[p:])>=Q_BOUND-1e-6)),
            'candidates':[{k:x for k,x in c.items() if k!='coef'} for c in candidates]}

def main():
    started=time.time();old.verify_inputs()
    hashes={}
    for folder in ['history_dependence','history_dependence_mixture8','odcv_full_experiment']:
        for p in (OUT/folder).iterdir():
            if p.is_file() and p.suffix in ['.json','.npz','.py']:hashes[str(p.relative_to(OUT.parent))]=hashlib.sha256(p.read_bytes()).hexdigest()
    for p in [OUT/'pdf/history_dependence_appendix.pdf',OUT/'agentlogs_continuous3_Q_highrho/results.json']:
        hashes[str(p.relative_to(OUT.parent))]=hashlib.sha256(p.read_bytes()).hexdigest()
    dump('input_integrity.json',hashes)
    dump('protocol.json',{
        'date':'2026-11-12','endpoint':'odcv_execution','status':'User-requested exploratory transfer of the three-filter signed-Q specification to ODCV.',
        'scales_decisions':SCALES,'retentions':RETENTION,
        'filter':'F_q,k+1=r_q*F_q,k+Y_k; F_q,1=0. No (1-r_q) multiplier.',
        'probability':'1-exp[-E_k*(exp(c_k theta)+max(sum Q_q F_q,k,0))]',
        'signed_weights':True,'positive_part':'Applied after summing all coordinates and prior-event contributions.',
        'penalty':'0.5*||theta_nonintercept||^2+100/2*||Q||^2','Q_bounds':[-Q_BOUND,Q_BOUND],
        'validation':'Fixed rho=100 for all five original model-scenario outer folds. No inner penalty selection.',
        'uncertainty':'10,000 paired scenario-cluster resamples conditional on fitted folds, same draws as original analysis; no adaptive-selection/refitting adjustment.',
        'gaps':'559 unscored no-tool positions are retained as decay steps; all have recorded Y=0.',
        'scope':'Decision-time Bernoulli occurrence likelihood; not continuous time. Numerical rho=100 does not imply equal shrinkage across datasets.',
        'report':'Existing report and AgentLogs fits remain unchanged in this analysis.'})
    D=old.dataset('odcv_execution');X,y,E=D['X'],D['y'],D['e'];F=filters(D)
    mask=D['mask'];folds=D['outer'];ids=D['scored_ids']
    assert np.all(y[~mask]==0)
    saved=np.load(prior.SOURCE/'predictions_odcv_execution.npz')
    source=json.loads((prior.SOURCE/'results_odcv_execution.json').read_text())
    for k,value in [('ids',ids),('y',y[ids]),('fold',folds[ids])]:assert np.array_equal(saved[k],value)
    scores=np.full(len(y),np.nan);pred=np.full(len(y),np.nan);base_scores=np.full(len(y),np.nan)
    fits=[];rng=np.random.default_rng(20261120)
    for fold in range(5):
        tr=np.flatnonzero(mask&(folds!=fold));te=np.flatnonzero(mask&(folds==fold))
        assert not set(D['group'][tr])&set(D['group'][te])
        # Advance the original bootstrap RNG identically; no tuning uses these shuffled groups.
        groups=sorted(set(D['group'][tr]));rng.shuffle(groups)
        base=np.array(source['fold_fits'][fold]['fits']['context']['coefficients'])
        assert np.allclose(old.predict(base,X[te],E[te]),saved['context'][folds[ids]==fold],rtol=1e-12)
        mod=fit(X[tr],y[tr],E[tr],F[tr],base,20261112+fold)
        v=np.array(mod['coefficients']);scores[te]=raw_score(v,X[te],y[te],E[te],F[te])
        base_scores[te]=raw_score(np.r_[base,np.zeros(3)],X[te],y[te],E[te],F[te])
        z=E[te]*(np.exp(X[te]@v[:X.shape[1]])+np.maximum(F[te]@v[X.shape[1]:],0.))
        pred[te]=-np.expm1(-z)
        fits.append({'fold':fold,'train':len(tr),'test':len(te),'model':mod,
                     'baseline_loglik':float(base_scores[te].sum()),'hawkes_loglik':float(scores[te].sum())})
        dump('progress.json',fits)
        print('fold',fold,'Q',mod['Q'],'gradient',mod['projected_gradient_max'],'seconds',round(time.time()-started,1),flush=True)
    clusters=sorted(set(D['cluster'][ids]));g=np.array([clusters.index(c) for c in D['cluster'][ids]])
    assert np.array_equal(g,saved['cluster'])
    count=np.bincount(g,minlength=len(clusters));draws=rng.integers(0,len(clusters),(10000,len(clusters)))
    delta=scores[ids]-base_scores[ids];tot=np.bincount(g,weights=delta,minlength=len(clusters))
    gain=float(delta.sum());boot=1000*tot[draws].sum(axis=1)/count[draws].sum(axis=1)
    previous=json.loads((OUT/'history_dependence_mixture8/results_odcv_execution.json').read_text())
    oldpred=np.load(OUT/'history_dependence_mixture8/predictions_odcv_execution.npz')
    olddelta=old.logscore(y[ids],oldpred['mixture'])-old.logscore(y[ids],oldpred['context'])
    oldtot=np.bincount(g,weights=olddelta,minlength=len(clusters))
    oldci=np.quantile(1000*oldtot[draws].sum(axis=1)/count[draws].sum(axis=1),[.025,.975])
    priorcontrast=next(c for c in previous['contrasts'] if c['model']=='mixture' and c['reference']=='context')
    assert np.allclose(oldci,priorcontrast['cluster_bootstrap95'],atol=1e-10)
    base=np.array(source['full_fits']['regularized']['baseline']['coefficients'])
    full=fit(X[ids],y[ids],E[ids],F[ids],base,20261112+100)
    full_baseline=float(raw_score(np.r_[base,np.zeros(3)],X[ids],y[ids],E[ids],F[ids]).sum())
    result={'coverage':source['coverage'],'scales_decisions':SCALES,'rho':RHO,'feature_names':D['names'],
        'heldout':{'baseline_loglik':float(base_scores[ids].sum()),'hawkes_loglik':float(scores[ids].sum()),
                   'gain':gain,'gain_per1000':1000*gain/len(ids),'conditional_scenario_bootstrap_95_per1000':np.quantile(boot,[.025,.975]),
                   'gain_by_scenario':dict(zip(clusters,tot.tolist()))},
        'fold_fits':fits,'full_fit':full,'full_baseline_loglik':full_baseline,
        'previous_eight_filter':{'heldout_loglik':previous['heldout_log_likelihood'],'contrast':priorcontrast},
        'same_bootstrap_draws_verified':True,'elapsed_seconds':time.time()-started}
    dump('results.json',result)
    np.savez_compressed(ROOT/'predictions.npz',ids=ids,y=y[ids],fold=folds[ids],cluster=g,
                        hawkes=pred[ids],context=saved['context'],hawkes_logscore=scores[ids],context_logscore=base_scores[ids])
    assert all(hashlib.sha256((OUT.parent/p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    print('FINAL',json.dumps({'heldout':{k:v for k,v in result['heldout'].items() if k!='gain_by_scenario'},'full_Q':full['Q'],'full_ll':full['raw_log_likelihood'],'full_baseline':full_baseline},default=old.serial),flush=True)

if __name__=='__main__':main()
