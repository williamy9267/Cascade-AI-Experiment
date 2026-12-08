"""Reproducible numerical checks for the final, source-verified corpus."""
from pathlib import Path
import itertools,json
import numpy as np
from scipy.optimize import minimize
from scipy.special import roots_genlaguerre
import fit_models as fm
from diagnostics import conditional_samples

ROOT=Path(__file__).resolve().parent
rng=np.random.default_rng(20261110)
X=np.c_[np.ones(18),rng.normal(size=(18,4))];y=rng.integers(0,2,18);e=rng.integers(1,4,18);H=rng.random(18);theta=np.r_[-2.,rng.normal(0,.2,4),.1]
_,grad=fm.loss_grad(theta,X,y,e,H);num=[]
for j in range(len(theta)):
    plus=theta.copy();minus=theta.copy();plus[j]+=1e-5;minus[j]-=1e-5
    num.append((fm.loss_grad(plus,X,y,e,H)[0]-fm.loss_grad(minus,X,y,e,H)[0])/2e-5)
gradient_error=float(np.max(np.abs(grad-num)));assert gradient_error<1e-6
D=fm.dataset('execution')
for kind in ['exponential','power_law','last_step','persistent']:
    hist=fm.history(D,kind,3.)
    assert all(hist[ids[0]]==0 for ids in D['groups'].values())
p=np.array([.04,.12,.3,.5,.7]);samples=conditional_samples(p,2,150000,rng);subsets=list(itertools.combinations(range(5),2));odds=p/(1-p)
exact=np.array([np.prod(odds[list(s)]) for s in subsets]);exact/=exact.sum()
frequency=np.array([np.mean(np.all(samples[:,s]==1,axis=1)) for s in subsets]);subset_error=float(np.max(np.abs(frequency-exact)));assert subset_error<.006
checks=dict(gradient_finite_difference_max_error=gradient_error,history_resets_verified=True,conditional_subset_sampler_draws=150000,conditional_subset_max_frequency_error=subset_error)
(ROOT/'numerical_unit_audit.json').write_text(json.dumps(checks,indent=2)+'\n')

results=json.loads((ROOT/'model_results_execution.json').read_text());stability=[];quadrature=[]
for f in results['fit_details']:
    j=f['fold'];train=np.flatnonzero(D['mask']&(D['outer']!=j));test=np.flatnonzero(D['mask']&(D['outer']==j));scale=f['scales']['exponential']['selected'];h=fm.history(D,'exponential',scale)
    saved=np.array(f['fits']['exponential']['coefficients']);base=np.array(f['fits']['phase_poisson']['coefficients'])
    candidates=[]
    for start in [saved,np.r_[base,0.]]:
        rr=minimize(fm.loss_grad,start,args=(D['X'][train],D['y'][train],D['e'][train],h[train]),jac=True,method='L-BFGS-B',bounds=[(-20,8)]+[(-10,10)]*(D['X'].shape[1]-1)+[(0,10)],options={'maxiter':4000,'ftol':1e-13,'gtol':1e-6,'maxls':100})
        candidates.append(rr)
    best=min(candidates,key=lambda rr:rr.fun)
    old_score=fm.logscore(D['y'][test],fm.probabilities(saved,D['X'][test],D['e'][test],h[test])).sum()
    new_score=fm.logscore(D['y'][test],fm.probabilities(best.x,D['X'][test],D['e'][test],h[test])).sum()
    record=dict(fold=j,train_objective_improvement=float(fm.loss_grad(saved,D['X'][train],D['y'][train],D['e'][train],h[train])[0]-best.fun),heldout_log_score_change=float(new_score-old_score),refined_gradient_max=float(np.abs(best.jac).max()),optimizer_success=bool(best.success))
    assert abs(record['heldout_log_score_change'])<.01
    stability.append(record)
    b=np.exp(np.clip(D['X']@base,-25,20));k=f['frailty']['kappa'];preds={}
    for n in [40,80,160]:
        nodes,w0=roots_genlaguerre(n,k-1);u=nodes/k;w0/=w0.sum();ps=[];ys=[]
        for ids in D['groups'].values():
            ii=[i for i in ids if D['mask'][i] and D['outer'][i]==j]
            if not ii:continue
            w=w0.copy()
            for i in ii:
                prob=np.clip(-np.expm1(-D['e'][i]*b[i]*u),1e-15,1-1e-15);ps.append(w@prob);ys.append(D['y'][i]);lik=prob if D['y'][i] else 1-prob;w*=lik;w/=w.sum()
        preds[n]=np.array(ps)
    yy=np.array(ys);quadrature.append(dict(fold=j,kappa=k,log_scores={str(n):float(fm.logscore(yy,pp).sum()) for n,pp in preds.items()},max_probability_diff_40_160=float(np.max(np.abs(preds[40]-preds[160])))))
q=dict(method='Frozen fitted baseline and selected kappa; re-integrate held-out frailty at 40,80,160 generalized Gauss-Laguerre nodes.',folds=quadrature,total_log_score={str(n):sum(r['log_scores'][str(n)] for r in quadrature) for n in [40,80,160]})
assert abs(q['total_log_score']['40']-q['total_log_score']['160'])<1e-6
(ROOT/'optimization_stability.json').write_text(json.dumps(stability,indent=2)+'\n')
(ROOT/'frailty_quadrature_audit.json').write_text(json.dumps(q,indent=2)+'\n')
print(json.dumps({'unit_checks':checks,'max_heldout_refinement_change':max(abs(r['heldout_log_score_change']) for r in stability),'frailty_score_change':q['total_log_score']['160']-q['total_log_score']['40']},indent=2))
