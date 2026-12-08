"""Independent checks of signed/rectified likelihood and preservation of old fits."""
import json,hashlib
import numpy as np
from scipy.integrate import quad
from scipy.optimize._numdiff import approx_derivative
from fit_Q import ROOT,PREVIOUS,BETA,SCALES,prepare,cache,objective

def independent_score(s,model):
    theta=np.array(model['coef'][:4]);Q=np.array(model['coef'][4:]);times=s['events']
    base=lambda t:np.exp(theta[0]+theta[1]*np.log1p(t)+s['cov'][2:]@theta[2:])
    logsum=0.
    for i,t in enumerate(times):
        raw=sum(np.dot(Q,np.exp(-BETA*(t-ti))) for ti in times[:i])
        logsum+=np.log(base(t)+max(raw,0.))
    integ=quad(base,0,s['T'],epsabs=1e-10,epsrel=1e-10)[0]
    for i,t in enumerate(times):
        stop=times[i+1] if i+1<len(times) else s['T'];L=stop-t
        # Direct summation of all prior events, independent of recursive states.
        coeff=Q*np.exp(-np.outer(t-times[:i+1],BETA)).sum(axis=0)
        value=quad(lambda u:max(0.,np.dot(coeff,np.exp(-BETA*u))),0,L,
                   points=np.linspace(0,L,max(2,int(np.ceil(L/.05))+1))[1:-1],
                   epsabs=2e-10,epsrel=2e-10,limit=2000)[0]
        integ+=value
    return float(logsum-integ)

def main():
    inputs=json.loads((ROOT/'input_integrity.json').read_text())
    for p,h in inputs.items():assert hashlib.sha256((ROOT.parent.parent/p).read_bytes()).hexdigest()==h,p
    data=prepare(json.loads((PREVIOUS/'eligible_sessions.json').read_text()))
    result=json.loads((ROOT/'results.json').read_text());previous=json.loads((PREVIOUS/'results.json').read_text())
    assert result['repository_fold_map']==previous['repository_fold_map']
    assert set(result['session_scores'])==set(previous['session_scores'])
    replay=abs(sum(independent_score(s,result['full_fit']) for s in data)-result['full_loglik'])
    fits={f['fold']:f for f in result['fits']};deltas=[]
    for s in data:
        row=result['session_scores'][s['sid']];model=fits[row['fold']]['signed']
        replay=max(replay,abs(independent_score(s,model)-row['signed_loglik']))
        assert row['baseline_loglik']==previous['session_scores'][s['sid']]['baseline_loglik']
        deltas.append(row['gain'])
    assert replay<2e-7,replay
    assert abs(sum(deltas)-result['heldout']['gain'])<1e-9
    cases=[('full',data,result['full_fit'])]
    for f in result['fits']:
        train=[s for s in data if result['repository_fold_map'][s['repo']]!=f['fold']]
        cases.append((str(f['fold']),train,f['signed']))
    if (ROOT/'regularized_full_fit.json').exists():
        reg=json.loads((ROOT/'regularized_full_fit.json').read_text())
        cases.append(('regularized_full',data,reg['model']))
        err=abs(sum(independent_score(s,reg['model']) for s in data)-reg['raw_loglik'])
        replay=max(replay,err);assert err<2e-7
    projected={};grad_errors={}
    for name,ss,model in cases:
        c=cache(ss);v=np.array(model['coef']);fun=lambda z:objective(z,c,model['rho'],model['baseline_ridge'],True)
        val,g=fun(v);num=approx_derivative(lambda z:fun(z)[0],v,method='3-point').ravel()
        err=float(np.max(np.abs(g-num)));grad_errors[name]=err
        assert err<2e-4,(name,err)
        bounds=np.array([[-20,5]]+[[-4,4]]*3+[[-10*b,10*b] for b in BETA])
        pg=v-np.clip(v-g,bounds[:,0],bounds[:,1]);projected[name]=float(np.max(np.abs(pg)))
        assert projected[name]<1e-3,(name,projected[name])
    assert result['full_loglik']>=previous['full_data_constrained_mle']['context_hawkes5']['loglik']-1e-7
    # Demonstrate the required sum-before-clipping convention explicitly.
    a=np.array([-1.,1.,0.,0.,0.]);lags=np.array([.61,.01]);parts=np.exp(-np.outer(lags,BETA))@(a*BETA)
    assert max(parts.sum(),0.)!=np.maximum(parts,0.).sum()
    checks={'status':'passed','coefficient_and_penalty':'Q directly, with rho/2 sum Q_q^2','unchanged_input_files':len(inputs),'max_independent_likelihood_error':replay,
            'finite_difference_gradient_errors':grad_errors,'projected_gradient_residuals':projected,
            'same_cohort_and_folds':True,'same_baseline_scores':True,'positive_part_after_memory_sum':True,
            'full_fit_likelihood_nests_old_nonnegative_fit':True,
            'equivalent_Q_bound_active_in_full_fit':result['full_fit']['weight_bound_active'],
            'interpretation':'Checks verify numerical implementation and local constrained stationarity. They do not prove a global optimum or identify stable physical coefficients. Bound dependence is reported separately.'}
    (ROOT/'verification.json').write_text(json.dumps(checks,indent=2)+'\n');print(json.dumps(checks,indent=2))

if __name__=='__main__':main()
