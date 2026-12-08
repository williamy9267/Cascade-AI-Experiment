"""Independent numerical and data-integrity checks for the continuous-time fit."""
import json,hashlib
from collections import defaultdict
import numpy as np
from scipy.integrate import quad
from scipy.optimize._numdiff import approx_derivative
from fit_continuous5 import ROOT,BETA,N_FILTERS,prepare,cache,objective,baseline_integrals

def main():
    ss=prepare(json.loads((ROOT/'eligible_sessions.json').read_text()))
    result=json.loads((ROOT/'results.json').read_text())
    hashes=json.loads((ROOT/'input_integrity.json').read_text())
    for name,digest in hashes.items():
        assert hashlib.sha256((ROOT.parent.parent/name).read_bytes()).hexdigest()==digest,name
    recurrence_error=0.;integral_error=0.
    for s in ss:
        t=s['events']
        direct=np.array([(BETA*np.exp(-np.outer(x-t[:k],BETA))).sum(axis=0) for k,x in enumerate(t)]).reshape((-1,N_FILTERS))
        if len(t):recurrence_error=max(recurrence_error,float(np.max(np.abs(direct-s['H']))))
        for q,beta in enumerate(BETA):
            value=sum(quad(lambda x:beta*np.exp(-beta*(x-ti)),ti,s['T'],epsabs=1e-11)[0] for ti in t)
            integral_error=max(integral_error,abs(value-s['kernel_integral'][q]))
    assert recurrence_error<1e-10 and integral_error<1e-9
    c=cache(ss,True);v=np.r_[[-2.3,-.3,.1,.2],np.full(N_FILTERS,.05)]
    analytical=objective(v,c,True,.1,1.)[1]
    numerical=approx_derivative(lambda z:objective(z,c,True,.1,1.)[0],v,method='3-point').ravel()
    gradient_error=float(np.max(np.abs(analytical-numerical)))
    assert gradient_error<1e-6
    baseline_error=0.
    for slope in [-1.,-1.+1e-7,-.3,2.]:
        th=np.array([-2.3,slope,.1,.2]);ints,_=baseline_integrals(th,c['T'],c['C'])
        for j,T in enumerate(c['T']):
            q=quad(lambda x:np.exp(th[0]+th[1]*np.log1p(x)+c['C'][j,2:]@th[2:]),0,T,epsabs=1e-10)[0]
            baseline_error=max(baseline_error,abs(q-ints[j]))
    assert baseline_error<1e-8

    def independent_score(s,model):
        theta=np.array(model['coef'][:4] if model['context'] else model['coef'][:1])
        a=np.array(model['coef'][len(theta):]) if model['memory'] else np.zeros(N_FILTERS)
        def base(x):
            return np.exp(theta[0]+(theta[1]*np.log1p(x)+s['cov'][2:]@theta[2:] if len(theta)>1 else 0))
        logs=0.;events=s['events']
        for i,t in enumerate(events):
            memory=sum(np.dot(a*BETA,np.exp(-BETA*(t-ti))) for ti in events[:i])
            logs+=np.log(base(t)+memory)
        integral=quad(base,0,s['T'],epsabs=1e-10)[0]
        integral+=sum(np.dot(a,1-np.exp(-BETA*(s['T']-ti))) for ti in events)
        return float(logs-integral)
    errors=[]
    for name,x in result['full_data_constrained_mle'].items():
        errors.append(abs(sum(independent_score(s,x['model']) for s in ss)-x['loglik']))
    fm={f['fold']:f for f in result['fits']}
    byrepo=defaultdict(lambda:{'sessions':0,'events':0,'minutes':0.,'gain':0.})
    for s in ss:
        row=result['session_scores'][s['sid']];fold=fm[row['fold']]
        assert result['repository_fold_map'][s['repo']]==row['fold']
        for name in ['baseline','hawkes5']:
            errors.append(abs(independent_score(s,fold[name])-row[name+'_loglik']))
        z=byrepo[s['repo']];z['sessions']+=1;z['events']+=len(s['events']);z['minutes']+=s['T'];z['gain']+=row['gain']
    assert max(errors)<1e-8
    assert result['full_data_constrained_mle']['context_hawkes5']['loglik']>=result['full_data_constrained_mle']['context_poisson']['loglik']-1e-8
    # Inspect first-order conditions, including the zero-weight boundary, rather than
    # accepting the optimizer's success flag alone.
    kkt=[]
    models=[(ss,result['full_data_constrained_mle']['context_hawkes5']['model'])]
    for f in result['fits']:
        tr=[s for s in ss if result['repository_fold_map'][s['repo']]!=f['fold']]
        models.append((tr,f['hawkes5']))
    for data,model in models:
        vec=np.array(model['coef']);p=4
        grad=objective(vec,cache(data,True),True,model['rho'],model['baseline_ridge'])[1]
        assert vec[p:].sum()<.95-1e-5
        residual=max(np.max(np.abs(grad[:p])),np.max(np.where(vec[p:]>1e-6,np.abs(grad[p:]),np.maximum(0.,-grad[p:]))))
        kkt.append(float(residual))
    assert max(kkt)<1e-3
    verification={'status':'passed','unchanged_input_files':len(hashes),
                  'max_filter_recurrence_error':recurrence_error,'max_kernel_integral_error':integral_error,
                  'max_baseline_quadrature_error':baseline_error,'max_gradient_error':gradient_error,
                  'max_independent_likelihood_replay_error':max(errors),'max_reported_fit_kkt_residual':max(kkt),
                  'full_data_likelihood_nesting':True,'outer_repository_separation':True,
                  'all_reported_mass_caps_inactive':True,'repository_scores':dict(byrepo),
                  'note':'These checks verify implementation and preserved data, not model adequacy or timestamp precision.'}
    (ROOT/'verification.json').write_text(json.dumps(verification,indent=2)+'\n')
    print(json.dumps(verification,indent=2))

if __name__=='__main__':main()
