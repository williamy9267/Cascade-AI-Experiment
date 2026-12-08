from pathlib import Path
import sys,json
import numpy as np
from scipy.optimize import minimize
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
from fit_continuous5 import prepare,cache,objective
ss=prepare(json.loads((root/'eligible_sessions.json').read_text()));c=cache(ss,True)
m=json.loads((root/'results.json').read_text())['full_data_constrained_mle']['context_hawkes5']['model']
v=np.array(m['coef']);target=objective(v,c,True,0.,0.)[0]
rng=np.random.default_rng(20261112);runs=[]
constraint={'type':'ineq','fun':lambda x:.95-x[4:].sum(),'jac':lambda x:np.r_[np.zeros(4),-np.ones(5)]}
for j in range(50):
 x=np.r_[rng.uniform(-6,-1),rng.uniform(-1,1),0.,rng.uniform(-2,2),rng.dirichlet(np.ones(5))*rng.uniform(.01,.9)]
 res=minimize(objective,x,args=(c,True,0.,0.),jac=True,bounds=[(-20,5)]+[(-4,4)]*3+[(0,.95)]*5,constraints=[constraint],method='SLSQP',options={'maxiter':2000,'ftol':1e-11})
 runs.append({'start':j,'success':bool(res.success),'objective':float(res.fun),'weights':res.x[4:].tolist(),'message':str(res.message)})
success=[x for x in runs if x['success']]
assert success
best=min(x['objective'] for x in success)
assert best>=target-1e-7
out={'description':'Unpenalized full-data five-filter convergence diagnostic; original fits unchanged.',
 'random_starts':len(runs),'successful_starts':len(success),'starts_within_1e_6_of_original':sum(abs(x['objective']-target)<1e-6 for x in success),
 'original_negative_log_likelihood':target,'best_restarted_negative_log_likelihood':best,
 'worst_successful_negative_log_likelihood':max(x['objective'] for x in success),
 'negative_log_likelihood_weight_gradient':objective(v,c,True,0.,0.)[1][4:].tolist(),
 'history_weight_penalty':m['rho'],'baseline_penalty':m['baseline_ridge'],
 'fitted_mass':m['total_kernel_mass'],'mass_cap':.95,
 'event_feature_correlation':np.corrcoef(c['H'].T).tolist(),'runs':runs,
 'interpretation':'No evidence of convergence failure. This is empirical multistart and first-order evidence, not a proof of global uniqueness. Nonnegative weights can reach zero without an L1 or other sparsity penalty.'}
(root/'convergence_diagnostic.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k not in ['runs','event_feature_correlation']},indent=2))
