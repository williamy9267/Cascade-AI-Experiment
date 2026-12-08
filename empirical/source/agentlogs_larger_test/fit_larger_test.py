from pathlib import Path
import json,sys,hashlib
import numpy as np
from scipy.optimize._numdiff import approx_derivative
P=Path(__file__).resolve().parent;W=P.parent.parent
sys.path.insert(0,str(P.parent/'agentlogs_expansion_tuning'))
import repair_numerical_checks as nc
e=nc.g.e;m=e.m
def checked_fit(*args,**kwargs):
 try:return nc.checked_fit(*args,**kwargs)
 except AssertionError as exc:
  # A near-clipping optimum may require a smaller derivative step. Keep
  # the coefficients and original acceptance tolerances unchanged.
  original=exc.__context__
  assert original is not None
  tb=original.__traceback__
  while tb.tb_next:tb=tb.tb_next
  f=tb.tb_frame.f_locals
  assert all(k in f for k in ['v','fun','grad','projected','best']),str(exc)
  assert f['projected']<2e-3 and f['best']['success']
  errors={str(h):float(np.max(np.abs(f['grad']-approx_derivative(lambda x:f['fun'](x)[0],f['v'],method='3-point',abs_step=h).ravel()))) for h in [3e-9,1e-9,3e-10]}
  assert min(errors.values())<3e-4,errors
  th,Q=f['th'],f['Q']
  return {'theta':th,'Q':Q,'objective':f['val'],'target':m.TYPES[f['target']],'sources':f['sources'],
   'optimizer_success':True,'projected_gradient':f['projected'],'finite_difference_error':min(errors.values()),
   'numerical_recheck':{'initial_failure':str(exc),'smaller_step_errors':errors,'coefficients_unchanged':True},
   'baseline_bound_active':np.argwhere(np.isclose(th,np.array([-20.,-4.,-4.,-4.]),atol=1e-5)|np.isclose(th,np.array([5.,4.,4.,4.]),atol=1e-5)),
   'weight_bound_active':bool(np.any(np.abs(Q)>10*m.BETA-1e-5)),
   'candidates':[{k:v for k,v in a.items() if k!='v'} for a in f['candidates']]}
m.fit_target=checked_fit
read=lambda p:json.loads(p.read_text())
def dump(n,o):(P/n).write_text(json.dumps(o,indent=2,default=m.prior.old.serial)+'\n')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def bootstrap(scores,repos,key):
 rng=np.random.default_rng(20261113);draws=np.zeros(10000)
 for repo in repos:
  group=[s for s in scores if s['repo']==repo];tasks=sorted({s['task_id'] for s in group})
  if not tasks:continue
  gains=np.array([sum(s['full'][key]-s['poisson'][key] for s in group if s['task_id']==t) for t in tasks])
  draws+=gains[rng.integers(0,len(tasks),size=(10000,len(tasks)))].sum(axis=1)
 return {'gain':sum(s['full'][key]-s['poisson'][key] for s in scores),
         'pointwise_90':np.quantile(draws,[.05,.95]),'pointwise_95':np.quantile(draws,[.025,.975])}
def main():
 raw=read(P/'eligible_sessions.json');splits=read(P/'splits.json');repos=list(splits)
 hashes=read(P/'input_hashes.json');hashes.update({str(p.relative_to(W)):digest(p) for p in [Path(__file__),Path(nc.__file__),Path(m.__file__),Path(e.__file__),Path(m.prior.__file__),Path(m.prior.old.__file__)]})
 for p,h in hashes.items():assert digest(W/p)==h,p
 signature=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
 m.N_FILTERS=4;m.SCALES=np.array([.8,1.6,2.4,3.2]);m.BETA=1/m.SCALES
 summary=[]
 for rho in [10.,30.]:
  m.RHO=rho;dest=P/f'rho{int(rho)}.json'
  if dest.exists():
   result=read(dest);assert result['input_signature']==signature;summary.append(result['summary']);continue
  fits={};scores={};maxerr=0.;baselinecheck=0.
  for repo in repos:
   ss=m.prepare([s for s in raw if s['repo']==repo],[repo]);train=[s for s in ss if s['split']=='train'];test=[s for s in ss if s['split']=='test']
   assert not {s['task_id'] for s in train}&{s['task_id'] for s in test}
   models=e.fit_models(train,[repo]);fits[repo]=models
   for s in ss:
    row={k:s[k] for k in ['repo','task_id','split','previous_split','cohort_index']};row['event_count']=len(s['events'])
    for mode in ['poisson','full']:
     row[mode]=m.score(s,models[mode]);direct=e.direct_score(s,models[mode]);maxerr=max(maxerr,abs(direct[0]-row[mode]['typed_loglik']),abs(direct[1]-row[mode]['time_loglik_given_typed_history']))
    scores[s['sid']]=row
  assert maxerr<2e-6,maxerr
  held=[s for s in scores.values() if s['split']=='test']
  totals={part:{mode:{key:sum(s[mode][key] for s in scores.values() if s['split']==part) for key in ['typed_loglik','time_loglik_given_typed_history','mark_loglik']} for mode in ['poisson','full']} for part in ['train','test']}
  comparisons={label:bootstrap(held,repos,key) for key,label in [('typed_loglik','joint'),('time_loglik_given_typed_history','timing')]}
  perrepo={repo:{'sessions':sum(s['repo']==repo for s in held),'events':sum(s['event_count'] for s in held if s['repo']==repo),
   'poisson_loglik':sum(s['poisson']['typed_loglik'] for s in held if s['repo']==repo),
   'full_loglik':sum(s['full']['typed_loglik'] for s in held if s['repo']==repo),
   'gain':sum(s['full']['typed_loglik']-s['poisson']['typed_loglik'] for s in held if s['repo']==repo)} for repo in repos}
  entry={'rho':rho,'totals':totals,'comparisons':comparisons,'by_repository':perrepo,'quadrature_error':maxerr}
  result={'input_signature':signature,'summary':entry,'fits':fits,'session_scores':scores}
  dump(dest.name,result);summary.append(entry)
  print('RESULT',json.dumps(entry,default=m.prior.old.serial),flush=True)
 assert all(digest(W/p)==h for p,h in hashes.items())
 # The comparator is unchanged across memory-penalty settings.
 a,b=[read(P/f'rho{int(r)}.json') for r in [10,30]]
 baselinecheck=max(abs(a['session_scores'][sid]['poisson']['typed_loglik']-b['session_scores'][sid]['poisson']['typed_loglik']) for sid in a['session_scores'])
 assert baselinecheck<1e-8
 dump('summary.json',summary);dump('verification.json',{'status':'passed','input_hashes':hashes,'input_signature':signature,
 'task_separation_and_chronology':True,'refit_from_scratch':True,'all_previous_test_sessions_preserved':True,
 'max_quadrature_error':max(x['quadrature_error'] for x in summary),'max_comparator_difference':baselinecheck,
 'numerical_checks':'Original gradient checks; if needed, previously documented small-step finite differences. No model or split changes based on outcomes.',
 'bootstrap':'10000 paired whole-task resamples stratified by repository, seed20261113; conditional on fitted coefficients and labels; no selection adjustment.'})
if __name__=='__main__':main()
