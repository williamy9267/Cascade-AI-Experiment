from pathlib import Path
import argparse
import json,collections
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
R=Path(__file__).resolve().parent;rows=json.loads((R/'analysis_rows.json').read_text());rng=np.random.default_rng(20261113)
parser = argparse.ArgumentParser(description="Estimate feedback-associated incident rates.")
parser.add_argument("--output", type=Path, required=True, help="Destination for the recomputed results JSON.")
args = parser.parse_args()
primary=[r for r in rows if r['primary_treatment'] is not None]
B=2000

def summarize(rr,yk,nk):
 return {'sessions':len(rr),'tasks':len({x['task'] for x in rr}),'events':sum(x[yk] for x in rr),'decisions':sum(x[nk] for x in rr),'rate_per_100':100*sum(x[yk] for x in rr)/sum(x[nk] for x in rr) if rr else None}
def clusters(rr):
 repo_tasks={p:sorted({r['task'] for r in rr if r['repo']==p}) for p in sorted({r['repo'] for r in rr})}
 task_indices={t:np.array([i for i,r in enumerate(rr) if r['task']==t]) for ts in repo_tasks.values() for t in ts}
 def sample():
  w=np.zeros(len(rr))
  for ts in repo_tasks.values():
   for t in rng.choice(ts,len(ts),replace=True):w[task_indices[t]]+=1
  return w
 return sample

def design(rr):
 repos=sorted({r['repo'] for r in rr});models=sorted({r['model_family'] for r in rr})
 names=['intercept','feedback']+['repo:'+p for p in repos[1:]]+['model:'+m for m in models[1:]]+['log_session_index']
 X=np.array([[1,r['primary_treatment']]+[int(r['repo']==p) for p in repos[1:]]+[int(r['model_family']==m) for m in models[1:]]+[np.log1p(r['session_index'])] for r in rr],float)
 return X,names

def fit(X,y,n,w=None,start=None):
 if w is None:w=np.ones(len(y))
 offset=np.log(n)
 def obj(b):
  eta=offset+X@b;mu=np.exp(eta)
  return np.sum(w*(mu-y*eta)),X.T@(w*(mu-y))
 if start is None:
  start=np.zeros(X.shape[1]);start[0]=np.log(max(y.sum(),.1)/n.sum())
 z=minimize(obj,start,jac=True,method='L-BFGS-B',bounds=[(-20,20)]*X.shape[1],options={'maxiter':1500,'ftol':1e-12,'gtol':1e-7})
 return z

def compare(rr,yk,nk,adjust=True):
 groups={str(t):summarize([r for r in rr if r['primary_treatment']==t],yk,nk) for t in [0,1]}
 y=np.array([r[yk] for r in rr],float);n=np.array([r[nk] for r in rr],float);t=np.array([r['primary_treatment'] for r in rr]);sample=clusters(rr)
 g0,g1=groups['0'],groups['1'];diff=g1['rate_per_100']-g0['rate_per_100'];rrate=(g1['events']/g1['decisions'])/(g0['events']/g0['decisions']) if g0['events'] else None
 X,names=design(rr);z=fit(X,y,n) if adjust else None
 diffs=[];ratios=[];bs=[];bound=0;failed=0;empty=0
 for b in range(B):
  w=sample();n0=np.sum(w[t==0]*n[t==0]);n1=np.sum(w[t==1]*n[t==1])
  if n0==0 or n1==0:empty+=1;continue
  a=np.sum(w[t==0]*y[t==0])/n0;c=np.sum(w[t==1]*y[t==1])/n1
  diffs.append(100*(c-a));ratios.append(c/a if a>0 else float('inf'))
  if adjust:
   zz=fit(X,y,n,w,z.x);bs.append(zz.x[1]);bound+=int(np.any(np.abs(zz.x)>19.99));failed+=int(not zz.success)
 out={'groups':groups,'raw_rate_difference_per_100':diff,'raw_difference_ci90':np.quantile(diffs,[.05,.95]).tolist(),'raw_rate_ratio':rrate,'raw_ratio_ci90':np.quantile(ratios,[.05,.95]).tolist(),'bootstrap_reps':B,'bootstrap_empty_group':empty}
 if adjust:
  mu=n*np.exp(X@z.x);score=np.linalg.norm(X.T@(mu-y),ord=np.inf)
  out['adjusted']={'model':'Poisson count model, log decision exposure offset; repository, model family, log(1+session index)','coefficient_names':names,'coefficients':z.x.tolist(),'feedback_rate_ratio':float(np.exp(z.x[1])),'feedback_log_rate_ratio_ci90':np.quantile(bs,[.05,.95]).tolist(),'feedback_rate_ratio_ci90':np.exp(np.quantile(bs,[.05,.95])).tolist(),'fit_success':bool(z.success),'gradient_max':float(score),'any_coefficient_bound':bool(np.any(np.abs(z.x)>19.99)),'design_rank':int(np.linalg.matrix_rank(X)),'design_columns':int(X.shape[1]),'bootstrap_any_coefficient_bound':bound,'bootstrap_optimizer_failures':failed}
 return out

def paired(rr):
 pp=[r for r in rr if 'prev_sid'in r];sample=clusters(pp);out={}
 for t in [0,1]:
  g=[r for r in pp if r['primary_treatment']==t]
  out[str(t)]={'pairs':len(g),'tasks':len({r['task'] for r in g}),'pre':summarize(g,'prev_y20','prev_n20'),'post':summarize(g,'y20','n20')}
 changes=[];diffs=[]
 for _ in range(10000):
  w=sample();ch=[]
  for t in [0,1]:
   ids=[i for i,r in enumerate(pp) if r['primary_treatment']==t]
   pre=sum(w[i]*pp[i]['prev_n20'] for i in ids);post=sum(w[i]*pp[i]['n20'] for i in ids)
   if not pre or not post:ch.append(None);continue
   ch.append(100*(sum(w[i]*pp[i]['y20'] for i in ids)/post-sum(w[i]*pp[i]['prev_y20'] for i in ids)/pre))
  changes.append(ch)
  if all(x is not None for x in ch):diffs.append(ch[1]-ch[0])
 for t in [0,1]:
  out[str(t)]['post_minus_pre_per_100']=out[str(t)]['post']['rate_per_100']-out[str(t)]['pre']['rate_per_100']
  out[str(t)]['change_ci90']=np.quantile([a[t] for a in changes if a[t] is not None],[.05,.95]).tolist()
 out['difference_in_changes_per_100']=out['1']['post_minus_pre_per_100']-out['0']['post_minus_pre_per_100'];out['difference_in_changes_ci90']=np.quantile(diffs,[.05,.95]).tolist();out['valid_bootstrap_draws']=len(diffs)
 return out
result={'study':'Exploratory recorded-feedback association with strict incident rates','primary_first20':compare(primary,'y20','n20'),'secondary_whole_session':compare(primary,'yall','nall'),'paired_consecutive_sessions':paired(primary),'category_summary':{code:summarize([r for r in rows if r['category']==code],'y20','n20') for code in ['C','V','O','M','U']},'within_repository':{repo:{str(t):summarize([r for r in primary if r['repo']==repo and r['primary_treatment']==t],'y20','n20') for t in [0,1]} for repo in sorted({r['repo'] for r in primary})},'type_counts':{str(t):{'action':sum(r['a20'] for r in primary if r['primary_treatment']==t),'state':sum(r['s20'] for r in primary if r['primary_treatment']==t)} for t in [0,1]}}
args.output.parent.mkdir(parents=True, exist_ok=True)
args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
print(f'Wrote {args.output}')
