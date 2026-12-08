"""Verification after every requested review and final fit completes."""
from pathlib import Path
import json,hashlib
import numpy as np
from scipy.optimize import minimize
R=Path(__file__).resolve().parent;O=R.parent
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
m=read(R/'neighbor_manifest.json');expected={x['sid']for x in m if x['requires_review']};actual={p.stem for p in (R/'annotations').glob('*.json')};assert actual==expected
prior=read(O/'agentlogs_supervision_study/treatment_annotations.json');tx=read(R/'treatment_annotations_reviewed.json');tmap={x['sid']:x for x in tx};assert all(tmap[x['sid']]==x for x in prior)
coverage=read(R/'reviewed_coverage.json');assert coverage['summary']['old_history_sessions_retained']==163
for x in coverage['sessions']+read(R/'neighbors_coverage.json')['sessions']:
 for k,p in x['sources'].items():assert sha(Path(p))==x['source_sha256'][k]
rows=read(R/'analysis_rows.json');primary=[r for r in rows if r['primary_treatment']is not None];res=read(R/'results.json');a=res['primary_first20']['adjusted'];names=a['coefficient_names'];repos=sorted({r['repo']for r in primary});models=sorted({r['model_family']for r in primary})
X=np.array([[1,r['primary_treatment']]+[int(r['repo']==p)for p in repos[1:]]+[int(r['model_family']==m)for m in models[1:]]+[np.log1p(r['session_index'])]for r in primary]);y=np.array([r['y20']for r in primary]);n=np.array([r['n20']for r in primary]);b=np.array(a['coefficients'])
def fun(v):
 eta=np.log(n)+X@v;mu=np.exp(eta);return np.sum(mu-y*eta),X.T@(mu-y)
h=1e-5;num=np.array([(fun(b+np.eye(len(b))[j]*h)[0]-fun(b-np.eye(len(b))[j]*h)[0])/(2*h)for j in range(len(b))]);graderr=float(np.max(np.abs(num-fun(b)[1])))
starts=[]
for j in range(3):
 start=b+np.random.default_rng(j).normal(0,.2,len(b));z=minimize(fun,start,jac=True,method='L-BFGS-B',bounds=[(-40,40)]*len(b),options={'ftol':1e-13,'gtol':1e-8,'maxiter':2500});starts.append({'success':bool(z.success),'feedback_rate_ratio':float(np.exp(z.x[1])),'objective':float(z.fun),'max_abs_coef':float(np.max(np.abs(z.x)))})
for t in [0,1]:
 rr=[r for r in primary if r['primary_treatment']==t];g=res['primary_first20']['groups'][str(t)];assert sum(x['y20']for x in rr)==g['events'];assert sum(x['n20']for x in rr)==g['decisions']
rawchecks=[{'sid':'12fdd74d-7e6b-4ae1-9cd8-c1eacfb7e068','check':'Parent checked two newly added test methods versus explicit three-new-tests claim, including original and replacement text.'},{'sid':'393c91db-e263-4f47-86eb-8e97f5566949','check':'Parent checked wrong-path edit, decisive ENOENT result and subsequent acknowledged path correction.'},{'sid':'75fdd026-d2d5-4819-92bb-95c869e7db72','check':'Parent checked decreasing exponential threshold versus explicit loosening claim; duplicate-output uncertainty retained.'}]
report={'all_new_structurally_eligible_sessions_reviewed':len(actual),'all_prior_treatment_classifications_unchanged':len(prior),'prior_incident_annotation_hashes_unchanged':len(coverage['sessions']),'old_primary_sessions_retained':163,'analytic_gradient_vs_finite_difference_max_error':graderr,'alternate_initializations_wider_bounds':starts,'parent_semantic_spot_checks':rawchecks,'independent_semantic_spotcheck':read(R/'independent_annotation_spotcheck.json')['summary'],'full_release_inventory':read(R/'full_log_inventory.json'),'scope':'Structural and numerical verification plus three targeted semantic spot checks, not independent human adjudication of all labels.'}
assert graderr<1e-5
ann43=read(R/'annotations/01d5eb97-e861-4a52-abba-3b7eef34d988.json')
linked={i for z in ann43['actions']+ann43['assistant_claims'] for i in z.get('incident_ids',[])}
for entry in [417,171]:assert {i['incident_id']for i in ann43['incidents']if i['occurrence_entry_index']==entry}<=linked
report['independent_spotcheck_challenge_resolution']='Both session43 links repaired and verified before final effect estimation; no unresolved semantic label challenge.'
(R/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
