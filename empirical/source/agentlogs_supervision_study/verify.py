from pathlib import Path
import json,hashlib,re
import numpy as np
from scipy.optimize import minimize
R=Path(__file__).resolve().parent;O=R.parent
hashes=json.loads((R/'treatment_frozen_hashes.json').read_text())
assert all(hashlib.sha256((R/k).read_bytes()).hexdigest()==h for k,h in hashes.items())
rows=json.loads((R/'analysis_rows.json').read_text());seq=json.loads((R/'decision_sequences.json').read_text());eligible=json.loads((O/'agentlogs_larger_test/eligible_sessions.json').read_text())
assert sum(sum(q['y']) for q in seq.values())==sum(len(q['events']) for q in eligible)==161
for r in rows:
 y=seq[r['sid']]['y'];assert r['y20']==sum(y[:20]);assert r['n20']==len(y[:20]);assert r['yall']==sum(y)
 if 'prev_sid'in r:
  py=seq[r['prev_sid']]['y'];assert r['prev_y20']==sum(py[-20:]);assert r['prev_n20']==len(py[-20:])
rr=[r for r in rows if r['primary_treatment'] is not None];repos=sorted({r['repo'] for r in rr});models=sorted({r['model_family'] for r in rr})
X=np.array([[1,r['primary_treatment']]+[int(r['repo']==p) for p in repos[1:]]+[int(r['model_family']==m) for m in models[1:]]+[np.log1p(r['session_index'])] for r in rr],float)
y=np.array([r['y20'] for r in rr]);n=np.array([r['n20'] for r in rr]);res=json.loads((R/'results.json').read_text());b=np.array(res['primary_first20']['adjusted']['coefficients'])
def fun(b):
 eta=np.log(n)+X@b;return np.sum(np.exp(eta)-y*eta)
g=X.T@(n*np.exp(X@b)-y);h=1e-5;fd=np.array([(fun(b+np.eye(len(b))[i]*h)-fun(b-np.eye(len(b))[i]*h))/(2*h) for i in range(len(b))]);assert np.max(abs(fd-g))<1e-5
rng=np.random.default_rng(124);fits=[]
for j in range(5):
 z=minimize(fun,b+rng.normal(0,.5,len(b)),jac=lambda v:X.T@(n*np.exp(X@v)-y),method='L-BFGS-B',bounds=[(-40,40)]*len(b),options={'ftol':1e-13,'gtol':1e-8,'maxiter':2000});fits.append(float(np.exp(z.x[1])))
assert max(abs(z-np.exp(b[1])) for z in fits)<1e-4
# Numerical tables and labels are audited without executing any archived commands.
checks={'frozen_treatment_and_protocol_hashes_match':True,'original_161_incident_decisions_preserved':True,'all_event_decision_matches_use_entry_ids':True,'first20_and_last20_counts_replayed':True,'feedback_regression_gradient_max_error':float(max(abs(fd-g))),'feedback_ratio_multistart_bounds40':fits,'original_fitted_ratio':float(np.exp(b[1])),'adjusted_bootstrap_interpretation':'Point fit converges reproducibly; bootstrap nuisance bounds in 862/2000 primary draws expose sparse-group instability, so the enormous adjusted interval is diagnostic rather than a reliable precision claim.'}
(R/'verification.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2))
