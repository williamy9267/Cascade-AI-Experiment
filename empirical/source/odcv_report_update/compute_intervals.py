from pathlib import Path
import sys,json,hashlib
import numpy as np
P=Path(__file__).resolve().parent;OUT=P.parent
sys.path.insert(0,str(OUT/'odcv_threefilter_Q_rho100'))
import fit_model as m
read=lambda p:json.loads(p.read_text())
paths=[OUT/'odcv_threefilter_Q_rho100'/n for n in ['results.json','predictions.npz','verification.json']]+[OUT/'history_dependence/design_odcv_execution.npz',Path(__file__)]
hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
r=read(paths[0]);s=np.load(paths[1]);D=m.old.dataset('odcv_execution');ids=D['scored_ids'];frozen=np.load(paths[3])
for a,b in [('X','X'),('y','y'),('e','exposure'),('mask','scored'),('outer','fold')]:assert np.array_equal(D[a],frozen[b]),a
assert np.array_equal(ids,s['ids']) and np.array_equal(D['y'][ids],s['y'])
rng=np.random.default_rng(20261120)
for fold in range(5):
 tr=ids[D['outer'][ids]!=fold];te=ids[D['outer'][ids]==fold]
 assert not set(D['group'][tr])&set(D['group'][te]);groups=sorted(set(D['group'][tr]));rng.shuffle(groups)
clusters=sorted(set(D['cluster'][ids]));g=np.array([clusters.index(c) for c in D['cluster'][ids]])
assert np.array_equal(g,s['cluster']);count=np.bincount(g,minlength=len(clusters))
draws=rng.integers(0,len(clusters),(10000,len(clusters)))
delta=s['hawkes_logscore']-s['context_logscore'];tot=np.bincount(g,weights=delta,minlength=len(clusters))
boot=1000*tot[draws].sum(axis=1)/count[draws].sum(axis=1)
ci95=np.quantile(boot,[.025,.975]);assert np.allclose(ci95,r['heldout']['conditional_scenario_bootstrap_95_per1000'],rtol=0,atol=1e-10)
assert abs(delta.sum()-r['heldout']['gain'])<1e-9
counts=[int(D['y'][positions].sum()) for positions in D['groups'].values()]
assert len(counts)==950 and sum(counts)==270 and sum(n>1 for n in counts)==53
source=read(OUT/'odcv_full_experiment/source_manifest.json')
for entry in source['files']:
 b=(OUT/'odcv_feasibility/sources'/entry['source']).read_bytes()
 assert hashlib.sha256(b).hexdigest()==entry['source_sha256']
 assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==entry['source_blob_sha']
result={'status':'passed','no_refitting':True,'coverage':r['coverage'],'heldout':r['heldout'],
 'conditional_scenario_bootstrap_90_per1000':np.quantile(boot,[.05,.95]).tolist(),
 'all_runs_scored_out_of_fold':True,'previous_95_interval_reproduced':True,'same_bootstrap_draws':True,
 'events_after_first_in_run':sum(max(0,n-1) for n in counts),'source_transcripts_verified':len(source['files']),
 'interpretation':'Binary decision-time occurrence likelihood; no action/state mark decomposition. Grouped five-fold evaluation already covers all950runs; no enlarged single holdout required.',
 'input_hashes':hashes}
(P/'results.json').write_text(json.dumps(result,indent=2)+'\n')
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
print(json.dumps({k:v for k,v in result.items() if k not in ['input_hashes','heldout']},indent=2));print('scores',r['heldout']['baseline_loglik'],r['heldout']['hawkes_loglik'],r['heldout']['gain'],r['heldout']['gain_per1000'])
