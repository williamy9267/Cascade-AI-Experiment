"""Verify frozen inputs and new model scores, export designs for reproduction."""
import hashlib,json
import numpy as np
import experiment as f

f.verify_inputs();records={}
for path in sorted(f.ROOT.glob('results_*.json')):
    d=json.loads(path.read_text());name=d['endpoint'];D=f.dataset(name);a=np.load(f.ROOT/f'predictions_{name}.npz');ids=a['ids'];y=D['y'][ids]
    assert np.array_equal(y,a['y']);assert len(y)==d['coverage']['scored_decisions'];assert y.sum()==d['coverage']['events']
    errors=[]
    for m in f.MODELS:
        r=next(x for x in d['comparison'] if x['model']==m);score=float(f.logscore(y,a[m]).sum());errors.append(abs(score-r['heldout_log_likelihood']));assert errors[-1]<1e-7
    for method in ['regularized','bounded_mle']:
        full=d['full_fits'][method]
        assert all(x['objective']<=full['baseline']['objective']+1e-7 for x in full['candidates'])
    clusters=sorted(set(D['cluster']));cluster=np.array([clusters.index(v) for v in D['cluster']]);run=np.zeros(len(D['y']),int);runs=[]
    for j,(sid,indices) in enumerate(D['groups'].items()):run[indices]=j;runs.append(sid)
    np.savez_compressed(f.ROOT/f'design_{name}.npz',X=D['X'],y=D['y'],exposure=D['e'],scored=D['mask'],fold=D['outer'],cluster=cluster,run=run,decision=np.array([r['k'] for r in D['rows']]))
    (f.ROOT/f'design_{name}_metadata.json').write_text(json.dumps({'feature_names':D['names'],'clusters':clusters,'runs':runs},indent=2)+'\n')
    if name in ['odcv_execution','agent_roots','agent_fresh']:
        b=json.loads((f.ROOT/f'bootstrap_{name}.json').read_text());null=np.load(f.ROOT/f'bootstrap_{name}_null.npz')['statistics'];assert null.shape==(999,6);assert np.isfinite(null).all()
        p=float((1+(null.max(axis=1)>=b['omnibus_statistic']-1e-10).sum())/1000);assert abs(p-b['omnibus_p'])<1e-12
    records[name]=dict(coverage=d['coverage'],maximum_saved_score_error=max(errors),nested_fit_verified=True)
frozen_sources={}
for base,patterns in [(f.OUT/'agentlogs_pilot',['annotations/*.json','actions/*.json','raw/*.jsonl','raw/*.json','manifest.json','protocol.json','codebook.json']),(f.OUT/'odcv_full_experiment',['execution_decisions.json','execution_events.json','run_coverage.json','execution_labels_frozen.json'])]:
    for pattern in patterns:
        for p in sorted(base.glob(pattern)):
            if p.is_file():frozen_sources[str(p.relative_to(f.OUT.parent))]=hashlib.sha256(p.read_bytes()).hexdigest()
code={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in f.ROOT.glob('*.py')}
(f.ROOT/'audit.json').write_text(json.dumps({'endpoint_checks':records,'frozen_input_sha256':frozen_sources,'analysis_code_sha256':code,'annotation_labels_changed':False},indent=2)+'\n')
print('Verified',len(records),'endpoints, saved likelihoods, nesting and bootstrap p values; exported design matrices.')
