"""Audit the eight-component fits against frozen designs and saved predictions."""
from pathlib import Path
import json,hashlib
import numpy as np
import fit_mixture8 as m

checks={}
for n in [p.stem.removeprefix('results_') for p in sorted(m.ROOT.glob('results_*.json'))]:
    d=m.old.dataset(n);f=m.filters(d);design=np.load(m.SOURCE/f'design_{n}.npz')
    r=json.loads((m.ROOT/f'results_{n}.json').read_text());pred=np.load(m.ROOT/f'predictions_{n}.npz');ids=pred['ids']
    for a,b in [('X','X'),('y','y'),('e','exposure'),('mask','scored'),('outer','fold')]:
        assert np.array_equal(d[a],design[b]),(n,a)
    for row in r['fold_fits']:
        te=ids[pred['fold']==row['fold']];t=np.array(row['coefficients'])
        assert np.allclose(m.score_parameters(t,d['X'][te],d['e'][te],f[te]),pred['mixture'][pred['fold']==row['fold']],rtol=1e-12)
        assert row['projected_gradient_max']<.001 and not row['weight_at_upper_bound']
    assert r['full_fit']['projected_gradient_max']<.001 and not r['full_fit']['weight_at_upper_bound']
    for model,ll in r['heldout_log_likelihood'].items():
        assert abs(m.old.logscore(pred['y'],pred[model]).sum()-ll)<1e-8
    checks[n]={'design_identical_to_frozen_export':True,'saved_mixture_predictions_replayed':True,
               'raw_scores_reconciled':True,'projected_gradient_below_0.001':True,
               'no_weight_upper_bounds_active':True,**r['checks']}
original=json.loads((m.ROOT/'input_integrity.json').read_text())
assert all(hashlib.sha256(Path(k).read_bytes()).hexdigest()==v for k,v in original['sha256'].items())
(m.ROOT/'verification.json').write_text(json.dumps({'checks':checks,'prior_analysis_files_unchanged':True,
    'number_prior_files_verified':len(original['sha256'])},indent=2)+'\n')
print('Verified',len(checks),'eight-component endpoints, predictions, gradients and unchanged prior analyses.')
