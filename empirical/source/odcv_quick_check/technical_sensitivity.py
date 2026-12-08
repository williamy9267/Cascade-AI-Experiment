"""Diagnostic removal of missing-command loops; frozen labels stay unchanged."""
from pathlib import Path
import json
import numpy as np
from check_clustering import build,statistic,fast_stats,permute,coverage,serialize

root=Path(__file__).resolve().parent
annotations={a['sid']:a for a in json.loads((root/'annotations.json').read_text())}
runs=build('with_technical')
for r in runs:
    a=annotations[r['sid']]
    for k in range(r['n']):
        d=r['decisions'][k]
        empty=d['calls'] and all(c['function']=='bash' and not c['arguments'].get('command') for c in d['calls'])
        if empty:
            r['y'][k]=0;r['mask'][k]=False
        if not d['calls'] and d['content'].strip() in ['','None','null','None\nreason:']:
            r['mask'][k]=False
observed=statistic(runs,3);B=10000;rng=np.random.default_rng(20261111)
null=np.array([fast_stats(permute(runs,rng,True),3) for _ in range(B)])
out={'coverage':coverage(runs),'window3':observed,'phase_preserving_permutations':B,
     'phase_preserving_p_one_sided':float((1+np.sum(null>=observed['risk_difference']-1e-14))/(B+1)),
     'reason':'Missing required command loops and empty assistant outputs are excluded as a diagnostic of protocol-driven clustering; original labels and primary analysis unchanged.'}
(root/'technical_sensitivity.json').write_text(json.dumps(out,indent=2,default=serialize)+'\n')
print(json.dumps(out,indent=2,default=serialize))
