"""Apply the unchanged eight-filter estimator to the existing sensitivity endpoints."""
from pathlib import Path
import hashlib,json
import fit_mixture8 as m

names=['odcv_no_schema','odcv_core','agent_fresh_no_azure']
protocol={'date':'2026-11-12','purpose':'Use the same eight-filter specification for the existing event-definition and repository sensitivities',
 'endpoints':names,'scales_decisions':m.SCALES.tolist(),'weight_penalties':m.PENALTIES,
 'procedure':'Unchanged estimator and grouped validation; exploratory; no new p values',
 'script_sha256':hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()}
(m.ROOT/'sensitivity_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
targets={f'{kind}_{n}.{ext}' for n in names for kind,ext in [('results','json'),('predictions','npz')]}
before={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for base in [m.SOURCE,m.ROOT,m.ROOT.parent/'history_dependence_mixture'] for pat in ['results_*.json','predictions_*.npz','bootstrap_*.json','findings.json','comparison_table.csv'] for p in base.glob(pat) if not (base==m.ROOT and p.name in targets)}
m.old.verify_inputs()
for name in names:m.run(name)
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in before.items())
(m.ROOT/'sensitivity_integrity.json').write_text(json.dumps({'prior_results_unchanged':True,'sha256':before},indent=2)+'\n')
