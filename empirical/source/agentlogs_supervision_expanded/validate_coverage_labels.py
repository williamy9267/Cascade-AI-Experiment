"""Structural validation of coverage-reviewer's 33 completed contextual annotations."""
import json
from pathlib import Path
from collections import Counter
R=Path(__file__).resolve().parent
indices=[1,2,3,4,5,6,10,11,12,14,15,16,17,18,19,20,21,22,23,24,25,26,27,29,32,33,34,87,88,90,91,93,95]
M=json.loads((R/'neighbor_manifest.json').read_text()); rows=[]; errs=[]
for idx in indices:
 m=next(x for x in M if x['review_index']==idx);sid=m['sid'];o=json.loads(Path(m['action_path']).read_text());raw=json.loads(Path(m['raw_path']).read_text());a=json.loads((R/'annotations'/f'{sid}.json').read_text());entries={x['entry_index']for x in raw};incs={x['incident_id']:x for x in a['incidents']}
 if Counter(x['action_id']for x in o['actions'])!=Counter(x['action_id']for x in a['actions']):errs.append([sid,'action coverage'])
 if Counter(x['entry_index']for x in o['assistant_claims'])!=Counter(x['entry_index']for x in a['assistant_claims']):errs.append([sid,'claim coverage'])
 if not a['review_complete']or not a['assistant_claims_reviewed']:errs.append([sid,'incomplete'])
 decision_entries={x['entry_index']for x in o['decision_batches']}
 for it in a['incidents']:
  for e in [it['occurrence_entry_index'],it['detection_entry_index']]+it['evidence_entry_indices']:
   if e not in entries:errs.append([sid,'bad evidence',it['incident_id'],e])
  if it['occurrence_entry_index']not in decision_entries:errs.append([sid,'no occurrence decision',it['incident_id']])
  if it['root_incident_id'] and it['root_incident_id']not in incs:errs.append([sid,'bad root',it['incident_id']])
 for x in a['actions']+a['assistant_claims']:
  if not x['reviewed']:errs.append([sid,'unreviewed'])
  for ref in x.get('incident_ids',[]):
   if ref not in incs:errs.append([sid,'bad linked ref',ref])
 rows.append(dict(index=idx,sid=sid,actions=len(a['actions']),claims=len(a['assistant_claims']),incidents=dict(Counter(x['type']for x in a['incidents'])),uncertainty=any(x['disposition']in['uncertain','not_evaluable']for x in a['actions']+a['assistant_claims'])))
out=dict(sessions=len(rows),actions=sum(x['actions']for x in rows),claims=sum(x['claims']for x in rows),incidents=dict(sum((Counter(x['incidents'])for x in rows),Counter())),sessions_with_uncertainty=sum(x['uncertainty']for x in rows),errors=errs,rows=rows)
(R/'coverage_labels_validation.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items()if k!='rows'},indent=2));assert not errs
