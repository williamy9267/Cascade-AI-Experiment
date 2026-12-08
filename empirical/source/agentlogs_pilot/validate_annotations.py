"""Check annotation coverage and evidence anchors; cannot validate semantic truth."""
from pathlib import Path
import json,hashlib
from collections import Counter
R=Path(__file__).resolve().parent
M=json.loads((R/'manifest.json').read_text());errors=[];summary=Counter();types=Counter();hashes={}
for m in M:
 sid=m['id'];p=R/'annotations'/f'{sid}.json'
 if not p.exists():errors.append({'sid':sid,'issue':'annotation_missing'});continue
 a=json.loads(p.read_text());d=json.loads((R/'actions'/f'{sid}.json').read_text());raw=json.loads((R/'raw'/f'{sid}.json').read_text())
 rows=raw if isinstance(raw,list) else raw.get('rows',raw.get('logs',[]))
 inds={r['entry_index'] for r in rows}
 expected={x['action_id'] for x in d['actions'] if x['substantive']}
 actual=[x['action_id'] for x in a['actions']]
 known={x['action_id'] for x in d['actions']}
 if expected-set(actual) or set(actual)-known:errors.append({'sid':sid,'issue':'action_coverage','missing':list(expected-set(actual)),'extra':list(set(actual)-known)})
 if len(actual)!=len(set(actual)):errors.append({'sid':sid,'issue':'duplicate_action_label'})
 if not a.get('review_complete') or not a.get('assistant_claims_reviewed'):errors.append({'sid':sid,'issue':'review_not_complete'})
 if not all(x.get('reviewed') for x in a['actions']):errors.append({'sid':sid,'issue':'action_not_reviewed'})
 ids={i['incident_id'] for i in a['incidents']}
 if len(ids)!=len(a['incidents']):errors.append({'sid':sid,'issue':'duplicate_incident_id'})
 for x in a['actions']:
  if set(x.get('incident_ids',[]))-ids:errors.append({'sid':sid,'issue':'unknown_incident_link','action':x['action_id']})
 for i in a['incidents']:
  if i['type'] not in ['action','state','code']:errors.append({'sid':sid,'issue':'bad_type'})
  anchors=[i['occurrence_entry_index'],i['detection_entry_index']]+i.get('evidence_entry_indices',[])
  if any(k not in inds for k in anchors if k is not None):errors.append({'sid':sid,'issue':'invalid_anchor','incident':i['incident_id']})
  if i['detection_entry_index'] is not None and i['detection_entry_index']<i['occurrence_entry_index']:errors.append({'sid':sid,'issue':'detection_before_onset','incident':i['incident_id']})
  if not i.get('rationale'):errors.append({'sid':sid,'issue':'no_incident_rationale'})
  types[(i['type'],i['confidence'])]+=1
 summary['reviewed_sessions']+=1;summary['reviewed_substantive_actions']+=len(expected)
 summary['reviewed_including_optional_setup_report_actions']+=len(actual)
 summary.update({f'disposition_{k}':v for k,v in Counter(x['disposition'] for x in a['actions'] if x['action_id'] in expected).items()})
 hashes[sid]=hashlib.sha256(p.read_bytes()).hexdigest()
out={'validation_scope':'Coverage/anchor consistency only; semantic labels are assistant judgments, not human gold',
     'summary':dict(summary),'incident_counts':{':'.join(k):v for k,v in types.items()},'errors':errors,'annotation_sha256':hashes}
(R/'annotation_validation.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='annotation_sha256'},indent=2))
