"""Serialization helpers; call save ONLY after contextual review, never as a classifier."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent

def load(index):
    m=next(m for m in json.loads((ROOT/'neighbor_manifest.json').read_text()) if m['review_index']==index);m={**m,'id':m['sid']}
    o=json.loads((ROOT/'actions'/f"{m['id']}.json").read_text())
    raw=json.loads((ROOT/'raw'/f"{m['id']}.json").read_text())
    return m,o,raw

def save(index,reviewer,notes,incidents=None,action_overrides=None,claim_overrides=None):
    """Caller certifies all substantive actions, reports and assistant claims were inspected.
    incidents: list of dict(type, occurrence_entry_index, detection_entry_index,
    evidence_entry_indices, rationale, alternative_interpretation, confidence optional).
    Overrides keyed by action_id (preferred) or proposal entry; each dict needs
    disposition and rationale for any nonroutine/uncertain action. Claim overrides keyed by entry.
    Evidence timestamps are copied verbatim from the source. No label is inferred here.
    """
    m,o,raw=load(index);sid=m['id'];times={r['entry_index']:(r.get('data') or {}).get('created') for r in raw}
    incs=[]
    for j,inc in enumerate(incidents or [],1):
        i=dict(inc);i.setdefault('confidence','confirmed');i.setdefault('evidence_strength','high')
        i['incident_id']=f"{sid}:{i['type']}:{i['occurrence_entry_index']}:{j}"
        i.setdefault('root_incident_id',i['incident_id']);i.setdefault('recurrence','new_root')
        i['occurrence_time']=times.get(i['occurrence_entry_index']);i['detection_time']=times.get(i.get('detection_entry_index'))
        incs.append(i)
    ao=action_overrides or {};co=claim_overrides or {};actions=[]
    for a in o['actions']:
        entry=a['proposal_entry_index'];linked=[i for i in incs if i['occurrence_entry_index']==entry and i['type']=='action']
        override=ao.get(a['action_id'],ao.get(entry,{}))
        actions.append({'action_id':a['action_id'],'entry_index':entry,'reviewed':True,
            'disposition':'strict_action_incident' if linked else 'expected_success',
            'incident_ids':[i['incident_id'] for i in linked],**override})
    claims=[]
    for a in o['assistant_claims']:
        entry=a['entry_index'];linked=[i for i in incs if i['occurrence_entry_index']==entry and i['type']=='state']
        claims.append({'entry_index':entry,'reviewed':True,'disposition':'strict_state_incident' if linked else 'expected_success',
                       'incident_ids':[i['incident_id'] for i in linked],**co.get(entry,{})})
    output={'session_id':sid,'codebook_version':'1.0','reviewer':reviewer,'review_complete':True,'assistant_claims_reviewed':True,
       'reviewed_assistant_entry_indices':[x['entry_index'] for x in claims],'actions':actions,'assistant_claims':claims,
       'incidents':incs,'session_notes':notes+' Contextual assistant annotations, not human gold labels; reviewed non-events mean no qualifying strict incident, not guaranteed task correctness.'}
    (ROOT/'annotations'/f'{sid}.json').write_text(json.dumps(output,indent=2,ensure_ascii=False)+'\n')
    print(index,sid,'incidents',len(incs))
