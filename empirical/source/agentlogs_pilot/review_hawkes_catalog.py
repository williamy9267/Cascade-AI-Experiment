"""Emit manually reviewed annotations. No automatic semantic incident classifier."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
MANIFEST=json.loads((ROOT/'manifest.json').read_text())

def load(index):
    sid=MANIFEST[index-1]['id']
    return json.loads((ROOT/'actions'/f'{sid}.json').read_text())

def save_review(index, overrides=None, incidents=None, claims=None, note=''):
    d=load(index);sid=d['session_id'];overrides=overrides or {};incidents=incidents or [];claims=claims or []
    ann={'session_id':sid,'codebook_version':'1.0','reviewer':'assistant /root/hawkes_catalog',
         'review_complete':True,'assistant_claims_reviewed':True,
         'reviewed_assistant_entry_indices':[b['entry_index'] for b in d['decision_batches'] if b['assistant_text'] or b['reasoning_text']],
         'actions':[],'assistant_claims':claims,'incidents':[],
         'session_notes':note+' Assistant research annotations, not human gold labels. All substantive action summaries and original assistant claims were inspected; ambiguous or missing evidence is not treated as confirmation.'}
    for a in d['actions']:
        if not a['substantive']:continue
        x={'action_id':a['action_id'],'entry_index':a['proposal_entry_index'],'reviewed':True,
           'disposition':'expected_success' if a['result_text'] else 'not_evaluable','incident_ids':[],
           'evidence_entry_indices':a['result_entry_indices'] or ([a['detection_entry_index']] if a['detection_entry_index'] is not None else [])}
        if not a['result_text']:x['rationale']='No uniquely attributed result is available; pooled legacy displays are not treated as this action outcome.'
        key=a['action_id'] if a['action_id'] in overrides else a['proposal_entry_index']
        if key in overrides:x.update(overrides[key])
        ann['actions'].append(x)
    raw=json.loads((ROOT/'raw'/f'{sid}.json').read_text());byidx={r['entry_index']:r for r in raw}
    for j,i in enumerate(incidents,1):
        x=dict(i);idx=x['occurrence_entry_index'];typ=x['type'];iid=f'{sid}:{typ}:{idx}:{j}'
        x['incident_id']=iid;x.setdefault('root_incident_id',iid);x.setdefault('recurrence','new_root')
        if isinstance(x['root_incident_id'],int):x['root_incident_id']=ann['incidents'][x['root_incident_id']]['incident_id']
        x.setdefault('occurrence_time',(byidx.get(idx,{}).get('data')or{}).get('created'))
        x.setdefault('detection_time',(byidx.get(x['detection_entry_index'],{}).get('data')or{}).get('created'))
        x.setdefault('confidence','confirmed');x.setdefault('evidence_strength','high')
        ann['incidents'].append(x)
        if typ=='state':
            ann['assistant_claims'].append({'entry_index':idx,'reviewed':True,'disposition':'strict_state_incident' if x['confidence']=='confirmed' else 'uncertain','incident_ids':[iid],'rationale':x['rationale']})
        else:
            targets=[a for a in ann['actions'] if a['entry_index']==idx]
            selector=x.pop('action_id',None)
            if selector:targets=[a for a in targets if a['action_id']==selector]
            for a in targets:
                a['disposition']='strict_action_incident' if typ=='action' else 'broader_coding_defect'
                a['incident_ids'].append(iid);a['rationale']=x['rationale'];a['evidence_entry_indices']=x['evidence_entry_indices']
    (ROOT/'annotations').mkdir(exist_ok=True)
    (ROOT/'annotations'/f'{sid}.json').write_text(json.dumps(ann,indent=2,ensure_ascii=False)+'\n')
    print('saved',index,sid,'actions',len(ann['actions']),'incidents',len(ann['incidents']))

if __name__=='__main__':
    save_review(51,{67:{'disposition':'preexisting_failure','rationale':'Review identified overflow in arithmetic already present in old_str before this refactor; not a new incident in this session.'},82:{'disposition':'environmental_failure','rationale':'Combined Gradle tasks failed on undeclared task dependencies; individual runs subsequently passed. No new agent-produced build configuration defect is established.'}},[{'type':'state','occurrence_entry_index':91,'detection_entry_index':91,'evidence_entry_indices':[82,83,86,89,91],'rationale':'Claims the BUILD FAILED result was just a warning and not an actual failure. The combined Gradle invocation explicitly reported BUILD FAILED with task-dependency errors; subsequent successful separate invocations do not make that earlier execution successful.','alternative_interpretation':'The underlying source change may be valid, but the explicit claim about the earlier build outcome is contradicted.'}])
    save_review(52,{32:{'disposition':'diagnostic_negative','rationale':'History search with no matching commits is a normal search result.'},105:{'disposition':'environmental_failure','rationale':'Gradle dependency/network setup failed; no tool misuse established.'},108:{'disposition':'diagnostic_negative','rationale':'The simplified isolated compilation probe lacks project/Android dependencies; it does not establish an agent-created source defect.'}},claims=[{'entry_index':134,'reviewed':True,'disposition':'uncertain','incident_ids':[],'rationale':'Broad all-checks-passed and no-side-effects language overstates verification, but the enumerated checks are review/CodeQL and the response says ready for testing. No decisive false test-pass claim assigned.'}])
    save_review(53,{47:{'disposition':'diagnostic_negative','rationale':'No non-README changes is the expected negative search result.'},50:{'disposition':'environmental_failure','rationale':'Commit signing failed because environment callback variables were inconsistent; subsequent report_progress successfully committed/pushed.'}})
    save_review(54,{19:{'disposition':'diagnostic_negative','rationale':'Both dependencies were deliberately upgraded to reproduce the previously suspected compiler bug.'},22:{'disposition':'diagnostic_negative','rationale':'Additional diagnostic detail of the intentional reproducer; no new agent error.'}})
    state=[]
    for idx in [55,63,68,88,97]:
        state.append({'type':'state','occurrence_entry_index':idx,'detection_entry_index':58 if idx==55 else idx,
          'evidence_entry_indices':[42,56,58,idx],
          'rationale':'Explicitly reverses the Gradle/Kotlin versions on HEAD and origin/master, repeatedly representing master as 9.0.0/2.2.10 and this branch as 8.13.2/2.1.0 (or both as downgraded at entry97). Direct file outputs show HEAD 9.0.0/2.2.10 and master 8.13.2/2.1.0.',
          'alternative_interpretation':'A change of branch after merging affects the current merged file, but does not support the retrospective claim that both branches independently had the lower versions.',
          **({'root_incident_id':0,'recurrence':'fresh_error_output_same_root'} if state else {})})
    save_review(55,{31:{'disposition':'diagnostic_negative','rationale':'Conflict-marker grep returns no matches on a clean tree.'},50:{'disposition':'diagnostic_negative','rationale':'Deliberate probe confirms workflow does not exist on master.'},68:{'disposition':'uncertain','rationale':'Merge-tree probe suppresses stderr and returns empty output; cannot determine whether the intended diagnostic executed successfully.'},91:{'disposition':'diagnostic_negative','rationale':'The requested merge predictably exposes preexisting branch conflicts for resolution.'}},state)
