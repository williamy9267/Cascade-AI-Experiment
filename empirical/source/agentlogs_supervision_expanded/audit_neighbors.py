"""Reuse frozen contextual annotations on an entry-order decision clock.
No new semantic labels, no treatment-based filtering, and no outcome comparisons.
"""
from pathlib import Path
from collections import Counter,defaultdict
import json,hashlib,re
ROOT=Path(__file__).resolve().parent; OUT=ROOT.parent
COHORTS=['agentlogs_supervision_expanded']
manifest=json.loads((ROOT/'neighbor_manifest.json').read_text())
expected={x['sid'] for x in manifest if x['requires_review']}
actual={p.stem for p in (ROOT/'annotations').glob('*.json')}
assert actual==expected, ('Review incomplete or unexpected',len(actual),len(expected),sorted(expected-actual))
def read(p):return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
old={x['sid']:x for x in read(OUT/'agentlogs_larger_test/eligible_sessions.json')}
coverage=[];seqs={};seen=set()
for cohort in COHORTS:
 root=OUT/cohort
 for ap in sorted((root/'annotations').glob('*.json')):
  sid=ap.stem; assert sid not in seen;seen.add(sid)
  rp=root/'actions'/ap.name; rawp=root/'raw'/ap.name
  ann=read(ap);rec=read(rp);raw=read(rawp); meta=rec['metadata']; batches=rec['decision_batches']; reasons=[];flags=[]
  def flag(cond,msg):
   if cond:reasons.append(msg)
  flag(ann.get('session_id')!=sid or rec.get('session_id')!=sid,'session_id_mismatch')
  flag(not ann.get('review_complete') or not ann.get('assistant_claims_reviewed'),'review_incomplete')
  inds=[r['entry_index'] for r in raw];iset=set(inds)
  flag(len(inds)!=len(iset) or not inds or min(inds)!=0 or max(inds)+1!=len(inds),'raw_entries_not_contiguous_unique_from_zero')
  flag(rec.get('raw_row_count')!=len(raw),'raw_reconstruction_count_mismatch')
  entries=[b['entry_index'] for b in batches]; flag(not batches,'no_decisions')
  flag(entries!=sorted(set(entries)),'decision_entry_order_ambiguous')
  flag(any(e not in iset for b in batches for e in set([b['entry_index']]+b.get('raw_entry_indices',[]))),'decision_anchor_not_in_raw')
  known={a['action_id']:a for a in rec['actions']}; annotations={a['action_id']:a for a in ann['actions']}
  flag(len(annotations)!=len(ann['actions']),'duplicate_action_annotations')
  substantive={a['action_id'] for a in rec['actions'] if a['substantive']}
  relevant={a['action_id'] for a in rec['actions'] if a['substantive'] or a['proposal_entry_index'] in entries}
  flag(not substantive,'no_substantive_actions')
  flag(bool(relevant-set(annotations)),'action_annotation_coverage_missing')
  flag(bool(set(annotations)-set(known)),'unknown_action_annotation')
  flag(any(not annotations[a].get('reviewed') for a in relevant&set(annotations)),'action_not_reviewed')
  flag(any(annotations[a].get('disposition') in ['uncertain','not_evaluable'] for a in relevant&set(annotations)),'incomplete_action_labels')
  flag(any(a.get('proposal_ambiguous') for a in rec['actions'] if a['substantive']),'ambiguous_substantive_proposal')
  requiredclaims={c['entry_index'] for c in rec['assistant_claims']}; reviewedclaims=set(ann.get('reviewed_assistant_entry_indices',[])); claims=ann.get('assistant_claims',[])
  flag(bool(requiredclaims-reviewedclaims),'claim_annotation_coverage_missing')
  flag(any(c.get('entry_index') not in iset for c in claims),'claim_anchor_not_in_raw')
  flag(any(not c.get('reviewed') for c in claims),'claim_not_reviewed')
  flag(any(c.get('disposition') in ['uncertain','not_evaluable'] for c in claims),'incomplete_claim_labels')
  event=(meta.get('event') or {}).get('type') or ''; name=meta.get('name') or ''
  reviewonly=event.lower() in {'review-request','review_request','code_review_request'} or bool(re.match(r'(?i)^\s*(reviewing (a )?pull request|code review\s*$)',name))
  flag(reviewonly,'review_only_session')
  if rec.get('timestamp_reversals'):flags.append('timestamp_reversal_retained_on_entry_order_clock')
  if any(not b.get('time') for b in batches):flags.append('missing_decision_timestamp_retained_on_entry_order_clock')
  y=[0]*len(batches); a=y.copy();s=y.copy();provenance=[]
  allids=[x['incident_id'] for x in ann['incidents']]
  flag(len(allids)!=len(set(allids)),'duplicate_incident_ids')
  flag(any(set(x.get('incident_ids',[]))-set(allids) for x in ann['actions']+claims),'unknown_linked_incident')
  incidents=[i for i in ann['incidents'] if i.get('confidence')=='confirmed' and i.get('type') in ['action','state']]
  for inc in incidents:
   entry=inc['occurrence_entry_index']; matches=[k for k,b in enumerate(batches) if entry==b['entry_index'] or entry in b.get('raw_entry_indices',[])]
   flag(len(matches)!=1,'incident_decision_mapping_not_unique')
   anchors=[entry,inc.get('detection_entry_index')]+inc.get('evidence_entry_indices',[])
   flag(any(e not in iset for e in anchors if e is not None),'incident_anchor_not_in_raw')
   flag(not inc.get('rationale'),'incident_rationale_missing')
   if len(matches)==1:
    k=matches[0];y[k]=1
    if inc['type']=='action':a[k]=1
    else:s[k]=1
    provenance.append({'batch_position':k,'batch_entry':batches[k]['entry_index'],'occurrence_entry':entry,'incident_id':inc['incident_id'],'type':inc['type']})
  if any(x and z for x,z in zip(a,s)):flags.append('dual_type_decision_counted_once_in_combined_endpoint')
  if len({b.get('time') for b in batches})<len(batches):flags.append('tied_decision_timestamps_retained_on_entry_order_clock')
  repo=((meta.get('pull_request_artifact') or {}).get('repository') or (meta.get('workflow_run') or {}).get('repository') or {}).get('full_name') or meta.get('repo')
  record={'sid':sid,'cohort':cohort,'repo':repo,'task_id':meta['task']['id'],'session_index':meta.get('session_index'), 'model':meta.get('model'),'start':meta.get('created_at'),'end':meta.get('completed_at'), 'cohort_index':meta.get('cohort_index'),'event_type':event,'previous_history_eligible':sid in old,'eligible':not reasons,'exclusion_reasons':sorted(set(reasons)),'flags':flags,'decision_count':len(batches),'substantive_actions':len(substantive),'sources':{k:str(p) for k,p in [('annotation',ap),('reconstruction',rp),('raw',rawp)]},'source_sha256':{k:digest(p) for k,p in [('annotation',ap),('reconstruction',rp),('raw',rawp)]}}
  coverage.append(record)
  if not reasons:
   seqs[sid]={**record,'metadata':meta,'y':y,'a':a,'s':s,'batch_entries':entries,'times':[b.get('time') for b in batches],'event_provenance':provenance}
   if sid in old:
    assert len(old[sid]['decision_times'])==len(y),(sid,'old decision count mismatch')
    assert len(old[sid]['events'])==sum(y),(sid,'old event count mismatch')
    for p in old[sid]['event_provenance']:
     matches=[k for k,b in enumerate(batches) if p['entry']==b['entry_index'] or p['entry'] in b.get('raw_entry_indices',[])];assert len(matches)==1
     k=matches[0];assert a[k]==int('action' in p['types']) and s[k]==int('state'in p['types'])
summary={'annotated_sessions':len(coverage),'eligible_sessions':len(seqs),'eligible_tasks':len({s['task_id'] for s in seqs.values()}),'eligible_followup_sessions':sum(s['session_index']>0 for s in seqs.values()),'eligible_decisions':sum(len(s['y']) for s in seqs.values()),'old_history_sessions_retained':len(set(seqs)&set(old)),'additional_sessions':len(set(seqs)-set(old)),'old_history_sessions_excluded':[r for r in coverage if r['previous_history_eligible'] and not r['eligible']],'exclusion_counts_overlapping':dict(Counter(x for r in coverage for x in r['exclusion_reasons'])),'by_repository':{repo:{'annotated':sum(r['repo']==repo for r in coverage),'eligible':sum(r['repo']==repo and r['eligible'] for r in coverage),'followups':sum(r['repo']==repo and r['eligible'] and r['session_index']>0 for r in coverage)} for repo in sorted({r['repo'] for r in coverage})}}
dump(ROOT/'neighbors_coverage.json',{'protocol':'All previously annotated sessions, retaining frozen strict labels; require complete contextual review and unique entry-order mapping. Exclude whole sessions for uncertain or not_evaluable relevant actions/claims, consistent with original audits. Timestamp irregularities, train/test purges, and simultaneous action/state batches alone do not exclude a decision-time supervision record. These are assistant-reviewed provisional annotations, not human gold. This script checks annotation consistency and coverage; it does not independently adjudicate semantic labels.','summary':summary,'sessions':coverage})
dump(ROOT/'decision_sequences_neighbors.json',seqs)
print(json.dumps(summary,indent=2))
