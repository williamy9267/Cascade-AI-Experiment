"""Audit evaluability of prespecified boundary windows; do not change the primary cohort."""
from pathlib import Path
from collections import Counter
import json
ROOT=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
cov=read(ROOT/'reviewed_coverage.json'); cov['sessions']+=read(ROOT/'neighbors_coverage.json')['sessions']; rows=[]
for r in cov['sessions']:
 if r['eligible']:continue
 rec=read(Path(r['sources']['reconstruction']));ann=read(Path(r['sources']['annotation']));bs=rec['decision_batches'];entries={b['entry_index']for b in bs}; bad=[set()for _ in bs];global_bad=[]
 allowed_local={'incomplete_action_labels','incomplete_claim_labels','ambiguous_substantive_proposal','unknown_linked_incident'}
 global_bad.extend(set(r['exclusion_reasons'])-allowed_local)
 def mark(entry,reason):
  ii=[k for k,b in enumerate(bs)if entry==b['entry_index']or entry in b.get('raw_entry_indices',[])]
  if len(ii)!=1:global_bad.append(reason+'_unmapped');return
  bad[ii[0]].add(reason)
 an={a['action_id']:a for a in ann['actions']};ids={i['incident_id']for i in ann['incidents']}
 for a in rec['actions']:
  if not(a['substantive']or a['proposal_entry_index']in entries):continue
  x=an.get(a['action_id'])
  if not x or not x.get('reviewed'):mark(a['proposal_entry_index'],'missing_action_review')
  elif x.get('disposition')in['uncertain','not_evaluable']:mark(a['proposal_entry_index'],'incomplete_action_label')
  if a.get('proposal_ambiguous'):mark(a['proposal_entry_index'],'ambiguous_action_proposal')
  if x and set(x.get('incident_ids',[]))-ids:mark(a['proposal_entry_index'],'unknown_incident_link')
 for c in ann['assistant_claims']:
  if not c.get('reviewed')or c.get('disposition')in['uncertain','not_evaluable']:mark(c['entry_index'],'incomplete_claim_label')
  if set(c.get('incident_ids',[]))-ids:mark(c['entry_index'],'unknown_incident_link')
 for a in ann['actions']:
  # Unknown links in irrelevant setup annotations cannot silently become trustworthy.
  if set(a.get('incident_ids',[]))-ids and a['action_id']not in {x['action_id']for x in rec['actions']if x['substantive']or x['proposal_entry_index']in entries}:global_bad.append('unknown_incident_link_unbatched')
 n=len(bs);first=list(range(min(20,n)));last=list(range(max(0,n-20),n))
 row={k:r[k]for k in['sid','repo','task_id','session_index','exclusion_reasons']}
 row.update(decisions=n,global_exclusions=sorted(set(global_bad)),first20_evaluable=bool(first)and not global_bad and not any(bad[k]for k in first),last20_evaluable=bool(last)and not global_bad and not any(bad[k]for k in last),first20_actual_size=len(first),last20_actual_size=len(last),first20_bad_entries=[{'entry':bs[k]['entry_index'],'reasons':sorted(bad[k])}for k in first if bad[k]],last20_bad_entries=[{'entry':bs[k]['entry_index'],'reasons':sorted(bad[k])}for k in last if bad[k]])
 rows.append(row)
summary={'old_excluded_sessions':len(rows),'fully_evaluable_first_up_to20':sum(r['first20_evaluable']for r in rows),'fully_evaluable_last_up_to20':sum(r['last20_evaluable']for r in rows),'both_windows_evaluable':sum(r['first20_evaluable']and r['last20_evaluable']for r in rows),'either_window_evaluable':sum(r['first20_evaluable']or r['last20_evaluable']for r in rows),'full20_first_window_evaluable':sum(r['first20_evaluable']and r['decisions']>=20 for r in rows),'full20_last_window_evaluable':sum(r['last20_evaluable']and r['decisions']>=20 for r in rows),'followups_with_evaluable_first_window':sum(r['session_index']>0 and r['first20_evaluable']for r in rows),'by_repository':{repo:{'excluded_sessions':sum(r['repo']==repo for r in rows),'evaluable_first':sum(r['repo']==repo and r['first20_evaluable']for r in rows),'evaluable_last':sum(r['repo']==repo and r['last20_evaluable']for r in rows)}for repo in sorted({r['repo']for r in rows})}}
(ROOT/'all_excluded_window_evaluability.json').write_text(json.dumps({'scope':'Descriptive coverage only. Existing whole-session primary eligibility remains unchanged. A window is evaluable only if every relevant recorded action and claim in that window has a complete unambiguous annotation; uncertain and not_evaluable dispositions invalidate the window. Prior contextual review may use evidence outside the window. Outcomes and treatment comparisons were not evaluated.','summary':summary,'sessions':rows},indent=2)+'\n')
print(json.dumps(summary,indent=2))
