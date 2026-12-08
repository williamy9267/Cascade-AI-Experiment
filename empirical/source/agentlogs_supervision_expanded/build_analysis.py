from pathlib import Path
from datetime import datetime
import json
R=Path(__file__).resolve().parent
s=json.loads((R/'decision_sequences_reviewed.json').read_text())
if (R/'decision_sequences_neighbors.json').exists():s.update(json.loads((R/'decision_sequences_neighbors.json').read_text()))
t=json.loads((R/'treatment_annotations_reviewed.json').read_text())
if (R/'treatment_annotations_neighbors.json').exists():t.extend(json.loads((R/'treatment_annotations_neighbors.json').read_text()))
assert len({x['sid'] for x in t})==len(t)
lookup={(x['task_id'],x['session_index']):x for x in s.values()};rows=[];ex=[]
def dt(z):return datetime.fromisoformat(z.replace('Z','+00:00')).replace(tzinfo=None)
for tx in t:
 if tx['sid'] not in s:continue
 x=s[tx['sid']];model=x['model'] or ''; y=x['y'];a=x['a'];b=x['s']
 if not y:continue
 r={k:tx[k] for k in ['sid','repo','session_index','category','primary_treatment']}
 r.update(review_index=tx.get('review_index'),task=x['task_id'],model=model,model_family='gpt' if 'gpt' in model or 'codex' in model else 'claude' if 'claude' in model else 'unknown',n20=min(20,len(y)),y20=sum(y[:20]),a20=sum(a[:20]),s20=sum(b[:20]),nall=len(y),yall=sum(y),aall=sum(a),sall=sum(b),cohort=x['cohort'])
 prev=lookup.get((x['task_id'],x['session_index']-1))
 if prev:
  if prev['end'] and x['start'] and dt(prev['end'])<=dt(x['start']):
   py=prev['y'];r.update(prev_sid=prev['sid'],prev_n20=min(20,len(py)),prev_y20=sum(py[-20:]),prev_model=prev['model'])
  else:ex.append({'sid':x['sid'],'prev_sid':prev['sid'],'reason':'nonsequential_metadata_window'})
 rows.append(r)
(R/'analysis_rows.json').write_text(json.dumps(rows,indent=2));(R/'pair_window_exclusions.json').write_text(json.dumps(ex,indent=2))
print('Eligible sessions',len(s),'followups',len(rows),'paired',sum('prev_sid'in x for x in rows))
for c in ['C','V','O','M','B','U']:
 rr=[x for x in rows if x['category']==c];print(c,len(rr),'paired',sum('prev_sid'in x for x in rr))
