"""Secondary prespecified window-complete comparison, preserving every original label."""
from pathlib import Path
from datetime import datetime
import json
R=Path(__file__).resolve().parent;W=R/'window_complete';W.mkdir(exist_ok=True)
read=lambda p:json.loads(p.read_text())
s=read(R/'decision_sequences_reviewed.json');s.update(read(R/'decision_sequences_neighbors.json'))
windows={sid:{'first':True,'last':True} for sid in s}
cov=read(R/'reviewed_coverage.json')['sessions']+read(R/'neighbors_coverage.json')['sessions'];cov={x['sid']:x for x in cov}
for w in read(R/'all_excluded_window_evaluability.json')['sessions']:
 if not(w['first20_evaluable'] or w['last20_evaluable']):continue
 x=cov[w['sid']];rec=read(Path(x['sources']['reconstruction']));ann=read(Path(x['sources']['annotation']));bs=rec['decision_batches'];y=[0]*len(bs);a=y.copy();b=y.copy()
 for inc in ann['incidents']:
  if inc['confidence']!='confirmed' or inc['type'] not in ['action','state']:continue
  ix=[k for k,z in enumerate(bs) if inc['occurrence_entry_index']==z['entry_index'] or inc['occurrence_entry_index'] in z.get('raw_entry_indices',[])];assert len(ix)==1
  k=ix[0];y[k]=1
  if inc['type']=='action':a[k]=1
  else:b[k]=1
 s[x['sid']]={**x,'y':y,'a':a,'s':b};windows[x['sid']]={'first':w['first20_evaluable'],'last':w['last20_evaluable']}
t=read(R/'treatment_annotations_reviewed.json')+read(R/'treatment_annotations_neighbors.json');lookup={(x['task_id'],x['session_index']):x for x in s.values()}
def dt(z):return datetime.fromisoformat(z.replace('Z','+00:00')).replace(tzinfo=None)
rows=[]
for tx in t:
 sid=tx['sid']
 if sid not in s or not windows[sid]['first']:continue
 x=s[sid];y=x['y'];a=x['a'];b=x['s'];model=x['model']or''
 r={k:tx[k] for k in ['sid','repo','session_index','category','primary_treatment']}
 r.update(task=x['task_id'],model=model,model_family='gpt' if 'gpt'in model or 'codex'in model else 'claude' if 'claude'in model else 'unknown',n20=min(20,len(y)),y20=sum(y[:20]),a20=sum(a[:20]),s20=sum(b[:20]),cohort=x['cohort'],whole_session_eligible=x['eligible'])
 prev=lookup.get((x['task_id'],x['session_index']-1))
 if prev and windows[prev['sid']]['last'] and prev['end'] and x['start'] and dt(prev['end'])<=dt(x['start']):
  py=prev['y'];r.update(prev_sid=prev['sid'],prev_n20=min(20,len(py)),prev_y20=sum(py[-20:]),prev_model=prev['model'])
 rows.append(r)
(W/'analysis_rows.json').write_text(json.dumps(rows,indent=2));(W/'coverage.json').write_text(json.dumps({'sessions_with_at_least_one_evaluable_boundary_window':len(s),'eligible_followup_first_windows':len(rows),'paired_windows':sum('prev_sid'in x for x in rows),'scope':'Secondary window-complete analysis; all uncertainty within an included window excluded. Full-session rates undefined for partially evaluable sessions.'},indent=2))
source=(R/'analyze.py').read_text();prefix=source.split('result={')[0]
end="result={'study':'Secondary window-complete feedback association','first20':compare(primary,'y20','n20'),'paired_consecutive_sessions':paired(primary)}\n(R/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result,indent=2))\n"
(W/'analyze.py').write_text(prefix+end)
print('Window-complete followups',len(rows),'pairs',sum('prev_sid'in x for x in rows))
