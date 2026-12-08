from pathlib import Path
import json,collections,numpy as np
R=Path(__file__).resolve().parent;O=R.parent
e={x['sid']:x for x in json.loads((O/'agentlogs_larger_test/eligible_sessions.json').read_text())}
metas={x['id']:x for x in json.loads((R/'local_metadata.json').read_text())};treat=json.loads((R/'treatment_annotations.json').read_text())
rows=[];seqs={}
for sid,x in e.items():
 ts=np.array(x['decision_times']);y=np.zeros(len(ts),int);a=y.copy();s=y.copy()
 assert np.all(np.diff(ts)>=0)
 obj=json.loads(next(O.glob('agentlogs_*/actions/'+sid+'.json')).read_text());batches=obj['decision_batches'];assert len(batches)==len(ts),(sid,len(batches),len(ts))
 for t,pr in zip(x['events'],x['event_provenance']):
  ii=[k for k,b in enumerate(batches) if pr['entry']==b['entry_index'] or pr['entry'] in b.get('raw_entry_indices',[])];assert len(ii)==1,(sid,pr,ii)
  assert abs(ts[ii[0]]-t)<1e-7
  y[ii[0]]=1;a[ii[0]]=int('action' in pr['types']);s[ii[0]]=int('state' in pr['types'])
 seqs[sid]={'y':y.tolist(),'a':a.tolist(),'s':s.tolist(),'times':ts.tolist()}
for tx in treat:
 x=e[tx['sid']];sq=seqs[x['sid']];y=np.array(sq['y']);a=np.array(sq['a']);s=np.array(sq['s']);t=tx['primary_treatment'];model=x['model']or''
 row={k:tx[k] for k in ['review_index','sid','repo','task','session_index','category','primary_treatment']}
 row.update(model=model,model_family='gpt' if 'gpt' in model or 'codex' in model else 'claude' if 'claude' in model else 'unknown',n20=min(20,len(y)),y20=int(y[:20].sum()),a20=int(a[:20].sum()),s20=int(s[:20].sum()),nall=len(y),yall=int(y.sum()),aall=int(a.sum()),sall=int(s.sum()),minutes=x['T'])
 prev=next((z for z in e.values() if z['task_id']==x['task_id'] and metas[z['sid']]['session_index']==tx['session_index']-1),None)
 if prev:
  from datetime import datetime
  if datetime.fromisoformat(prev['end'])<=datetime.fromisoformat(x['start']):
   py=np.array(seqs[prev['sid']]['y']);row.update(prev_sid=prev['sid'],prev_n20=min(20,len(py)),prev_y20=int(py[-20:].sum()),prev_model=prev['model'])
 rows.append(row)
(R/'analysis_rows.json').write_text(json.dumps(rows,indent=2));(R/'decision_sequences.json').write_text(json.dumps(seqs,indent=2))
for code in ['C','V','O','M','U']:
 rr=[r for r in rows if r['category']==code];print(code,'sessions',len(rr),'tasks',len({x['task'] for x in rr}),'first20',sum(x['y20'] for x in rr),sum(x['n20'] for x in rr),'all',sum(x['yall'] for x in rr),sum(x['nall'] for x in rr),'pairs',sum('prev_sid'in x for x in rr))
for repo in sorted({r['repo'] for r in rows}):
 print(repo,[(t, len(rr:=[r for r in rows if r['repo']==repo and r['primary_treatment']==t]),sum(x['y20'] for x in rr),sum(x['n20'] for x in rr)) for t in [0,1]])
