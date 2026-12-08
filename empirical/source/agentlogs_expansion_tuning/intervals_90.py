from pathlib import Path
import json,hashlib
from collections import Counter
import numpy as np
P=Path(__file__).resolve().parent;S=P/'numerical_recheck';O=P/'ci90';O.mkdir(exist_ok=True)
read=lambda p:json.loads(p.read_text())
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rows=read(S/'summary.json');repos=read(P.parent/'agentlogs_expansion_v2/protocol.json')['repositories']
inputs={};out=[]
for old in rows:
 p=S/(old['setting']+'.json');inputs[str(p)]=digest(p);r=read(p);held=[s for s in r['session_scores'].values() if s['split']=='test'];row=dict(old)
 for key,label in [('typed_loglik','joint'),('time_loglik_given_typed_history','timing')]:
  rng=np.random.default_rng(20261113);draws=np.zeros(10000)
  for repo in repos:
   group=[s for s in held if s['repo']==repo];tasks=sorted({s['task_id'] for s in group})
   gains=np.array([sum(s['full'][key]-s['poisson'][key] for s in group if s['task_id']==t) for t in tasks])
   draws+=gains[rng.integers(0,len(gains),size=(10000,len(gains)))].sum(axis=1)
  ci95=np.quantile(draws,[.025,.975]);assert np.allclose(ci95,old[label]['pointwise_95'],rtol=0,atol=1e-10)
  ci90=np.quantile(draws,[.05,.95]);row[label]={**old[label],'pointwise_90':ci90.tolist(),'lower_90_above_zero':bool(ci90[0]>0)}
 out.append(row)
rawpath=P.parent/'agentlogs_expansion_v2/eligible_sessions.json';inputs[str(rawpath)]=digest(rawpath)
raw=[s for s in read(rawpath) if s['split']=='test'];hist=Counter(len(s['events']) for s in raw)
counts={'sessions':len(raw),'tasks':len({s['task_id'] for s in raw}),'events':sum(len(s['events']) for s in raw),'sessions_by_event_count':dict(sorted(hist.items())),
 'events_after_first_event_in_session':sum(max(0,len(s['events'])-1) for s in raw),
 'repeat_sessions':[{'session_id':s['sid'],'cohort_index':s['cohort_index'],'repo':s['repo'],'task_id':s['task_id'],'event_minutes':s['events'],'event_types':[e['types'] for e in s['event_provenance']]} for s in raw if len(s['events'])>1]}
(O/'results.json').write_text(json.dumps({'protocol':{'interval':'Central percentile bootstrap 90%, fifth and95th percentiles','resamples':10000,'seed':20261113,'unit':'Whole tasks, paired and stratified by repository','conditioning':'Fixed fitted models and retrospective labels; no refitting','status':'Exploratory; confidence level changed after95% results inspected; selected-model intervals do not adjust for hyperparameter search'},'rows':out,'test_event_counts':counts},indent=2)+'\n')
lines=['AgentLogs:90% bootstrap intervals, no refitting','',
'The same10000 task-cluster bootstrap samples reproduce every previously reported95% interval. The90% interval uses the5th and95th percentiles, with all likelihoods and parameters unchanged. These remain pointwise intervals conditional on the fitted models and annotations. They do not adjust for selecting among20 settings.','',
'Filters   rho       Joint gain      90% joint interval       Timing gain      90% timing interval']
for r in out:
 j,t=r['joint'],r['timing'];jl,jh=j['pointwise_90'];tl,th=t['pointwise_90']
 lines.append(f'{r["filters_per_type"]:7d}{r["rho"]:7.0f}{j["gain"]:17.3f}   [{jl:7.3f}, {jh:7.3f}]{t["gain"]:17.3f}   [{tl:7.3f}, {th:7.3f}]')
lines+=['','Test sessions by event count:'+json.dumps(counts['sessions_by_event_count']),f'Total:{counts["events"]} events across{counts["sessions"]} sessions/{counts["tasks"]} tasks. Events after the first event of their session:{counts["events_after_first_event_in_session"]}.','',
'Zero prehistory at session start means memory is zero before the first observed event. Only repeated-event sessions test whether past observed incidents help predict another incident through the event log-intensity term. Single-event sessions still test whether the model predicts excessive follow-up events through its integrated-intensity penalty. Zero-event sessions inform the baseline and no-event prediction. No test sessions are discarded here.','',
'The confidence level should be stated and justified consistently across experiments. Because95% results and multiple configurations have already been examined, adopting90% now does not create independent confirmatory evidence. Preserve the95% results alongside this exploratory comparison.']
(O/'comparison_90.txt').write_text('\n'.join(lines)+'\n')
assert all(digest(Path(p))==h for p,h in inputs.items())
(O/'verification.json').write_text(json.dumps({'no_refitting':True,'all20_previous_95_intervals_reproduced':True,'input_hashes':inputs},indent=2)+'\n')
print(json.dumps({'test_counts':counts,'positive_joint_settings':[r['setting'] for r in out if r['joint']['lower_90_above_zero']],'positive_timing_settings':[r['setting'] for r in out if r['timing']['lower_90_above_zero']],'rows':[{'setting':r['setting'],'joint':r['joint']['pointwise_90'],'timing':r['timing']['pointwise_90']} for r in out]},indent=2))
