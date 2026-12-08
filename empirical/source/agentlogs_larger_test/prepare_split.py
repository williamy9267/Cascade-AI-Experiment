from pathlib import Path
from datetime import datetime
import json,hashlib,math
from collections import defaultdict,Counter
import duckdb
P=Path(__file__).resolve().parent;W=P.parent.parent;S=P.parent/'agentlogs_expansion_v2'
read=lambda p:json.loads(p.read_text())
def dump(n,o):(P/n).write_text(json.dumps(o,indent=2)+'\n')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dt(t):return datetime.fromisoformat(str(t).replace('Z','+00:00'))
protocol={'status':'Exploratory repartition of already reviewed data; split rule fixed before new fits, no split search',
 'test_fraction_of_tasks':0.4,'source':'Same163eligible sessions from expanded cohort; no label changes, additions or selection based on event count',
 'split':'Within repository, order tasks by earliest retained-session start then task ID. Last ceil(40%) tasks are test. Every known session of a training task must finish strictly before the earliest retained test start; otherwise purge the whole training task.',
 'models':'Five independent repository fits, two error types, four filters with timescales0.8,1.6,2.4,3.2minutes; signed direct Q and rectified total memory; matched covariate Poisson baseline',
 'rho_settings':[10,30],'selection':'Report both fixed settings; no further configuration or split selection based on results',
 'evaluation':'Refit all coefficients from scratch on new training data. Report90% and95% paired task-bootstrap intervals, conditional on fitted models and labels.',
 'limitations':'More testing uses less training; not fresh independent validation of prior hyperparameter selection. Previously training sessions are evaluated only after removing them and their entire tasks from refitting.'}
pp=P/'protocol.json'
if pp.exists():assert read(pp)==protocol
else:dump('protocol.json',protocol)
for p,h in read(S/'verification.json')['input_hashes'].items():assert digest(W/p)==h,p
raw=read(S/'eligible_sessions.json');repos=read(S/'protocol.json')['repositories'];tasks={s['task_id'] for s in raw}
con=duckdb.connect();bounds=defaultdict(list)
for task,start,end in con.read_parquet(str(P.parent/'agentlogs_pilot/metadata/*.parquet')).project('task.id,created_at,completed_at').fetchall():
 if task in tasks:bounds[task].append((start,end))
splits={};eligible=[];purged=[]
for repo in repos:
 group=[s for s in raw if s['repo']==repo];by=defaultdict(list)
 for s in group:by[s['task_id']].append(s)
 order=sorted(by,key=lambda t:(min(dt(s['start']) for s in by[t]),t));nt=math.ceil(.4*len(order));test=set(order[-nt:])
 cutoff=min(dt(s['start']) for s in group if s['task_id'] in test)
 train={t for t in order[:-nt] if bounds[t] and all(end and dt(end)<cutoff for _,end in bounds[t])}
 purge=set(order)-test-train
 splits[repo]={'cutoff':cutoff.isoformat(),'train_tasks':sorted(train),'test_tasks':sorted(test),'purged_tasks':sorted(purge)}
 for s in group:
  row={**s,'previous_split':s['split'],'split':'test' if s['task_id'] in test else 'train'}
  if s['task_id'] in purge:purged.append({**row,'split':'purged'});continue
  assert dt(s['start'])>=cutoff if row['split']=='test' else dt(s['end'])<cutoff
  eligible.append(row)
 assert train and test
assert not {s['task_id'] for s in eligible if s['split']=='test'}&{s['task_id'] for s in eligible if s['split']=='train'}
def counts(ss):
 return {'sessions':len(ss),'tasks':len({s['task_id'] for s in ss}),'events':sum(len(s['events']) for s in ss),
 'action_events':sum(set(e['types'])=={'action'} for s in ss for e in s['event_provenance']),
 'state_events':sum(set(e['types'])=={'state'} for s in ss for e in s['event_provenance']),
 'repeated_event_sessions':sum(len(s['events'])>1 for s in ss),
 'events_after_first':sum(max(0,len(s['events'])-1) for s in ss),'sessions_by_event_count':dict(sorted(Counter(len(s['events']) for s in ss).items())),
 'observation_minutes':sum(s['T'] for s in ss)}
audit={'original_sessions':len(raw),'train':counts([s for s in eligible if s['split']=='train']),'test':counts([s for s in eligible if s['split']=='test']),
 'purged':counts(purged),'by_repository':{repo:{k:counts([s for s in eligible if s['repo']==repo and s['split']==k]) for k in ['train','test']} for repo in repos},
 'previous_test_sessions_retained_in_test':sum(s['split']=='test' and s['previous_split']=='test' for s in eligible),
 'previous_train_sessions_moved_to_test':sum(s['split']=='test' and s['previous_split']=='train' for s in eligible)}
dump('splits.json',splits);dump('eligible_sessions.json',eligible);dump('purged_sessions.json',purged);dump('split_audit.json',audit)
paths=[P/'prepare_split.py',P/'protocol.json',P/'splits.json',P/'eligible_sessions.json',P/'split_audit.json',P/'purged_sessions.json',S/'eligible_sessions.json',S/'labels_frozen.json',S/'verification.json',*sorted((P.parent/'agentlogs_pilot/metadata').glob('*.parquet'))]
dump('input_hashes.json',{str(p.relative_to(W)):digest(p) for p in paths})
print(json.dumps(audit,indent=2))
