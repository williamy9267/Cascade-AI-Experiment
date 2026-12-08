"""Outcome-blind expansion, preserving the strict incident definition."""
from pathlib import Path
import importlib.util,json,random,hashlib,collections,duckdb
ROOT=Path(__file__).resolve().parent;OUT=ROOT.parent;PILOT=OUT/'agentlogs_pilot'
spec=importlib.util.spec_from_file_location('reconstruction',PILOT/'reconstruct.py');rec=importlib.util.module_from_spec(spec);spec.loader.exec_module(rec)
from datetime import datetime
SEED=20261113
def dt(t):return datetime.fromisoformat(t.replace('Z','+00:00'))
for sub in ['raw','actions','annotations','review_packets']:(ROOT/sub).mkdir(exist_ok=True)
def dump(n,x): (ROOT/n).write_text(json.dumps(x,indent=2,ensure_ascii=False,default=str)+'\n')
c=duckdb.connect();c.read_parquet(str(PILOT/'metadata/*.parquet')).create_view('m')
frame=json.loads((PILOT/'frame_exclusions.json').read_text());prior=json.loads((PILOT/'manifest.json').read_text());used={m['id'] for m in prior}
ids=[(r['session_id'],) for r in frame['records'] if r['eligible']]
c.execute('create temp table e(id varchar)');c.executemany('insert into e values (?)',ids)
metas={sid:json.loads(s) for sid,s in c.execute('select id,to_json(m) from m join e using(id)').fetchall()}
byrepo=collections.defaultdict(list)
for sid,m in metas.items():
 repo=((m.get('pull_request_artifact') or {}).get('repository') or {}).get('full_name') or ((m.get('workflow_run') or {}).get('repository') or {}).get('full_name')
 m.update(repo=repo,task_id=m['task']['id'],event_type=(m.get('event') or {}).get('type'))
 byrepo[repo].append(sid)
repos=sorted(byrepo,key=lambda r:(-len(byrepo[r]),r))[:5]
rng=random.Random(SEED);selected=[]
for repo in repos:selected.extend(rng.sample(sorted(set(byrepo[repo])-used),20))
manifest=[]
for i,sid in enumerate(selected,101):
 m=metas[sid];m['cohort_index']=i
 manifest.append({k:m.get(k) for k in ['cohort_index','id','repo','task_id','model','state','event_type','name','created_at','completed_at']})
dump('new_manifest.json',manifest);dump('combined_manifest.json',prior+manifest)
dump('protocol.json',{'date':'2026-11-13','status':'Fixed before new incident review and any expanded-model results',
 'endpoint':'Existing strict state/action error-bearing decisions, all fresh repeated errors included; no endpoint broadening.',
 'sample':'100 new sessions, 20 each from five largest eligible first-shard repository samples; uniformly without replacement excluding pilot IDs.',
 'repositories':repos,'seed':SEED,'existing_pilot':100,'new_sessions':100,'scope':'First-shard convenience frame, within-repository prediction; not an unseen-repository generalization claim.',
 'review':'Contextual assistant review of actions and factual claims; uncertain/missing evidence remains unevaluable. No keyword rule substitutes for semantic labels; not human gold.',
 'model':'lambda=exp(c theta)+[sum Q_q Z_q]+; 3 unit-jump filters with scales .5,1,1.5 minutes; fixed direct Q ridge100 and baseline ridge1.',
 'splits':'Within each repository, sort sampled tasks by earliest metadata start. Last 30% (rounded up) are test tasks. Cutoff is first test task start. Train tasks must end before cutoff; purge straddling train tasks. Freeze before labels. Same task never crosses train/test; each repository fitted independently.',
 'evaluation':'Retain zero-event sessions. Same timestamp/label audit as previous cohort. Report every repository including no improvement, sparse estimates or baseline-only fallback. Task-cluster conditional bootstrap stratified within repository.',
 'supervision':'Not fitted in this expansion; future association analysis may allow either direction. No causal-benefit claim.',
 'old_results':'Original labels, estimates and report remain unchanged.'})
# Freeze task-wise time splits before inspecting new outcomes.
splits={};taskassign={}
for repo in repos:
 rows=[m for m in prior+manifest if m['repo']==repo];tasks=collections.defaultdict(list)
 for m in rows:tasks[m['task_id']].append(m)
 order=sorted(tasks,key=lambda t:(min(dt(m['created_at']) for m in tasks[t]),t))
 ntest=max(1,(len(order)*3+9)//10);test=set(order[-ntest:]);cutoff=min(dt(m['created_at']) for t in test for m in tasks[t])
 train={t for t in order[:-ntest] if all(m.get('completed_at') and dt(m['completed_at'])<cutoff for m in tasks[t])};purged=set(order)-train-test
 splits[repo]={'cutoff':cutoff,'train_tasks':sorted(train),'test_tasks':sorted(test),'purged_tasks':sorted(purged)}
 for t in tasks:taskassign[t]='train' if t in train else 'test' if t in test else 'purged'
dump('splits.json',splits)
c.read_parquet(str(OUT/'agentlogs_feasibility/shard/part_00000_of_00505.parquet')).create_view('p')
c.execute('create temp table selected(id varchar)');c.executemany('insert into selected values (?)',[(x,) for x in selected])
cur=c.execute('select session.id,entry_index,parsed,raw,to_json(data) from p join selected on p.session.id=selected.id order by session.id,entry_index')
current=None;rows=[];summary=[]
def finish(sid,rows):
 m=metas[sid];obj=rec.reconstruction(m,rows);dump('raw/'+sid+'.json',rows);dump('actions/'+sid+'.json',obj)
 summary.append({'sid':sid,'index':m['cohort_index'],'repo':m['repo'],'task':m['task_id'],'split':taskassign[m['task_id']],'actions':len(obj['actions']),'decisions':len(obj['decision_batches']),'reversals':len(obj['timestamp_reversals'])})
 (ROOT/'review_packets'/f"{m['cohort_index']:03d}_{sid}.txt").write_text(rec.packet(obj,m['cohort_index']))
while batch:=cur.fetchmany(128):
 for sid,idx,parsed,raw,encoded in batch:
  if current is not None and sid!=current:finish(current,rows);rows=[]
  current=sid;rows.append({'session':{'id':sid},'entry_index':idx,'parsed':parsed,'raw':raw,'data':json.loads(encoded) if encoded else None})
if current:finish(current,rows)
dump('reconstruction_summary.json',sorted(summary,key=lambda x:x['index']))
dump('input_hashes.json',{str(p.relative_to(OUT.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [PILOT/'manifest.json',PILOT/'labels_frozen.json',PILOT/'codebook.json',OUT/'pdf/history_dependence_appendix.pdf']})
print(json.dumps({'repositories':repos,'new_sessions':len(summary),'new_actions':sum(s['actions'] for s in summary),'splits':{r:{k:len(v) if isinstance(v,list) else v for k,v in x.items()} for r,x in splits.items()}},indent=2))
