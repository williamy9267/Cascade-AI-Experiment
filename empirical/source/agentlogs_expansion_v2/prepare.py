"""Outcome-blind task sampling from two verified public AgentLogs shards."""
from pathlib import Path
import json, hashlib, random, collections, importlib.util
from datetime import datetime
import duckdb

ROOT=Path(__file__).resolve().parent;OUT=ROOT.parent;PILOT=OUT/'agentlogs_pilot'
spec=importlib.util.spec_from_file_location('rec',PILOT/'reconstruct.py')
rec=importlib.util.module_from_spec(spec);spec.loader.exec_module(rec)
SEED=20261114;TARGET=60
def read(p):return json.loads(p.read_text())
def dump(name,obj):(ROOT/name).write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str)+'\n')
def dt(t):return datetime.fromisoformat(t.replace('Z','+00:00'))
for sub in ['raw','actions','annotations','review_packets']:(ROOT/sub).mkdir(exist_ok=True)
repos=read(OUT/'agentlogs_expanded_withinrepo/protocol.json')['repositories']
old_manifest=read(OUT/'agentlogs_expanded_withinrepo/combined_manifest.json')
used_tasks={x['task_id'] for x in old_manifest}
old_eligible=read(OUT/'agentlogs_expanded_withinrepo/eligible_sessions.json')
shards=[OUT/'agentlogs_feasibility/shard/part_00000_of_00505.parquet',ROOT/'shards/part_00001_of_00505.parquet']
expected=['71f0db8015d2af18c69c751cbc203c053783b245b826d24f519a4ead5d51155a','bd3c6d1a4662148ff77028f739c4eda06430919c968004a10593c548608313c3']
for p,h in zip(shards,expected):assert hashlib.sha256(p.read_bytes()).hexdigest()==h
con=duckdb.connect();con.execute("SET memory_limit='2GB'");con.execute('SET threads=2')
con.read_parquet([str(p) for p in shards],filename=True,file_row_number=True).create_view('p')
con.read_parquet(str(PILOT/'metadata/*.parquet')).create_view('m')
repo_expr='coalesce(pull_request_artifact.repository.full_name,workflow_run.repository.full_name)'
placeholders=','.join('?' for _ in repos)
metas={sid:json.loads(s) for sid,s in con.execute(f'select id,to_json(m) from m where {repo_expr} in ({placeholders})',repos).fetchall()}
for m in metas.values():
 m.update(repo=((m.get('pull_request_artifact') or {}).get('repository') or {}).get('full_name') or ((m.get('workflow_run') or {}).get('repository') or {}).get('full_name'),task_id=m['task']['id'],event_type=(m.get('event') or {}).get('type'))
con.execute('create temp table targets(id varchar)');con.executemany('insert into targets values (?)',[(x,) for x in metas])
frame={sid:(n,nd,lo,hi) for sid,n,nd,lo,hi in con.execute('select session.id,count(*),count(distinct entry_index),min(entry_index),max(entry_index) from p join targets on p.session.id=targets.id group by session.id').fetchall()}
last_second=con.execute('select session.id from p where filename=? order by file_row_number desc limit 1',[str(shards[-1])]).fetchone()[0]
names=collections.defaultdict(set)
q='''select session.id,
list_transform(data.choices,lambda c:list_transform(c.delta.tool_calls,lambda t:coalesce(t.function_name,t.custom_name))),
list_transform(data.choices,lambda c:list_transform(c.message.tool_calls,lambda t:t.function_name))
from p join targets on p.session.id=targets.id'''
cur=con.execute(q)
while batch:=cur.fetchmany(2000):
 for sid,d,m in batch:
  for choices in [d,m]:
   for ns in choices or []:
    names[sid].update(n for n in ns or [] if n)
audit=[];byrepo=collections.defaultdict(lambda:collections.defaultdict(list))
for sid,m in sorted(metas.items()):
 reasons=[]
 if m['task_id'] in used_tasks:reasons.append('previously_sampled_task')
 if sid not in frame:reasons.append('log_not_in_downloaded_shards')
 else:
  n,nd,lo,hi=frame[sid]
  if not(lo==0 and n==nd and hi+1==nd):reasons.append('noncontiguous_stored_sequence')
 if sid==last_second:reasons.append('unknown_right_boundary')
 if not m.get('created_at') or not m.get('completed_at'):reasons.append('missing_window')
 elif dt(m['completed_at'])<=dt(m['created_at']):reasons.append('nonpositive_window')
 if rec.review_only(m):reasons.append('review_only_event_or_name')
 if not any(rec.substantive(n) for n in names[sid]):reasons.append('no_substantive_tool_call')
 audit.append({'sid':sid,'repo':m['repo'],'task_id':m['task_id'],'reasons':reasons})
 if not reasons:byrepo[m['repo']][m['task_id']].append(sid)
dump('frame_audit.json',audit)
rng=random.Random(SEED);chosen=[]
for repo in repos:
 tasks=sorted(byrepo[repo]);rng.shuffle(tasks);n=0
 for task in tasks:
  if n>=TARGET:break
  chosen.extend(sorted(byrepo[repo][task]));n+=len(byrepo[repo][task])
manifest=[]
for index,sid in enumerate(chosen,201):
 m=metas[sid];m['cohort_index']=index
 manifest.append({k:m.get(k) for k in ['cohort_index','id','repo','task_id','model','state','event_type','name','created_at','completed_at']})
dump('new_manifest.json',manifest)
splits={};assign={}
for repo in repos:
 group=[m for m in manifest if m['repo']==repo];tasks=collections.defaultdict(list)
 for m in group:tasks[m['task_id']].append(m)
 order=sorted(tasks,key=lambda t:(min(dt(m['created_at']) for m in tasks[t]),t))
 ntest=max(1,(len(order)*3+9)//10);test=set(order[-ntest:]);cutoff=min(dt(m['created_at']) for t in test for m in tasks[t])
 # Check all metadata sessions in a training task, not only sampled ones.
 train={t for t in order[:-ntest] if all(m.get('completed_at') and dt(m['completed_at'])<cutoff for m in metas.values() if m['task_id']==t)}
 purged=set(order)-train-test
 old_tasks={s['task_id'] for s in old_eligible if s['repo']==repo}
 old_train={t for t in old_tasks if all(m.get('completed_at') and dt(m['completed_at'])<cutoff for m in metas.values() if m['task_id']==t)}
 splits[repo]={'cutoff':cutoff.isoformat(),'train_tasks':sorted(train),'test_tasks':sorted(test),'purged_tasks':sorted(purged),'old_training_tasks':sorted(old_train)}
 for t in tasks:assign[t]='train' if t in train else 'test' if t in test else 'purged'
dump('splits.json',splits)
protocol={'date':'2026-11-13','release':'1.0-20261008','status':'Frozen before new contextual labels and expanded fits',
 'repositories':repos,'seed':SEED,'target_new_sessions_per_repo':TARGET,
 'sampling':'Uniform random ordering of wholly previously-unsampled eligible tasks within each repository; include all frame-eligible sessions of each selected task until at least 60 sessions, or exhaust available tasks. No outcome-based selection or replacement.',
 'selection':'Same non-review substantive-task definition; contiguous available records and positive metadata window. Structural/timestamp and label exclusions recorded separately.',
 'test':'Last ceil(30%) selected new tasks by earliest sampled start per repository, frozen before labels. All earlier tasks must finish before the cutoff; crossing tasks purged. No previously sampled task in new test set.',
 'old_data':'Existing 93 eligible sessions may augment training only when every known session in their task finishes before the new cutoff. Earlier pilot/test tasks excluded from new sampling and testing.',
 'models':'Independent repository-specific two-type full and self-only nonlinear Hawkes, matched Poisson, plus shared-kernel full model; scales .8,1.6,2.4,3.2 minutes, direct signed Q, rho10, baseline ridge1 and same bounds.',
 'benchmark':'Evaluate frozen previously fitted independent and shared models on the same new test set to distinguish larger-training-data improvement from test-cohort changes.',
 'review':'Existing strict action/state codebook; contextual assistant review with focused cross-checks, not human gold. Unknown is not no-error. No labels changed to improve scores.',
 'two_type_observation_rule':'If a reviewed decision has both confirmed types, retain it in pooled audit and exclude its session from standard two-type simple-point-process fit; report this exclusion rather than inventing order or duplicating simultaneous events.',
 'limits':'Fresh held-out tasks but exploratory design following earlier model selection; selected five repositories, retrospective occurrence labels and second-resolution timestamps.',
 'shards':[{'path':str(p.relative_to(OUT.parent)),'sha256':h,'source':'https://huggingface.co/datasets/risenlab/agentlogs/resolve/1.0-20261008/agent_session_logs/'+p.name} for p,h in zip(shards,expected)]}
dump('protocol.json',protocol)
con.execute('create temp table selected(id varchar)');con.executemany('insert into selected values (?)',[(s,) for s in chosen])
cur=con.execute('select session.id,entry_index,parsed,raw,to_json(data) from p join selected on p.session.id=selected.id order by session.id,entry_index')
summary=[];current=None;rows=[]
def finish(sid,rows):
 m=metas[sid];obj=rec.reconstruction(m,rows);dump('raw/'+sid+'.json',rows);dump('actions/'+sid+'.json',obj)
 packet=rec.packet(obj,m['cohort_index']).replace(str(PILOT/'raw'),str(ROOT/'raw')).replace(str(PILOT/'actions'),str(ROOT/'actions'))
 (ROOT/'review_packets'/f"{m['cohort_index']:03d}_{sid}.txt").write_text(packet)
 reasons=[];split=assign[m['task_id']]
 if split=='purged':reasons.append('task_crosses_temporal_cutoff')
 if obj['timestamp_reversals']:reasons.append('raw_timestamp_reversal')
 bs=obj['decision_batches']
 if any(not b.get('time') for b in bs):reasons.append('decision_timestamp_missing')
 if any(a.get('proposal_ambiguous') for a in obj['actions'] if a['substantive']):reasons.append('ambiguous_substantive_proposal')
 if any(not a.get('result_entry_indices') for a in obj['actions'] if a['substantive']):
  # Reconstruction uses result_entries (verified below); do not infer missingness here.
  pass
 ts=[dt(b['time']) for b in bs if b.get('time')]
 if any(t<dt(m['created_at']) or t>dt(m['completed_at']) for t in ts):reasons.append('decision_outside_metadata_window')
 if any(a>b for a,b in zip(ts,ts[1:])):reasons.append('decision_timestamp_reversal')
 summary.append({'sid':sid,'index':m['cohort_index'],'repo':m['repo'],'task_id':m['task_id'],'split':split,
  'actions':len(obj['actions']),'claims':len(obj['assistant_claims']),'exclusion_reasons':reasons,'requires_annotation':not reasons})
while batch:=cur.fetchmany(128):
 for sid,idx,parsed,raw,encoded in batch:
  if current is not None and current!=sid:finish(current,rows);rows=[]
  current=sid;rows.append({'session':{'id':sid},'entry_index':idx,'parsed':parsed,'raw':raw,'data':json.loads(encoded) if encoded else None})
if current:finish(current,rows)
dump('preannotation_audit.json',sorted(summary,key=lambda x:x['index']))
helper=(OUT/'agentlogs_expanded_withinrepo/annotation_helpers.py').read_text();(ROOT/'annotation_helpers.py').write_text(helper)
dump('input_hashes.json',{str(p.relative_to(OUT.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [ROOT/'protocol.json',ROOT/'new_manifest.json',ROOT/'splits.json',PILOT/'codebook.json',OUT/'agentlogs_expanded_withinrepo/eligible_sessions.json',OUT/'agentlogs_bivariate4_independent/results.json',OUT/'agentlogs_bivariate4_rho10/results.json']})
print(json.dumps({'selected':len(manifest),'required_reviews':sum(s['requires_annotation'] for s in summary),'review_actions':sum(s['actions'] for s in summary if s['requires_annotation']),
 'by_repo':{r:{'selected':sum(m['repo']==r for m in manifest),'review':sum(s['repo']==r and s['requires_annotation'] for s in summary)} for r in repos}},indent=2))
