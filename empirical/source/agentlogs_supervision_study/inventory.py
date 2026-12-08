import duckdb,json
from pathlib import Path
R=Path(__file__).resolve().parent;O=R.parent
c=duckdb.connect();c.execute("SET threads=2");c.execute("SET memory_limit='2GB'")
c.read_parquet(str(O/'agentlogs_pilot/metadata/*.parquet')).create_view('m')
shards=[O/'agentlogs_feasibility/shard/part_00000_of_00505.parquet',O/'agentlogs_expansion_v2/shards/part_00001_of_00505.parquet']
c.read_parquet([str(p) for p in shards]).create_view('p')
c.execute('create temp table logs as select session.id id,count(*) n,count(distinct entry_index) nd,min(entry_index) lo,max(entry_index) hi from p group by 1')
metas=[]
for (encoded,) in c.execute('select to_json(m) from m join logs using(id)').fetchall():
 m=json.loads(encoded);m['repo']=((m.get('pull_request_artifact') or {}).get('repository') or (m.get('workflow_run') or {}).get('repository') or {}).get('full_name');metas.append(m)
(R/'local_metadata.json').write_text(json.dumps(metas,indent=2))
print('Local sessions',len(metas));print('Steering example',c.execute("select to_json(m) from m where event.type='agent_task_post_session_steering' limit 1").fetchone()[0][:9000])
print('Local followups',c.execute('select event.type,count(*) from m join logs using(id) where session_index>0 group by 1 order by 2 desc').fetchall())
print('Local steering repos',c.execute("select coalesce(pull_request_artifact.repository.full_name,workflow_run.repository.full_name),count(*) from m join logs using(id) where event.type='agent_task_post_session_steering' group by 1 order by 2 desc").fetchall())
print('Local linked followups',c.execute('select a.event.type,count(*) from m a join logs l on a.id=l.id where exists(select 1 from m b join logs k on b.id=k.id where b.task.id=a.task.id and b.session_index<a.session_index) group by 1 order by 2 desc').fetchall())
# Export all local followup metadata for treatment classification, before outcome extraction.
rows=[]
for (encoded,) in c.execute('select to_json(a) from m a join logs l on a.id=l.id where a.session_index>0 order by a.id').fetchall():
 m=json.loads(encoded)
 prior=[json.loads(x[0]) for x in c.execute('select to_json(m) from m where task.id=? and session_index<? order by session_index desc',[m['task']['id'],m['session_index']]).fetchall()]
 m['preceding_sessions']=[{'id':x['id'],'session_index':x['session_index'],'created_at':x['created_at'],'completed_at':x['completed_at'],'log_local':any(z['id']==x['id'] for z in metas)} for x in prior]
 rows.append(m)
(R/'followup_metadata.json').write_text(json.dumps(rows,indent=2))
