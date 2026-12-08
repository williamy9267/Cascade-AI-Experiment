from pathlib import Path
import json,duckdb
R=Path(__file__).resolve().parent;O=R.parent
files=list((R/'release_index').glob('*.parquet'));expected=json.loads((R/'release_log_files.json').read_text())
assert len(files)==len(expected),(len(files),len(expected))
c=duckdb.connect();c.execute("SET threads=2");c.read_parquet([str(x) for x in files],filename=True).create_view('parts');c.read_parquet(str(O/'agentlogs_pilot/metadata/*.parquet')).create_view('m')
c.execute('create temp table logs as select sid,sum(n) n,sum(n_distinct) nd,min(lo) lo,max(hi) hi,count(*) shards from parts group by sid')
checks={
 'log_shards':len(files),
 'archived_log_entries':c.execute('select sum(n) from logs').fetchone()[0],
 'sessions_with_archived_entries':c.execute('select count(*) from logs').fetchone()[0],
 'metadata_sessions_with_archived_entries':c.execute('select count(*) from m join logs on m.id=logs.sid').fetchone()[0],
 'metadata_sessions_without_archived_entries':c.execute('select count(*) from m anti join logs on m.id=logs.sid').fetchone()[0],
 'log_sessions_missing_metadata':c.execute('select count(*) from logs anti join m on m.id=logs.sid').fetchone()[0],
 'sessions_spanning_shards':c.execute('select count(*) from logs where shards>1').fetchone()[0],
 'contiguous_unique_archived_entries':c.execute('select count(*) from logs where lo=0 and n=nd and hi+1=n').fetchone()[0],
 'steering_with_archived_entries':c.execute("select count(*) from m join logs on m.id=logs.sid where event.type='agent_task_post_session_steering'").fetchone()[0],
 'steering_both_sides_archived':c.execute("select count(*) from m a join logs la on a.id=la.sid join m b on a.task.id=b.task.id and b.session_index=a.session_index-1 join logs lb on b.id=lb.sid where a.event.type='agent_task_post_session_steering'").fetchone()[0],
 'steering_sequential_both_sides_archived':c.execute("select count(*) from m a join logs la on a.id=la.sid join m b on a.task.id=b.task.id and b.session_index=a.session_index-1 join logs lb on b.id=lb.sid where a.event.type='agent_task_post_session_steering' and b.completed_at<=a.created_at").fetchone()[0],
 'total_remote_bytes_read':sum(json.loads(p.read_text())['remote_bytes'] for p in (R/'release_index').glob('*.json')),
 'scope':'Complete public release execution-log index, reading session IDs and entry indices only. This establishes archived row availability, not incident annotation or human-feedback classification. Metadata log_found is not equivalent to archived log presence.'
}
# Preserve all session-to-file mappings for subsequent targeted extraction.
c.execute("copy (select sid,filename,n,lo,hi from parts order by sid,filename) to ? (format parquet)",[str(R/'release_session_log_map.parquet')])
(R/'full_log_inventory.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2))
