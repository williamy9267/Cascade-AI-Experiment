"""Read-only metadata counts for supervision and cohort expansion feasibility."""
from pathlib import Path
import json,duckdb,collections,hashlib
ROOT=Path(__file__).resolve().parent;OUT=ROOT.parent
c=duckdb.connect();paths=sorted((OUT/'agentlogs_pilot/metadata').glob('*.parquet'))
c.read_parquet([str(p) for p in paths]).create_view('s')
def one(q):return c.sql(q).fetchall()[0][0]
manifest=json.loads((OUT/'agentlogs_pilot/manifest.json').read_text())
eligible={s['sid'] for s in json.loads((OUT/'agentlogs_continuous5/eligible_sessions.json').read_text())}
frame=json.loads((OUT/'agentlogs_pilot/frame_exclusions.json').read_text())
counts=c.sql('select event.type,count(*) n from s group by 1 order by n desc').fetchall()
result={'date':'2026-11-13','release':'1.0-20261008','metadata_sessions':one('select count(*) from s'),
 'tasks_with_multiple_sessions':one('select count(*) from (select task.id from s group by 1 having count(*)>1)'),
 'post_session_steering_sessions':one("select count(*) from s where event.type='agent_task_post_session_steering'"),
 'post_session_steering_tasks':one("select count(distinct task.id) from s where event.type='agent_task_post_session_steering'"),
 'steering_sessions_with_prompt_or_event_content':one("select count(*) from s where event.type='agent_task_post_session_steering' and (coalesce(event.content,'')<>'' or coalesce(prompt,'')<>'')"),
 'steering_sessions_with_earlier_session_log_marked_found':one("select count(*) from s a where a.event.type='agent_task_post_session_steering' and exists(select 1 from s b where b.task.id=a.task.id and b.session_index<a.session_index and b.log_found)"),
 'first_shard':{'sessions':frame['frame_n'],'eligible_sampling_frame':frame['eligible_n'],'already_sampled':len(manifest),'remaining_frame_sessions':frame['eligible_n']-len(manifest)},
 'pilot_event_counts':dict(collections.Counter(x['event_type'] for x in manifest)),
 'retained_event_counts':dict(collections.Counter(x['event_type'] for x in manifest if x['id'] in eligible)),
 'metadata_event_counts':dict(counts),
 'metadata_sha256':{str(p.relative_to(OUT.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
 'interpretation':'Candidate counts only, not verified human interventions or supervision-effect estimates. Full session metadata are local; full corpus log payloads are not. Event text, author origin, correction target, uptake and timing require audit; user-role messages can be automatic or subagent instructions.',
 'source_documents':['https://github.com/risenlab/agentlogs/blob/main/docs/schema/agent_session.md','https://jonan.nl/publications/agentlogs'],
 'scope':'No empirical fits, frozen labels or report modified. No additional corpus shards downloaded.'}
(ROOT/'metadata_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k not in ['metadata_sha256','metadata_event_counts','source_documents']},indent=2))
