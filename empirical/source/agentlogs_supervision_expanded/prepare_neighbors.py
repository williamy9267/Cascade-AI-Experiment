"""Reconstruct the frozen 96 unannotated adjacent sessions, without incident labeling."""
from pathlib import Path
import json,hashlib,importlib.util
from collections import Counter
from datetime import datetime
import duckdb
ROOT=Path(__file__).resolve().parent;OUT=ROOT.parent
spec=importlib.util.spec_from_file_location('rec',OUT/'agentlogs_pilot/reconstruct.py');rec=importlib.util.module_from_spec(spec);spec.loader.exec_module(rec)
def read(p):return json.loads(p.read_text())
def dump(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False,default=str)+'\n')
def dt(s):return datetime.fromisoformat(s.replace('Z','+00:00'))
for name in ['raw','actions','review_packets','annotations']:(ROOT/name).mkdir(exist_ok=True)
neighbors=read(ROOT/'unannotated_neighbor_sessions.json');wanted={s['sid']:s for s in neighbors}
metas={m['id']:m for m in read(OUT/'agentlogs_supervision_study/local_metadata.json')}
shards=[OUT/'agentlogs_feasibility/shard/part_00000_of_00505.parquet',OUT/'agentlogs_expansion_v2/shards/part_00001_of_00505.parquet']
c=duckdb.connect();c.execute('SET threads=2');c.execute("SET memory_limit='2GB'");c.read_parquet([str(p)for p in shards]).create_view('p')
c.execute('create table targets(id varchar)');c.executemany('insert into targets values (?)',[(sid,)for sid in wanted])
cur=c.execute('select session.id,entry_index,parsed,raw,to_json(data) from p join targets on session.id=targets.id order by session.id,entry_index')
allrows={sid:[]for sid in wanted}
while rows:=cur.fetchmany(256):
 for sid,idx,parsed,raw,data in rows:allrows[sid].append({'session':{'id':sid},'entry_index':idx,'parsed':parsed,'raw':raw,'data':json.loads(data)if data else None})
manifest=[]
for index,n in enumerate(neighbors,1):
 sid=n['sid'];m=dict(metas[sid]);m.update(repo=n['repo'],task_id=n['task_id'],event_type=n['event_type'],cohort_index=index)
 raw=allrows[sid];obj=rec.reconstruction(m,raw);dump(ROOT/'raw'/f'{sid}.json',raw);dump(ROOT/'actions'/f'{sid}.json',obj)
 packet=rec.packet(obj,index).replace(str(OUT/'agentlogs_pilot/raw'),str(ROOT/'raw')).replace(str(OUT/'agentlogs_pilot/actions'),str(ROOT/'actions'))
 packetpath=ROOT/'review_packets'/f'{index:03d}_{sid}.txt';packetpath.write_text(packet)
 reasons=list(n.get('structural_exclusions',[]));flags=[];batches=obj['decision_batches'];acts=obj['actions'];entries=[b['entry_index']for b in batches]
 if rec.review_only(m):reasons.append('review_only_session')
 if not any(a['substantive']for a in acts):reasons.append('no_substantive_action')
 if not batches:reasons.append('no_decisions')
 if entries!=sorted(set(entries)):reasons.append('decision_entry_order_ambiguous')
 if any(a.get('proposal_ambiguous') for a in acts if a['substantive']):reasons.append('ambiguous_substantive_proposal')
 if obj.get('timestamp_reversals'):flags.append('timestamp_reversals_allowed_on_decision_clock')
 if any(not b.get('time')for b in batches):flags.append('missing_decision_times_allowed_on_decision_clock')
 if not m.get('created_at')or not m.get('completed_at'):flags.append('missing_metadata_window')
 elif dt(m['created_at'])>=dt(m['completed_at']):flags.append('nonpositive_metadata_window')
 if any(not r.get('parsed')for r in raw):flags.append('contains_unparsed_raw_entry_requires_review')
 if any(not a.get('result_entry_indices')for a in acts if a['substantive']):flags.append('some_substantive_actions_lack_matched_results_requires_review')
 manifest.append({**n,'review_index':index,'model':m.get('model'),'state':m.get('state'),'start':m.get('created_at'),'end':m.get('completed_at'),'actions':len(acts),'substantive_actions':sum(a['substantive']for a in acts),'decisions':len(batches),'claims':len(obj['assistant_claims']),'structural_exclusions':sorted(set(reasons)),'flags':flags,'requires_review':not reasons,'packet_path':str(packetpath),'action_path':str(ROOT/'actions'/f'{sid}.json'),'raw_path':str(ROOT/'raw'/f'{sid}.json')})
summary={'frozen_neighbor_sessions':len(manifest),'structurally_eligible_for_review':sum(s['requires_review']for s in manifest),'actions_to_review':sum(s['actions']for s in manifest if s['requires_review']),'substantive_actions_to_review':sum(s['substantive_actions']for s in manifest if s['requires_review']),'decisions_to_review':sum(s['decisions']for s in manifest if s['requires_review']),'exclusion_counts_overlapping':dict(Counter(r for s in manifest for r in s['structural_exclusions'])),'by_repository':{r:{'selected':sum(s['repo']==r for s in manifest),'review':sum(s['repo']==r and s['requires_review']for s in manifest),'review_actions':sum(s['actions']for s in manifest if s['repo']==r and s['requires_review'])}for r in sorted({s['repo']for s in manifest})}}
dump(ROOT/'neighbor_manifest.json',manifest);dump(ROOT/'neighbor_preparation_summary.json',summary)
dump(ROOT/'neighbor_selection_frozen.json',{'selection':'All96 previously unannotated immediate session-index neighbors of the189 eligible reviewed sessions present in the2 local shards. Selection uses task adjacency and prior review eligibility, never new outcomes. No new incident annotations yet.','sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest()for p in [ROOT/'unannotated_neighbor_sessions.json',ROOT/'neighbor_manifest.json',ROOT/'prepare_neighbors.py',OUT/'agentlogs_pilot/codebook.json']}})
print(json.dumps(summary,indent=2))
