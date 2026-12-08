"""Freeze complete contextual labels and audit the preselected temporal cohort."""
from pathlib import Path
from datetime import datetime
from collections import Counter
import json, hashlib
import duckdb

ROOT=Path(__file__).resolve().parent
WORK=ROOT.parent.parent
OLD=ROOT.parent/'agentlogs_expanded_withinrepo'
def read(p):return json.loads(p.read_text())
def dump(name,obj):(ROOT/name).write_text(json.dumps(obj,indent=2)+'\n')
def dt(t):return datetime.fromisoformat(t.replace('Z','+00:00'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    frozen=read(ROOT/'input_hashes.json')
    for p,h in frozen.items():assert digest(WORK/p)==h,p
    for p,h in read(OLD/'input_integrity.json').items():assert digest(WORK/p)==h,p
    manifest=read(ROOT/'new_manifest.json');splits=read(ROOT/'splits.json')
    pre={s['sid']:s for s in read(ROOT/'preannotation_audit.json')}
    required=[m for m in manifest if pre[m['id']]['requires_annotation']]
    missing=[m['cohort_index'] for m in required if not (ROOT/'annotations'/f"{m['id']}.json").exists()]
    assert not missing,('Contextual review still pending',missing)
    # Verify the temporal purge against every known metadata session in a task.
    con=duckdb.connect();tasks={m['task_id'] for m in manifest}
    tasks.update(t for s in splits.values() for t in s['old_training_tasks'])
    bounds={}
    for task,start,end in con.read_parquet(str(ROOT.parent/'agentlogs_pilot/metadata/*.parquet')).project('task.id,created_at,completed_at').fetchall():
        if task in tasks:bounds.setdefault(task,[]).append((start,end))
    for repo,spec in splits.items():
        cutoff=dt(spec['cutoff'])
        for task in spec['train_tasks']+spec['old_training_tasks']:
            assert task in bounds
            assert all(e and dt(str(e))<cutoff for _,e in bounds[task]),task
        assert not set(spec['train_tasks'])&set(spec['test_tasks'])
    old_tasks={m['task_id'] for m in read(OLD/'combined_manifest.json')}
    assert not old_tasks&{m['task_id'] for m in manifest}
    paths=[ROOT/n for n in ['audit.py','protocol.json','preannotation_audit.json','new_manifest.json','splits.json','input_hashes.json']]
    eligible=[];pooled=[];audit=[]
    for s in read(OLD/'eligible_sessions.json'):
        keep=s['task_id'] in splits[s['repo']]['old_training_tasks']
        reasons=[] if keep else ['old_task_not_entirely_before_new_cutoff']
        if any(len(set(e['types']))!=1 for e in s['event_provenance']):reasons.append('simultaneous_action_and_state_batch')
        row={**s,'split':'train','cohort':'previously_reviewed'}
        if keep:pooled.append(row)
        if not reasons:eligible.append(row)
        audit.append({k:s[k] for k in ['sid','repo','task_id','cohort_index']}|{'cohort':'previously_reviewed','split':'train' if keep else 'purged','review_complete':True,'error_batches':len(s['events']),'exclusion_reasons':reasons})
    for meta in manifest:
        sid=meta['id'];p=pre[sid]
        base={k:meta[k] for k in ['repo','task_id','cohort_index']}|{'sid':sid,'split':p['split'],'cohort':'new'}
        rawp,recp,annp=[ROOT/d/f'{sid}.json' for d in ['raw','actions','annotations']]
        paths.extend([rawp,recp])
        metap=ROOT/'metadata'/f'{sid}.json'
        if metap.exists():paths.append(metap)
        if not p['requires_annotation']:
            audit.append(base|{'review_complete':False,'error_batches':None,'exclusion_reasons':p['exclusion_reasons']});continue
        paths.append(annp);raw,rec,ann=map(read,[rawp,recp,annp])
        assert ann['session_id']==sid and ann['review_complete'] and ann['assistant_claims_reviewed']
        actions={a['action_id']:a for a in ann['actions']}
        claims={c['entry_index']:c for c in ann['assistant_claims']}
        assert {a['action_id'] for a in rec['actions']}==set(actions),sid
        assert {c['entry_index'] for c in rec['assistant_claims']}==set(claims)==set(ann['reviewed_assistant_entry_indices']),sid
        assert all(a['reviewed'] for a in actions.values()) and all(c['reviewed'] for c in claims.values()),sid
        rawtimes={r['entry_index']:(r.get('data') or {}).get('created') for r in raw}
        batches=rec['decision_batches'];entries={b['entry_index'] for b in batches};reasons=[]
        relevant=[a['action_id'] for a in rec['actions'] if a['substantive'] or a['proposal_entry_index'] in entries]
        if any(actions[a]['disposition'] in ['uncertain','not_evaluable'] for a in relevant):reasons.append('incomplete_action_labels')
        if any(c['disposition'] in ['uncertain','not_evaluable'] for c in claims.values()):reasons.append('incomplete_claim_labels')
        start,end=dt(meta['created_at']),dt(meta['completed_at']);T=(end-start).total_seconds()/60
        assert T>0 and not rec.get('timestamp_reversals') and all(b.get('time') for b in batches)
        assert not any(a.get('proposal_ambiguous') for a in rec['actions'] if a['substantive'])
        times=[dt(b['time']) for b in batches]
        assert all(start<=t<=end for t in times) and all(x<=y for x,y in zip(times,times[1:]))
        assert all(b['time']==rawtimes.get(b['entry_index']) for b in batches)
        incidents=[i for i in ann['incidents'] if i['confidence']=='confirmed' and i['type'] in ['action','state']]
        events={}
        for inc in incidents:
            entry=inc['occurrence_entry_index']
            assert inc['occurrence_time'] and inc['occurrence_time']==rawtimes.get(entry),(sid,inc)
            if inc.get('detection_entry_index') is not None:assert inc.get('detection_time')==rawtimes.get(inc['detection_entry_index'])
            assert inc.get('rationale') and inc.get('evidence_entry_indices'),(sid,inc)
            assert all(e in rawtimes for e in inc['evidence_entry_indices']),(sid,inc)
            b=next((b for b in batches if entry==b['entry_index'] or entry in b.get('raw_entry_indices',[])),None)
            if b is None:reasons.append('incident_not_mapped_to_decision');continue
            event=events.setdefault(b['entry_index'],{'entry':b['entry_index'],'time':b['time'],'incident_ids':[],'types':[]})
            event['incident_ids'].append(inc['incident_id']);event['types'].append(inc['type'])
        evs=sorted(events.values(),key=lambda e:e['entry']);et=[dt(e['time']) for e in evs]
        if len(et)!=len(set(et)):reasons.append('distinct_event_batches_share_timestamp')
        if any(not start<t<end for t in et):reasons.append('event_outside_open_window')
        if any(x>=y for x,y in zip(et,et[1:])):reasons.append('event_timestamp_not_strictly_increasing')
        row=base|{'model':(meta.get('model') or '').lower(),'start':meta['created_at'],'end':meta['completed_at'],'T':T,
                  'events':[(t-start).total_seconds()/60 for t in et],'event_provenance':evs,
                  'decision_times':[(t-start).total_seconds()/60 for t in times]}
        if not reasons:pooled.append(row)
        if any(len(set(e['types']))>1 for e in evs):reasons.append('simultaneous_action_and_state_batch')
        audit.append(base|{'review_complete':True,'confirmed_incidents':len(incidents),'error_batches':len(evs),
                          'decision_count':len(batches),'decision_time_ties':sum(x==y for x,y in zip(times,times[1:])),
                          'window_minutes':T,'exclusion_reasons':sorted(set(reasons))})
        if not reasons:eligible.append(row)
    for repo,spec in splits.items():
        train=[s for s in eligible if s['repo']==repo and s['split']=='train'];test=[s for s in eligible if s['repo']==repo and s['split']=='test']
        assert train,repo
        assert not {s['task_id'] for s in train}&{s['task_id'] for s in test}
        assert all(dt(s['end'])<dt(spec['cutoff']) for s in train)
        assert all(dt(s['start'])>=dt(spec['cutoff']) for s in test)
    def counts(ss):
        return {'sessions':len(ss),'tasks':len({s['task_id'] for s in ss}),'events':sum(len(s['events']) for s in ss),
                'action_events':sum(set(e['types'])=={'action'} for s in ss for e in s['event_provenance']),
                'state_events':sum(set(e['types'])=={'state'} for s in ss for e in s['event_provenance']),
                'repeated_event_sessions':sum(len(s['events'])>1 for s in ss),'observation_minutes':sum(s['T'] for s in ss)}
    summary={'new_sampled_sessions':len(manifest),'new_contextually_reviewed_sessions':len(required),
        'new_contextually_reviewed_actions':sum(pre[m['id']]['actions'] for m in required),
        'new_retained_sessions':sum(s['cohort']=='new' for s in eligible),
        'previously_reviewed_retained_sessions':sum(s['cohort']=='previously_reviewed' for s in eligible),
        'overall':counts(eligible),'pooled_eligible_before_mixed_type_exclusion':counts(pooled),
        'by_split':{k:counts([s for s in eligible if s['split']==k]) for k in ['train','test']},
        'by_repository':{r:{k:counts([s for s in eligible if s['repo']==r and s['split']==k]) for k in ['train','test']} for r in splits},
        'new_exclusion_reason_counts_overlapping':dict(Counter(r for s in audit if s['cohort']=='new' for r in s['exclusion_reasons'])),
        'clock':'Minutes from metadata creation to completion, source whole-second proposal/occurrence timestamps; no jitter; zero prehistory per session.',
        'labels':'Retrospective contextual assistant annotations, not human gold. Whole-session exclusion for uncertainty; no family deduplication.'}
    dump('timestamp_audit.json',{'summary':summary,'sessions':audit});dump('eligible_sessions.json',eligible)
    dump('pooled_eligible_sessions.json',pooled)
    paths.extend(ROOT.glob('review_notes_*.json'))
    labels={str(p.relative_to(WORK)):digest(p) for p in paths if p.parent.name=='annotations'}
    dump('labels_frozen.json',{'status':'Complete before expanded model fitting','hashes':labels})
    paths.extend([ROOT/'labels_frozen.json',ROOT/'eligible_sessions.json',ROOT/'pooled_eligible_sessions.json'])
    frozen.update({str(p.relative_to(WORK)):digest(p) for p in paths});dump('input_integrity.json',frozen)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
