"""Audit frozen AgentLogs records before fitting. Never repair or jitter timestamps."""
from pathlib import Path
from datetime import datetime
from collections import Counter
import json, hashlib
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'agentlogs_pilot'

def read(p):
    return json.loads(p.read_text())

def dump(p, x):
    p.write_text(json.dumps(x, indent=2, default=lambda z: z.tolist() if isinstance(z, np.ndarray) else z.item())+'\n')

def dt(x):
    return datetime.fromisoformat(x.replace('Z', '+00:00'))

def quantiles(x):
    return dict(zip(['min','q25','median','q75','q95','max'], np.quantile(x,[0,.25,.5,.75,.95,1]).tolist())) if x else {}

def main():
    manifest = read(ROOT/'combined_manifest.json')
    splits = read(ROOT/'splits.json')
    pre = {x['sid']:x for x in read(ROOT/'preannotation_audit.json')}
    source_paths = [SOURCE/'manifest.json', SOURCE/'labels_frozen.json', SOURCE/'codebook.json', ROOT/'protocol.json', ROOT/'combined_manifest.json', ROOT/'splits.json']
    eligible, audit, intervals, delays = [], [], [], []
    global_counts = Counter()
    for meta in manifest:
        sid = meta['id']
        src = ROOT if meta['cohort_index']>100 else SOURCE
        paths = [src/d/f'{sid}.json' for d in ['raw','actions','annotations']]
        if sid in pre and not pre[sid]['requires_annotation']:
            source_paths.extend(paths[:2])
            audit.append({'sid':sid,'repo':meta['repo'],'cohort_index':meta['cohort_index'],
                          'task_id':meta['task_id'],'split':pre[sid]['split'],'review_complete':False,
                          'error_batches':None,'exclusion_reasons':pre[sid]['exclusion_reasons']})
            continue
        source_paths.extend(paths)
        raw, rec, ann = map(read, paths)
        assert ann['review_complete'] and ann['assistant_claims_reviewed']
        raw_times = {r['entry_index']:(r.get('data') or {}).get('created') for r in raw}
        batches = rec['decision_batches']
        reason = []
        split = 'outside_selected_repositories'
        if meta['repo'] in splits:
            spec=splits[meta['repo']]
            split=next(k for k in ['train','test','purged'] if meta['task_id'] in spec[k+'_tasks'])
        if split=='purged': reason.append('task_crosses_temporal_cutoff')
        if split=='outside_selected_repositories': reason.append('outside_selected_repositories')
        if meta['cohort_index']>100:
            assert {a['action_id'] for a in rec['actions']}.issubset({a['action_id'] for a in ann['actions']}), sid
        assert {c['entry_index'] for c in rec['assistant_claims']}.issubset(set(ann['reviewed_assistant_entry_indices'])), sid
        if rec.get('timestamp_reversals'): reason.append('raw_timestamp_reversal')
        if any(not b.get('time') for b in batches): reason.append('decision_timestamp_missing')
        if any(a.get('proposal_ambiguous') for a in rec['actions'] if a['substantive']):
            reason.append('ambiguous_substantive_proposal')
        decision_entries = {b['entry_index'] for b in batches}
        relevant = {a['action_id'] for a in rec['actions'] if a['substantive'] or a['proposal_entry_index'] in decision_entries}
        labels = {a['action_id']:a for a in ann['actions']}
        if any(i not in labels or not labels[i].get('reviewed') or labels[i]['disposition'] in ['uncertain','not_evaluable'] for i in relevant):
            reason.append('incomplete_action_labels')
        if any(a.get('disposition') in ['uncertain','not_evaluable'] for a in ann.get('assistant_claims', [])):
            reason.append('incomplete_claim_labels')
        start, end = meta.get('created_at'), meta.get('completed_at')
        T = None
        if not start or not end: reason.append('metadata_window_missing')
        else:
            T = (dt(end)-dt(start)).total_seconds()/60
            if T <= 0: reason.append('nonpositive_window')
        times = [dt(b['time']) for b in batches if b.get('time')]
        gaps = [(y-x).total_seconds() for x,y in zip(times,times[1:])]
        intervals.extend(gaps)
        if any(g<0 for g in gaps): reason.append('decision_timestamp_reversal')
        if start and end and any(t<dt(start) or t>dt(end) for t in times): reason.append('decision_outside_metadata_window')
        if any(b.get('time') != raw_times.get(b['entry_index']) for b in batches): reason.append('decision_raw_time_mismatch')
        incs = [i for i in ann['incidents'] if i['confidence']=='confirmed' and i['type'] in ['action','state']]
        # One event per error-producing assistant decision. All incident families and
        # repeated erroneous outputs are retained; multiple errors in one batch coalesce.
        events = {}
        for inc in incs:
            global_counts['confirmed_incidents'] += 1
            entry = inc['occurrence_entry_index']
            observed = raw_times.get(entry)
            if not inc.get('occurrence_time'): global_counts['missing_occurrence_annotation_time'] += 1
            if inc.get('occurrence_time') != observed:
                global_counts['occurrence_raw_time_mismatch'] += 1
                reason.append('incident_raw_time_mismatch')
            if not inc.get('detection_time'): global_counts['missing_detection_annotation_time'] += 1
            if inc.get('detection_time') and inc.get('occurrence_time'):
                delays.append((dt(inc['detection_time'])-dt(inc['occurrence_time'])).total_seconds())
            b = next((b for b in batches if entry==b['entry_index'] or entry in b.get('raw_entry_indices',[])),None)
            if b is None:
                reason.append('incident_not_mapped_to_decision'); continue
            if not b.get('time') or not observed:
                reason.append('incident_timestamp_missing'); continue
            # Keep the first generated decision timestamp, including a streaming
            # batch whose reviewed occurrence is a later representation of that batch.
            key = b['entry_index']
            event = events.setdefault(key, {'entry':key,'time':b['time'],'incident_ids':[], 'types':[]})
            event['incident_ids'].append(inc['incident_id']); event['types'].append(inc['type'])
        evs = sorted(events.values(),key=lambda e:e['entry'])
        et = [e['time'] for e in evs]
        if len(et)!=len(set(et)): reason.append('distinct_event_batches_share_timestamp')
        if start and end and any(not(dt(start)<dt(t)<dt(end)) for t in et): reason.append('event_outside_open_window')
        if any(dt(x)>=dt(y) for x,y in zip(et,et[1:])): reason.append('event_timestamp_not_strictly_increasing')
        record = {'cohort_index':meta['cohort_index'],'task_id':meta['task_id'],'split':split,'review_complete':True,'sid':sid,'repo':meta.get('repo') or 'task:'+str(meta.get('task_id')),
                  'raw_reversals':rec.get('timestamp_reversals',[]), 'decision_count':len(batches),
                  'decision_time_ties':sum(g==0 for g in gaps), 'confirmed_incidents':len(incs),
                  'error_batches':len(events),'window_minutes':T,'exclusion_reasons':sorted(set(reason))}
        audit.append(record)
        if not reason:
            eligible.append({'task_id':meta['task_id'],'split':split,'cohort_index':meta['cohort_index'],'sid':sid,'repo':record['repo'],'model':(meta.get('model') or '').lower(),
                             'start':start,'end':end,'T':T,
                             'events':[(dt(t)-dt(start)).total_seconds()/60 for t in et],
                             'event_provenance':evs,
                             'decision_times':[(dt(b['time'])-dt(start)).total_seconds()/60 for b in batches]})
    exclusions = Counter(r for a in audit for r in a['exclusion_reasons'])
    summary = {'new_sessions_reviewed':sum(a.get('review_complete',False) and a['cohort_index']>100 for a in audit), 'input_sessions':len(manifest),'eligible_sessions':len(eligible),
               'excluded_sessions':len(manifest)-len(eligible),'eligible_repositories':len({s['repo'] for s in eligible}),
               'eligible_error_events':sum(len(s['events']) for s in eligible),
               'eligible_incident_bearing_sessions':sum(bool(s['events']) for s in eligible),
               'eligible_repeat_event_sessions':sum(len(s['events'])>1 for s in eligible),
               'observation_minutes':sum(s['T'] for s in eligible),
               'all_cohort_error_batches':sum(a['error_batches'] or 0 for a in audit),
               'all_cohort_incident_audit':dict(global_counts),
               'exclusion_reason_counts_overlapping':dict(exclusions),
               'decision_gap_seconds_all_sessions':quantiles(intervals),
               'positive_decision_gap_seconds':quantiles([t for t in intervals if t>0]),
               'recorded_detection_delay_seconds':quantiles(delays),
               'timestamp_precision':'Source occurrence fields are recorded to whole seconds; treated as timestamp proxies, without jitter.',
               'event_definition':'One confirmed action/state error-bearing assistant decision; includes repeated erroneous outputs; no incident-family deduplication.',
               'clock':'Occurrence/decision-proposal timestamp, retrospectively labeled. Not an online detection-time evaluation.',
               'window':'Metadata created_at to completed_at, including recorded idle/setup time; zero prehistory at session start.',
               'selection':'Whole-session exclusion for incomplete labels: unknown intervals are not treated as zero errors.',
               'limitations':['Stored-record completeness does not guarantee complete original logging.',
                              'Whole-second timestamps approximate unobserved exact event times.',
                              'Eligible subset may not represent excluded sessions.']}
    dump(ROOT/'timestamp_audit.json',{'summary':summary,'sessions':audit})
    dump(ROOT/'eligible_sessions.json',eligible)
    frozen={str(p.relative_to(ROOT.parent.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    # Record pre-existing numerical results to show the ODCV/report analyses are untouched.
    for folder in ['history_dependence','history_dependence_mixture8','agentlogs_pilot']:
        for p in (ROOT.parent/folder).glob('*results*.json'):
            frozen[str(p.relative_to(ROOT.parent.parent))]=hashlib.sha256(p.read_bytes()).hexdigest()
    dump(ROOT/'input_integrity.json',frozen)
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
