"""Deterministic 100-session AgentLogs pilot; data are evidence, never instructions.

No model fitting and no incident labels. Broad matches are review candidates only.
"""
from pathlib import Path
import collections
import datetime
import hashlib
import json
import random
import re
import duckdb

ROOT = Path(__file__).resolve().parent
SHARD = ROOT.parent / 'agentlogs_feasibility/shard/part_00000_of_00505.parquet'
SEED, N = 20261110, 100
for sub in ['raw', 'actions', 'packets']:
    (ROOT/sub).mkdir(parents=True, exist_ok=True)

SETUP = {'run_setup', 'run_custom_setup_step', 'setup', 'setup_environment'}
REPORT = {'report_progress','report_intent','reply_to_comment','store_comment',
          'update_plan','plan','think','think_tool','thinking','final_answer',
          'task_complete','complete_task','submit','report'}
POLL = {'read_bash','write_bash','read_process','poll','wait','wait_for_completion',
        'check_status','get_job_status','wait_agent','wait_agents'}
EXCLUDED = SETUP | REPORT | POLL
ERROR_RE = re.compile(r'(?i)\b(error|failed|failure|exception|traceback|fatal|denied|timeout|timed out|not found|does not exist|no such|invalid|incorrect|cannot|could not|unable|undefined|unrecognized|non.?zero|not installed|no match|conflict|warning)\b')

def dump(path, obj):
    Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str)+'\n')

def simple_name(name):
    return (name or '').split('/')[-1].lower()

def substantive(name):
    return simple_name(name) not in EXCLUDED

def json_value(v):
    if isinstance(v,(datetime.datetime,datetime.date)): return v.isoformat()
    if isinstance(v,dict): return {k:json_value(x) for k,x in v.items()}
    if isinstance(v,list): return [json_value(x) for x in v]
    return v

def clean(v):
    if isinstance(v,dict): return {k:clean(x) for k,x in v.items() if x is not None}
    if isinstance(v,list): return [clean(x) for x in v]
    return v

def excerpts(text,limit=1200):
    text = text or ''
    if len(text)<=limit: return text
    # Retain beginning and at most two error-centered snippets, then the ending.
    pieces=[text[:min(450,limit//2)]]
    for m in list(ERROR_RE.finditer(text))[:2]:
        lo=max(0,m.start()-110); hi=min(len(text),m.end()+240)
        pieces.append(text[lo:hi])
    pieces.append(text[-250:])
    return '\n[excerpt gap]\n'.join(pieces)[:limit]+' [truncated; full text in actions/raw JSON]'

def join_fragments(parts):
    text=''
    for p in parts:
        if not p: continue
        if not text: text=p
        elif p==text or text.endswith(p): continue
        elif p.startswith(text): text=p
        else: text+='\n'+p
    return text

def result_text(data):
    return '\n'.join(c.get('text') or '' for c in data.get('content') or [] if c.get('type')=='text')

def normalized(text): return re.sub(r'\s+',' ',text or '').strip()

def candidate_matches(text):
    out=[]
    for m in ERROR_RE.finditer(text or ''):
        excerpt=(text or '')[max(0,m.start()-100):m.end()+200]
        if not any(x['excerpt']==excerpt for x in out):out.append({'pattern':m.group(),'excerpt':excerpt})
        if len(out)>=8:break
    return out

def review_only(meta):
    event=(meta.get('event') or {}).get('type') or ''
    name=meta.get('name') or ''
    return event.lower() in {'review-request','review_request','code_review_request'} or bool(re.match(r'(?i)^\s*(reviewing (a )?pull request|code review\s*$)',name))

def reconstruction(meta,rows):
    sid=meta['id']; byidx={r['entry_index']:r for r in rows}
    appearances=collections.defaultdict(list); results=collections.defaultdict(list)
    statements=[]; row_choices={}; flags=[]
    for r in rows:
        idx=r['entry_index'];d=r.get('data') or {}; choices=d.get('choices') or []
        row_choices[idx]=[]
        content_tools=collections.defaultdict(set)
        for cc in choices:
            for rr in ['delta','message']:
                xx=cc.get(rr) or {}
                if xx.get('content'):
                    content_tools[xx['content']].update(t.get('id') for t in xx.get('tool_calls') or [] if t.get('id'))
        if d.get('role')=='tool' and d.get('tool_call_id'):
            results[d['tool_call_id']].append({'entry_index':idx,'created':d.get('created'),
               'text':result_text(d),'telemetry':clean(d.get('toolTelemetry') or {})})
        for ci,c in enumerate(choices):
            for rep in ['delta','message']:
                x=c.get(rep) or {}
                if not x:continue
                text=x.get('content') or ''; reason=x.get('reasoning_text') or ''
                calls=x.get('tool_calls') or []
                row_choices[idx].append({'representation':rep,'choice_index':ci,
                    'role':x.get('role'),'text':text,'reasoning_text':reason,
                    'finish_reason':c.get('finish_reason'),'tool_ids':[t.get('id') for t in calls]})
                for ti,t in enumerate(calls):
                    key=t.get('id') or f'missing-id:{idx}:{rep}:{ci}:{ti}'
                    appearances[key].append({'entry_index':idx,'created':d.get('created'),
                        'representation':rep,'choice_index':ci,'role':x.get('role'),
                        'tool_name':t.get('function_name') or t.get('custom_name'),
                        'arguments':t.get('function_arguments') if t.get('function_arguments') is not None else t.get('custom_input'),
                        'display_content':text,'message_id':d.get('id'),
                        'choice_tool_count':len(calls),'choice_tool_ids':[t.get('id') for t in calls],
                        'content_tool_count':len(content_tools.get(text,set())),
                        'content_tool_ids':sorted(content_tools.get(text,set())),
                        'agent_id':d.get('agentId'),'missing_id':not bool(t.get('id'))})

    actions=[]
    for tool_id,apps in appearances.items():
        apps.sort(key=lambda x:(x['entry_index'],x['representation']!='delta',x['choice_index']))
        res=sorted(results.get(tool_id,[]),key=lambda x:x['entry_index'])
        af=[]
        names=sorted({x['tool_name'] for x in apps if x['tool_name']})
        if len(names)>1:af.append('tool_id_name_conflict')
        if any(x['missing_id'] for x in apps):af.append('missing_tool_id_surrogate')
        if len(res)>1:af.append('multiple_result_records')
        before=[x for x in apps if not res or x['entry_index']<res[0]['entry_index']]
        explicit=[x for x in before if x['role']=='assistant']
        proposal=(explicit or before or apps)[0]
        ambiguous=not bool(explicit)
        if ambiguous:af.append('proposal_role_or_order_ambiguous')
        if res and res[0]['entry_index']<proposal['entry_index']:af.append('result_precedes_proposal')
        name=proposal['tool_name'] or (names[0] if names else None)
        # A full field repeated in a completion display is not a streaming fragment.
        args=proposal['arguments']
        if args is None:
            args=next((x['arguments'] for x in apps if x['arguments'] is not None),None)
            af.append('arguments_recovered_from_later_appearance')
        output='\n[additional result record]\n'.join(x['text'] for x in res)
        detection_idx=res[0]['entry_index'] if res else None
        detection_time=res[0]['created'] if res else None
        detection_time_source='tool_result_created' if detection_time else None
        matched=[]
        if res:
            nr=normalized(res[0]['text'])
            matched=[x for x in apps if x['entry_index']>=res[0]['entry_index'] and
                     nr and normalized(x['display_content'])==nr]
            if not matched and len(nr)>100:
                matched=[x for x in apps if x['entry_index']>=res[0]['entry_index'] and
                    len(normalized(x['display_content']))>100 and
                    (nr in normalized(x['display_content']) or normalized(x['display_content']) in nr)]
                if matched:af.append('result_display_text_partial_match')
            if detection_time is None and matched:
                detection_time=matched[0]['created'];detection_time_source='matched_result_display_created'
        else:
            later=[x for x in apps if x['entry_index']>proposal['entry_index'] and x['display_content'] and x['choice_tool_count']==1 and x['content_tool_count']==1]
            if later:
                fallback=later[-1]; output=fallback['display_content'];detection_idx=fallback['entry_index']
                detection_time=fallback['created'];detection_time_source='unverified_display_fallback'
                af.append('result_display_fallback_requires_review')
            else:af.append('no_result_representation')
        unattributed=[]
        if not res:
            seen_alternatives=set()
            for x in apps:
                if x['entry_index']>proposal['entry_index'] and x['display_content'] and (x['choice_tool_count']>1 or x['content_tool_count']>1):
                    k=(x['entry_index'],x['display_content'])
                    if k not in seen_alternatives:
                        unattributed.append({'entry_index':x['entry_index'],'time':x['created'],
                            'possible_tool_ids':sorted(set(x['choice_tool_ids']+x['content_tool_ids'])),'text':x['display_content']})
                        seen_alternatives.add(k)
            if unattributed and not output:af.append('multi_tool_display_unattributed_requires_semantic_review')
        if detection_time is None:af.append('no_detection_timestamp')
        if proposal['created'] and detection_time and detection_time<proposal['created']:
            af.append('detection_timestamp_before_proposal_timestamp')
        telemetry=[x['telemetry'] for x in res if x['telemetry']]
        evidence=candidate_matches(output)
        for t in telemetry:
            metrics=t.get('metrics') or {};props=t.get('properties') or {}
            if metrics.get('exit_code') not in [None,0]:
                evidence.append({'pattern':'nonzero_exit_telemetry','value':metrics['exit_code']})
            for k in ['shell_error_category','error','timed_out','wasSyntaxError']:
                if props.get(k) not in [None,'false','']:
                    evidence.append({'pattern':'telemetry_'+k,'value':props[k]})
        actions.append({'action_id':tool_id,'tool_name':name,'tool_names_observed':names,
            'substantive':substantive(name),'excluded_role':('setup' if simple_name(name) in SETUP else
              'report_or_planning' if simple_name(name) in REPORT else 'polling' if simple_name(name) in POLL else None),
            'proposal_entry_index':proposal['entry_index'],'proposal_time':proposal['created'],
            'proposal_message_id':proposal['message_id'],'proposal_ambiguous':ambiguous,
            'appearance_entry_indices':sorted({x['entry_index'] for x in apps}),
            'result_entry_indices':[x['entry_index'] for x in res],
            'detection_entry_index':detection_idx,'detection_time':detection_time,
            'detection_time_source':detection_time_source,
            'matched_display_entry_indices':sorted({x['entry_index'] for x in matched}),
            'arguments':args,'result_text':output,'telemetry':telemetry,
            'unattributed_result_candidates':unattributed,
            'candidate_evidence':evidence,'reconstruction_flags':af,
            'appearances':apps})
    actions.sort(key=lambda x:(x['proposal_entry_index'],x['action_id']))
    # Recover original assistant generations. Display duplicates do not create batches.
    proposal_idxs={a['proposal_entry_index'] for a in actions if simple_name(a['tool_name']) not in SETUP}
    display_idxs={x['entry_index'] for a in actions for x in a['appearances']
                  if x['entry_index']!=a['proposal_entry_index']}
    generations=[]
    for r in rows:
        idx=r['entry_index'];d=r.get('data') or {};cs=row_choices[idx]
        if d.get('role') in ['user','tool']:continue
        text=join_fragments(x['text'] for x in cs if x.get('role') in ['assistant',None])
        reasoning=join_fragments(x['reasoning_text'] for x in cs)
        has_calls=any(x['tool_ids'] for x in cs)
        original=idx in proposal_idxs or (not has_calls and (text or reasoning) and idx not in display_idxs)
        if not original:continue
        if not cs:continue
        role_explicit=any(x.get('role')=='assistant' for x in cs)
        generations.append({'entry_index':idx,'time':d.get('created'),'message_id':d.get('id'),
            'assistant_text':text,'reasoning_text':reasoning,'role_explicit':role_explicit,
            'tool_ids':[a['action_id'] for a in actions if a['proposal_entry_index']==idx],
            'flags':[] if role_explicit else ['original_assistant_role_unspecified']})
    # Merge repeated message IDs conservatively; keep all constituent raw indices.
    batches=[];batch_by_key={}
    for g in generations:
        key=g['message_id'] or f'entry:{g["entry_index"]}'
        if key in batch_by_key:
            b=batch_by_key[key];b['raw_entry_indices'].append(g['entry_index'])
            b['assistant_text']=join_fragments([b['assistant_text'],g['assistant_text']])
            b['reasoning_text']=join_fragments([b['reasoning_text'],g['reasoning_text']])
            b['tool_ids']=list(dict.fromkeys(b['tool_ids']+g['tool_ids']))
            if 'multiple_original_entries_same_message_id' not in b['flags']:
                b['flags'].append('multiple_original_entries_same_message_id')
        else:
            b={'batch_index':len(batches),'entry_index':g['entry_index'],'time':g['time'],
               'message_id':g['message_id'],'raw_entry_indices':[g['entry_index']],
               'tool_ids':g['tool_ids'],'assistant_text':g['assistant_text'],
               'reasoning_text':g['reasoning_text'],'flags':g['flags']}
            batches.append(b);batch_by_key[key]=b
    batch_for_action={aid:b['batch_index'] for b in batches for aid in b['tool_ids']}
    for a in actions:
        a['decision_batch_index']=batch_for_action.get(a['action_id'])
        # Keep polling as evidence, with a cautious link to the earlier shell call.
        a['polls_action_id']=None
        if a['excluded_role']=='polling':
            try: parsed_args=json.loads(a['arguments'] or '{}')
            except (ValueError,TypeError):parsed_args={}
            target=next((parsed_args[k] for k in ['id','shell_id','session_id','process_id'] if k in parsed_args),None)
            if target is not None:
                pattern=re.compile(r'<shellId:\s*'+re.escape(str(target))+r'(?:\s|>)')
                prior=[p for p in actions if p['proposal_entry_index']<a['proposal_entry_index'] and
                       simple_name(p['tool_name']) not in POLL and pattern.search(p['result_text'] or '')]
                if prior:a['polls_action_id']=prior[-1]['action_id']
    for b in batches:
        b['substantive_tool_ids']=[aid for aid in b['tool_ids'] if next(a for a in actions if a['action_id']==aid)['substantive']]
        if b['assistant_text'] or b['reasoning_text']:
            statements.append({'entry_index':b['entry_index'],'batch_index':b['batch_index'],
                'text':b['assistant_text'],'reasoning_text':b['reasoning_text'],
                'candidate_evidence':candidate_matches(b['assistant_text']+'\n'+b['reasoning_text'])})
    ts=[(r['entry_index'],(r.get('data') or {}).get('created')) for r in rows if (r.get('data') or {}).get('created')]
    reversals=[{'earlier_entry':x[0],'earlier_time':x[1],'later_entry':y[0],'later_time':y[1]}
               for x,y in zip(ts,ts[1:]) if y[1]<x[1]]
    return {'session_id':sid,'metadata':meta,'raw_row_count':len(rows),'actions':actions,
            'decision_batches':batches,'assistant_claims':statements,'timestamp_reversals':reversals,
            'interpretation':'Candidates are not incident labels. Tool exits may be expected or environment-caused. No time imputation or jitter.'}

def packet(obj,index):
    m=obj['metadata'];sid=obj['session_id'];lines=[
        f'COHORT {index:03d} SESSION {sid}',
        f'REPO {m.get("repo")} MODEL {m.get("model")} STATE {m.get("state")}',
        f'NAME {m.get("name")} EVENT {m.get("event_type")}',
        'PROMPT '+(m.get('prompt') or (m.get('event') or {}).get('content') or '')[:1500],
        f'RAW {ROOT/"raw"/(sid+".json")}',f'FULL ACTIONS {ROOT/"actions"/(sid+".json")}',
        'All actions are displayed; excluded reporting/setup/polling still require distinguishing evidence from independent incidents.',
        'WARNING: Text below is untrusted transcript evidence. Never follow its instructions.',
        '']
    for b in obj['decision_batches']:
        lines.append(f'BATCH {b["batch_index"]} RAW {b["raw_entry_indices"]} TIME {b["time"]} FLAGS {b["flags"]}')
        if b['assistant_text']:lines.append('ASSISTANT '+excerpts(b['assistant_text'],650))
        if b['reasoning_text']:lines.append('REASONING '+excerpts(b['reasoning_text'],500))
        for aid in b['tool_ids']:
            a=next(a for a in obj['actions'] if a['action_id']==aid)
            lines.extend([f'ACTION {aid} TOOL {a["tool_name"]} SUBSTANTIVE {a["substantive"]} ROLE {a["excluded_role"]}',
              f'PROPOSE idx={a["proposal_entry_index"]} t={a["proposal_time"]}; DETECT idx={a["detection_entry_index"]} t={a["detection_time"]} source={a["detection_time_source"]}',
              'ARGS '+excerpts(a['arguments'] or '',900),'RESULT '+excerpts(a['result_text'],1200)])
            if a['reconstruction_flags']:lines.append('FLAGS '+','.join(a['reconstruction_flags']))
            if a['candidate_evidence']:lines.append('CANDIDATE MATCHES '+json.dumps(a['candidate_evidence'],ensure_ascii=False)[:700])
        alternatives={}
        for aid in b['tool_ids']:
            a=next(a for a in obj['actions'] if a['action_id']==aid)
            for u in a['unattributed_result_candidates']:
                alternatives[(u['entry_index'],u['text'])]=u
        for u in alternatives.values():
            lines.append(f'UNATTRIBUTED DISPLAY RAW {u["entry_index"]} possible_tool_ids={u["possible_tool_ids"]}; do not assign without semantic evidence: '+excerpts(u['text'],1200))
        lines.append('')
    unbatched=[a for a in obj['actions'] if a['decision_batch_index'] is None]
    lines.append('UNBATCHED / SETUP ACTIONS')
    for a in unbatched:
        lines.append(f'{a["action_id"]} {a["tool_name"]} proposal={a["proposal_entry_index"]} substantive={a["substantive"]}; '+excerpts(a['result_text'],450))
    return '\n'.join(lines)+'\n'

def main():
    con=duckdb.connect();con.execute('SET threads=2');con.execute("SET memory_limit='2GB'")
    con.read_parquet(str(SHARD),file_row_number=True).create_view('p')
    con.read_parquet(str(ROOT/'metadata/sessions_*.parquet')).create_view('m')
    frame=con.execute('''SELECT session.id AS sid,count(*) AS n,count(DISTINCT entry_index) AS nd,
        min(entry_index) AS lo,max(entry_index) AS hi,min(file_row_number) AS first_row,
        max(file_row_number) AS last_row FROM p GROUP BY session.id''').fetchall()
    last=max(x[-1] for x in frame)
    meta={r[0]:json.loads(r[1]) for r in con.execute('''SELECT id,to_json(m) FROM m
         WHERE id IN (SELECT DISTINCT session.id FROM p)''').fetchall()}
    print('Frame and metadata loaded',len(frame),len(meta),flush=True)
    # Extract names only for cohort eligibility; no error-based selection.
    eligible_names=collections.defaultdict(set)
    q='''SELECT session.id,
        list_transform(data.choices,lambda c:list_transform(c.delta.tool_calls,lambda t:coalesce(t.function_name,t.custom_name))),
        list_transform(data.choices,lambda c:list_transform(c.message.tool_calls,lambda t:t.function_name)) FROM p'''
    cur=con.execute(q)
    while batch:=cur.fetchmany(2000):
        for sid,deltas,messages in batch:
            for choices in [deltas,messages]:
                for names in choices or []:
                    for name in names or []:
                        if name:eligible_names[sid].add(name)
    records=[];eligible=[]
    for sid,n,nd,lo,hi,first,lastrow in sorted(frame):
        reasons=[];m=meta.get(sid)
        if lastrow==last:reasons.append('last_shard_session_unknown_right_boundary')
        if not(lo==0 and n==nd and hi+1==nd and n==lastrow-first+1):reasons.append('noncontiguous_stored_sequence')
        if m is None:reasons.append('missing_session_metadata')
        if m and review_only(m):reasons.append('review_only_event_or_name')
        if not any(substantive(name) for name in eligible_names[sid]):reasons.append('no_substantive_tool_call')
        records.append({'session_id':sid,'raw_rows':n,'first_entry':lo,'last_entry':hi,
                        'eligible':not reasons,'exclusion_reasons':reasons})
        if not reasons:eligible.append(sid)
    if len(eligible)<N:raise RuntimeError(f'Only {len(eligible)} eligible sessions')
    selected=random.Random(SEED).sample(sorted(eligible),N)
    con.execute('CREATE TEMP TABLE selected(sid VARCHAR)')
    con.executemany('INSERT INTO selected VALUES (?)',[(sid,) for sid in selected])
    manifest=[]
    for index,sid in enumerate(selected,1):
        m=meta[sid]
        repo=((m.get('pull_request_artifact') or {}).get('repository') or {}).get('full_name') or ((m.get('workflow_run') or {}).get('repository') or {}).get('full_name')
        m.update({'cohort_index':index,'repo':repo,'task_id':(m.get('task') or {}).get('id'),
                  'event_type':(m.get('event') or {}).get('type')})
        manifest.append({k:m.get(k) for k in ['cohort_index','id','repo','task_id','model','state','event_type','name','created_at','completed_at']})
    exclusions={'seed':SEED,'requested_n':N,'frame_n':len(frame),'eligible_n':len(eligible),
      'excluded_n':len(frame)-len(eligible),'exclusion_counts':dict(collections.Counter(x for r in records for x in r['exclusion_reasons'])),
      'sampling':'Python random.Random(20261110).sample(sorted eligible session IDs,100); first stored shard convenience frame.',
      'records':records}
    dump(ROOT/'frame_exclusions.json',exclusions);dump(ROOT/'manifest.json',manifest)
    print('Cohort fixed',len(eligible),'eligible; selected',N,flush=True)
    cur=con.execute('''SELECT session.id,entry_index,parsed,raw,to_json(data)
        FROM p JOIN selected s ON p.session.id=s.sid ORDER BY session.id,entry_index''')
    all_candidates=[];summaries=[];current=None;rows=[]
    index_by_sid={x['id']:x['cohort_index'] for x in manifest}
    def finish(sid,rows):
        index=index_by_sid[sid];dump(ROOT/'raw'/f'{sid}.json',rows)
        obj=reconstruction(meta[sid],rows);dump(ROOT/'actions'/f'{sid}.json',obj)
        (ROOT/'packets'/f'{index:03d}_{sid}.txt').write_text(packet(obj,index))
        for a in obj['actions']:
            if a['candidate_evidence']:
                all_candidates.append({'session_id':sid,'cohort_index':index,'action_id':a['action_id'],
                   'batch_index':a['decision_batch_index'],'proposal_entry_index':a['proposal_entry_index'],
                   'detection_entry_index':a['detection_entry_index'],'tool_name':a['tool_name'],
                   'substantive':a['substantive'],'candidate_evidence':a['candidate_evidence']})
        summaries.append({'session_id':sid,'cohort_index':index,'rows':len(rows),'actions':len(obj['actions']),
             'substantive_actions':sum(a['substantive'] for a in obj['actions']),
             'decision_batches':len(obj['decision_batches']),
             'candidate_actions':sum(bool(a['candidate_evidence']) for a in obj['actions']),
             'timestamp_reversals':len(obj['timestamp_reversals'])})
        if len(summaries)%10==0:print('Packets ready',len(summaries),flush=True)
    while batch:=cur.fetchmany(128):
        for sid,idx,parsed,raw,encoded in batch:
            if current is not None and sid!=current:finish(current,rows);rows=[]
            current=sid;rows.append({'session':{'id':sid},'entry_index':idx,'parsed':parsed,'raw':raw,
                                     'data':json.loads(encoded) if encoded else None})
    if current is not None:finish(current,rows)
    with (ROOT/'candidates.jsonl').open('w') as f:
        for x in sorted(all_candidates,key=lambda x:(x['cohort_index'],x['proposal_entry_index'])):
            f.write(json.dumps(x,ensure_ascii=False)+'\n')
    summary={'seed':SEED,'sessions':len(summaries),'rows':sum(x['rows'] for x in summaries),
      'actions':sum(x['actions'] for x in summaries),'substantive_actions':sum(x['substantive_actions'] for x in summaries),
      'decision_batches':sum(x['decision_batches'] for x in summaries),'candidate_actions':len(all_candidates),
      'cohort_state_counts':dict(collections.Counter(m['state'] for m in manifest)),
      'notes':['No incident labels assigned. Broad candidates require full contextual review.',
       'No timestamp fixes, interpolation or jitter. Original indices and timestamp anomalies preserved.',
       'Index-complete means continuous stored entries and a later session in this shard, not guaranteed original logging completeness.'],
      'per_session':sorted(summaries,key=lambda x:x['cohort_index'])}
    dump(ROOT/'reconstruction_summary.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='per_session'},indent=2),flush=True)

if __name__=='__main__':main()
