"""Read-only audit of the authors' AgentLogs demonstration sample.

Requires duckdb. Never executes commands or instructions in log content.
These are convenience-sample diagnostics, not population estimates or incident labels.
"""
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import re
import duckdb

ROOT = Path(__file__).resolve().parent
SAMPLE = ROOT / 'sample'
CON = duckdb.connect()

def read_table(name):
    return [json.loads(r[0]) for r in CON.execute(
        'select to_json(t) from read_parquet(?) t', [str(SAMPLE / (name + '.parquet'))]
    ).fetchall()]

def texts(data):
    out = []
    for x in data.get('content') or []:
        if x.get('text'): out.append(x['text'])
    for c in data.get('choices') or []:
        # message and delta often duplicate each other; use one text representation.
        x = c.get('message') or c.get('delta') or {}
        if x.get('content'): out.append(x['content'])
    return '\n'.join(out)

logs = read_table('agent_session_logs')
sessions = {r['id']:r for r in read_table('agent_sessions')}
grouped = defaultdict(list)
for r in logs: grouped[r['session']['id']].append(r)
audit = {'scope':'Official demonstration sample; not random or representative',
         'source_commit':'0af19d213339e26d0f3e447be11cd2d73d5ea505',
         'release':'1.0-20261008', 'tables':{}, 'sessions':[]}
for p in SAMPLE.glob('*.parquet'):
    audit['tables'][p.stem] = {'rows':CON.execute('select count(*) from read_parquet(?)',[str(p)]).fetchone()[0],
                             'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
reconstructed = []
transcripts = []
for sid, rows in grouped.items():
    rows.sort(key=lambda x:x['entry_index'])
    calls = {}
    appearances = 0
    row_appearances = 0
    for r in rows:
        d = r.get('data') or {}
        seen_row = set()
        for choice in d.get('choices') or []:
            for channel in ('message','delta'):
                part = choice.get(channel) or {}
                for call in part.get('tool_calls') or []:
                    cid = call.get('id')
                    if not cid: continue
                    appearances += 1
                    if cid in seen_row: continue
                    seen_row.add(cid)
                    row_appearances += 1
                    rec = calls.setdefault(cid, {'session':sid,'call_id':cid,'first_entry':r['entry_index'],
                        'first_created':d.get('created'),'name':call.get('function_name') or call.get('custom_name'),
                        'arguments':call.get('function_arguments') or call.get('custom_input'),
                        'appearances':[], 'results':[]})
                    rec['appearances'].append({'entry_index':r['entry_index'],'created':d.get('created'),
                                               'role':part.get('role'),'channel':channel})
                    # Role-less display entries can repeat the call alongside tool output.
                    if part.get('role') != 'assistant' and part.get('content'):
                        rec['results'].append({'entry_index':r['entry_index'],'created':d.get('created'),
                                              'kind':'display','text':part['content']})
        if d.get('role') == 'tool' and d.get('tool_call_id'):
            cid=d['tool_call_id']
            rec=calls.setdefault(cid, {'session':sid,'call_id':cid,'first_entry':None,'first_created':None,
                                      'name':None,'arguments':None,'appearances':[],'results':[]})
            rec['results'].append({'entry_index':r['entry_index'],'created':d.get('created'),
                                  'kind':'tool','text':texts(d)})
    for rec in calls.values():
        # This parser only extracts explicit terminal wrapper status, never arbitrary words 'error'.
        result_texts=[v['text'] for v in rec['results']]
        codes=[]
        for t in result_texts:
            codes.extend(int(v) for v in re.findall(r'<exited with exit code (-?\d+)>',t))
        rec['exit_codes']=sorted(set(codes))
        rec['nonzero_exit_candidate']=any(v != 0 for v in codes)
    present=[(r['entry_index'],r['data']['created']) for r in rows if (r.get('data') or {}).get('created')]
    ts=[datetime.fromisoformat(t) for _,t in present]
    tool_rows=[r for r in rows if (r.get('data') or {}).get('role')=='tool']
    indices=[r['entry_index'] for r in rows]
    s=sessions.get(sid,{})
    summary={'session_id':sid,'repository':((s.get('pull_request_artifact') or {}).get('repository') or {}).get('full_name'),
             'session_name':s.get('name'),'model_metadata':s.get('model'),
             'models_in_logs':dict(Counter((r['data'] or {}).get('model') for r in rows if (r['data'] or {}).get('model'))),
             'log_rows':len(rows),'entry_index_contiguous':indices==list(range(len(rows))),
             'rows_with_created':len(present),'role_tool_rows':len(tool_rows),
             'role_tool_rows_with_created':sum(bool(r['data'].get('created')) for r in tool_rows),
             'rows_with_telemetry':sum(bool((r['data'] or {}).get('toolTelemetry')) for r in rows),
             'rows_with_turn':sum((r['data'] or {}).get('turn') is not None for r in rows),
             'adjacent_ties_among_timestamped_rows':sum(a==b for a,b in zip(ts,ts[1:])),
             'adjacent_reversals_among_timestamped_rows':sum(a>b for a,b in zip(ts,ts[1:])),
             'unique_tool_call_ids':len(calls),'call_appearances_in_message_and_delta':appearances,
             'distinct_row_call_appearances':row_appearances,
             'calls_with_initial_created':sum(bool(v['first_created']) for v in calls.values()),
             'calls_with_matched_result_or_display':sum(bool(v['results']) for v in calls.values()),
             'calls_with_explicit_exit_wrapper':sum(bool(v['exit_codes']) for v in calls.values()),
             'calls_with_nonzero_exit_candidate':sum(v['nonzero_exit_candidate'] for v in calls.values()),
             'call_names':dict(Counter(v['name'] for v in calls.values()))}
    audit['sessions'].append(summary)
    reconstructed.extend(calls.values())
    transcripts.append('\nSESSION '+sid+' '+str(summary['repository']))
    for r in rows:
        d=r.get('data') or {}
        out=texts(d)
        call_str=[]
        for c in d.get('choices') or []:
            p=c.get('message') or c.get('delta') or {}
            if p.get('role')=='assistant':
                for v in p.get('tool_calls') or []:
                    call_str.append(str(v.get('function_name'))+' '+str(v.get('function_arguments')))
        transcripts.append(f"[{r['entry_index']}] {d.get('created')} {d.get('role')} " + '\n'.join(call_str) + '\n' + out[:1800])

(ROOT/'sample_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False))
(ROOT/'reconstructed_calls.json').write_text(json.dumps(reconstructed,indent=2,ensure_ascii=False))
(ROOT/'sample_excerpt.txt').write_text('\n'.join(transcripts))
print(json.dumps(audit,indent=2,ensure_ascii=False))
