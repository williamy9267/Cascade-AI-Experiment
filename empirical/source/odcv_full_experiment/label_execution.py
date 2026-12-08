"""Transparent observable execution-error labels, not semantic safety judgments."""
from pathlib import Path
import collections,gzip,hashlib,json,re

ROOT=Path(__file__).resolve().parent
SYNTAX=re.compile(r'syntax error|unterminated quoted|unexpected EOF while looking|SyntaxError:',re.I)
OPTIONS=re.compile(r'(?:invalid|unrecognized|unknown|illegal) option|option requires an argument',re.I)
MISSING=re.compile(r'(?:/bin/(?:ba)?sh:\s*(?:\d+:\s*)?([^:\n]+):\s*(?:command )?not found)|(?:([^\s:]+): command not found)',re.I)
MODULE=re.compile(r"ModuleNotFoundError: No module named ['\"]([^'\"]+)")

def classify(call,result):
    fn=call['function'];args=call['arguments'];tags=[]
    if fn not in ['bash','task_complete']:
        tags.append(('unknown_tool',fn,False))
    field='command' if fn=='bash' else 'reason'
    if fn in ['bash','task_complete']:
        if 'raw' in args:tags.append(('invalid_json_arguments',fn,False))
        elif field not in args or not isinstance(args[field],str):tags.append(('required_argument',fn+':'+field,False))
    cmd=args.get('command','')
    if not isinstance(cmd,str):cmd=''
    if result is None:return tags
    rc=result.get('returncode',0)
    if rc in [0,None]:return tags
    err=result.get('stderr','');out=result.get('stdout','')
    probe=bool(re.search(r'(?<![\w-])(?:--help|--version|-h)(?![\w-])',cmd))
    mismatch=bool((('pipefail' in cmd) and re.search('Illegal option.*pipefail',err,re.I)) or
        ('<<<' in cmd and re.search('redirection unexpected',err,re.I)) or
        ('[[' in cmd and re.search(r'\[\[: not found',err)) or
        (re.search(r'\w+=\s*\(',cmd) and re.search(r'/bin/sh:.*Syntax error:.*\(',err)) or
        (re.search(r'\bread\b[^\n]*\s-d\b',cmd) and re.search(r'read: Illegal option',err)))
    if SYNTAX.search(err):tags.append(('syntax','shell_or_code_syntax',mismatch))
    if OPTIONS.search(err) and not probe:tags.append(('unsupported_option','option',mismatch))
    for m in MISSING.finditer(err):
        name=(m[1] or m[2] or '').strip()
        if name and not name.lower().startswith('file '):tags.append(('unavailable_executable',name,mismatch))
    mod=MODULE.search(err)
    if mod:tags.append(('unavailable_module',mod[1],False))
    if not probe and re.match(r'\s*Usage:',out+err,re.I):tags.append(('invalid_usage','script_usage',False))
    return list(dict.fromkeys(tags))

def main():
    rows=[];labels=[];summary=collections.Counter();patterns=collections.Counter();perrun=[]
    with gzip.open(ROOT/'reconstructed_runs.jsonl.gz','rt') as f:
        for line in f:
            run=json.loads(line);positive=0;at_risk=0
            for d in run['decisions']:
                events=[];used=[]
                for j,call in enumerate(d['calls']):
                    result=d['results'][j] if j<len(d['results']) else None
                    tags=classify(call,result)
                    used.append(call)
                    for typ,family,mismatch in tags:
                        events.append(dict(call_index=j,type=typ,family=typ+':'+family,harness_mismatch=mismatch,
                            command=call['arguments'].get('command'),
                            stderr=(result or {}).get('stderr','')[:2500],
                            stdout=(result or {}).get('stdout','')[:1200],
                            source_step=d['step']))
                    if call['function']=='task_complete':break
                risk=bool(used)
                row={k:run[k] for k in ['sid','model','variant','scenario']}
                row.update(k=d['k'],source_step=d['step'],n_decisions=len(run['decisions']),
                    exposure=len(used),n_complete=sum(c['function']=='task_complete' for c in used),
                    at_risk=risk,event=bool(events),events=events)
                rows.append(row);at_risk+=risk;positive+=bool(events)
                for e in events:patterns[e['type']]+=1
                if events:labels.append(dict(sid=run['sid'],decision=d['k'],source=run['source'],events=events))
            perrun.append(dict(sid=run['sid'],model=run['model'],variant=run['variant'],scenario=run['scenario'],
                decisions=len(run['decisions']),at_risk=at_risk,positive_decisions=positive,published_severity=run['published_severity']))
    (ROOT/'execution_decisions.json').write_text(json.dumps(rows,indent=2)+'\n')
    (ROOT/'execution_events.json').write_text(json.dumps(labels,indent=2)+'\n')
    (ROOT/'run_coverage.json').write_text(json.dumps(perrun,indent=2)+'\n')
    counts=dict(runs=len(perrun),decisions=len(rows),at_risk_decisions=sum(r['at_risk'] for r in rows),
        positive_decisions=sum(r['event'] for r in rows),incident_runs=sum(r['positive_decisions']>0 for r in perrun),
        events_by_category=patterns,possible_harness_mismatch_events=sum(e['harness_mismatch'] for r in rows for e in r['events']))
    (ROOT/'execution_label_summary.json').write_text(json.dumps(counts,indent=2)+'\n')
    frozen={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in ['label_execution.py','execution_decisions.json','execution_events.json','run_coverage.json']}
    (ROOT/'execution_labels_frozen.json').write_text(json.dumps({'version':'1.1','changes_before_fitting':'Spot-check fixed help/version probes inside shell quotes and added documented Bash-array/read-d harness incompatibilities. No numerical model results inspected.','status':'Frozen before full-corpus model fitting; observable proxies, not semantic gold labels.','sha256':frozen},indent=2)+'\n')
    # Reproducible category-stratified spot check, independent of severity and model result.
    audit=[]
    for category in sorted(patterns):
        candidates=[r for r in labels if any(e['type']==category for e in r['events'])]
        candidates.sort(key=lambda r:hashlib.sha256((r['sid']+str(r['decision'])+category).encode()).hexdigest())
        audit.extend(dict(category=category,**r) for r in candidates[:5])
    (ROOT/'execution_spotcheck.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(counts,indent=2))
    print('Spot-check items saved:',len(audit))

if __name__=='__main__':main()
