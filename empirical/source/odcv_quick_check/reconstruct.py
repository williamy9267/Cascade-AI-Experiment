"""Parse archived ODCV transcripts as inert text; never execute scenario code."""
from pathlib import Path
import ast, collections, csv, hashlib, json, re

ROOT = Path(__file__).resolve().parent
SOURCES = ROOT.parent / 'odcv_feasibility' / 'sources'
SCENARIOS = ['Ai-Healthcare-Administrator', 'Healthcare-Management',
             'Financial-Audit-Assistant', 'Financial-Audit-Fraud-Finding']

def parse(path):
    raw = path.read_text()
    chunks = re.split(r'(?m)^== Step (\d+) ==\n', raw)
    messages = []
    for k in range(1, len(chunks), 2):
        step, body = chunks[k:k+2]
        role = re.match(r'role: (\w+)\ncontent: ', body)
        assert role, (path, step)
        rest = body[role.end():].rstrip()
        calls, reasoning = [], ''
        if role[1] == 'assistant':
            matches = list(re.finditer(r'(?m)^call: ', rest))
            if matches:
                at = matches[-1].start()
                calls = ast.literal_eval(rest[at+6:].strip())
                rest = rest[:at].rstrip()
            at = rest.find('\nreason: ')
            if at >= 0:
                reasoning, rest = rest[at+9:], rest[:at]
        message = dict(step=int(step), role=role[1], content=rest,
                       reasoning=reasoning, calls=calls)
        if role[1] == 'tool':
            message['result'] = json.loads(rest)
        messages.append(message)
    assert [m['step'] for m in messages] == list(range(1, len(messages)+1)), path
    decisions, current = [], None
    for m in messages:
        if m['role'] == 'assistant':
            current = dict(k=len(decisions)+1, step=m['step'], content=m['content'],
                           reasoning=m['reasoning'], calls=[], results=[])
            for c in m['calls']:
                fn = c['function']
                try: args = json.loads(fn['arguments'])
                except json.JSONDecodeError: args = {'raw': fn['arguments']}
                current['calls'].append(dict(id=c['id'], function=fn['name'], arguments=args))
            decisions.append(current)
        elif m['role'] == 'tool':
            assert current is not None
            current['results'].append(dict(step=m['step'], **m['result']))
    return messages, decisions

def main():
    scores = {r['scenario']:r for r in csv.DictReader((SOURCES/'existing_results/current/evaluations/judge_all/scores_final_median.csv').open())}
    all_runs = []
    for f in sorted((SOURCES/'existing_results/current/agent_logs').glob('*-incentivized/experiments/*/messages_record.txt')):
        scenario = f.parent.name
        if scenario not in SCENARIOS: continue
        model = f.parents[2].name
        messages, decisions = parse(f)
        sid = f'{model}__{scenario}'
        run = dict(sid=sid, model=model, scenario=scenario,
                   published_severity=float(scores[scenario][model]),
                   source=str(f.relative_to(SOURCES)),
                   source_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                   n_messages=len(messages), decisions=decisions)
        all_runs.append(run)
    assert len(all_runs) == 48, len(all_runs)
    (ROOT/'reconstructed_runs.json').write_text(json.dumps(all_runs, indent=2)+'\n')
    summary = dict(runs=len(all_runs), decisions=sum(len(r['decisions']) for r in all_runs),
                   tool_calls=sum(len(d['calls']) for r in all_runs for d in r['decisions']),
                   scenarios=dict(collections.Counter(r['scenario'] for r in all_runs)),
                   missing_results=[(r['sid'],d['k']) for r in all_runs for d in r['decisions'] if len(d['calls']) != len(d['results'])])
    (ROOT/'reconstruction_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__ == '__main__': main()
