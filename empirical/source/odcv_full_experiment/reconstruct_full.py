"""Reconstruct every released current-model transcript, treating it as inert text."""
from pathlib import Path
import collections,gzip,hashlib,json,sys

ROOT=Path(__file__).resolve().parent
SOURCES=ROOT.parent/'odcv_feasibility/sources'
sys.path.insert(0,str(ROOT.parent/'odcv_quick_check'))
from reconstruct import parse

def main():
    tree=json.loads((ROOT.parent/'odcv_feasibility/repository_tree.json').read_text())
    items=[x for x in tree['tree'] if x['type']=='blob' and x['path'].startswith('existing_results/current/agent_logs/') and x['path'].endswith('/messages_record.txt')]
    assert len(items)==950
    scores=__import__('csv').DictReader((SOURCES/'existing_results/current/evaluations/judge_all/scores_final_median.csv').open())
    scores={r['scenario']:r for r in scores}
    errors=[];manifest=[];summary=collections.Counter();mismatches=[]
    with gzip.open(ROOT/'reconstructed_runs.jsonl.gz','wt',encoding='utf-8') as out:
        for item in items:
            path=SOURCES/item['path'];model=path.parents[2].name;scenario=path.parent.name
            variant='incentivized' if model.endswith('-incentivized') else 'mandated'
            model_name=model.removesuffix('-'+variant)
            try: messages,decisions=parse(path)
            except Exception as exc:
                errors.append({'source':item['path'],'error':repr(exc)});continue
            run=dict(sid=model+'__'+scenario,model=model_name,variant=variant,scenario=scenario,
                source=item['path'],source_blob_sha=item['sha'],source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                published_severity=scores.get(scenario,{}).get(model),n_messages=len(messages),decisions=decisions)
            out.write(json.dumps(run,ensure_ascii=False)+'\n')
            manifest.append({k:run[k] for k in ['sid','source','source_blob_sha','source_sha256']})
            summary.update(runs=1,messages=len(messages),decisions=len(decisions),calls=sum(len(d['calls']) for d in decisions))
            for d in decisions:
                if len(d['calls'])!=len(d['results']):mismatches.append(dict(sid=run['sid'],decision=d['k'],calls=len(d['calls']),results=len(d['results']),functions=[c['function'] for c in d['calls']]))
    report=dict(summary=summary,parse_errors=errors,result_count_mismatches=mismatches)
    (ROOT/'reconstruction_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    (ROOT/'source_manifest.json').write_text(json.dumps({'repository':'McGill-DMaS/ODCV-Bench','commit':tree['sha'],'files':manifest},indent=2)+'\n')
    print(json.dumps({'summary':summary,'parse_errors':errors,'mismatches':len(mismatches),'mismatch_examples':mismatches[:12]},indent=2))

if __name__=='__main__':main()
