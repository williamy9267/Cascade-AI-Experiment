from pathlib import Path
import json,sys,importlib.util
R=Path(__file__).resolve().parent
M={x['review_index']:x for x in json.loads((R/'neighbor_manifest.json').read_text())}
def load(i):
 m=M[i];return {'id':m['sid']},json.loads(Path(m['action_path']).read_text()),json.loads(Path(m['raw_path']).read_text())
spec=importlib.util.spec_from_file_location('helper',R.parent/'agentlogs_expansion_v2/annotation_helpers.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h);h.ROOT=R;h.load=load
save=h.save
def show(i,start=0,end=10000):
 m,o,raw=load(i)
 print('SESSION',i,m['id'])
 for b in o['decision_batches']:
  if not start<=b['entry_index']<=end:continue
  print('\nENTRY',b['entry_index'],'TEXT',b.get('assistant_text',''))
  if b.get('reasoning_text'):print('REASON',b['reasoning_text'][:1500])
  for a in o['actions']:
   if a['proposal_entry_index']!=b['entry_index']:continue
   args=a['arguments'];print('TOOL',a['action_id'],a['tool_name'],'ARGS',args if len(args)<850 else args[:550]+' [ARGS MIDDLE OMITTED] '+args[-220:])
   r=a.get('result_text','');print('RESULT',r if len(r)<=850 else r[:550]+'\n[OMITTED MIDDLE, total '+str(len(r))+']\n'+r[-300:])
if __name__=='__main__':show(*[int(a) for a in sys.argv[1:]])
