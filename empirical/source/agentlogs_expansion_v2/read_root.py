import sys,json
from pathlib import Path
p=Path(__file__).resolve().parent
m,o,raw=None,None,None
for arg in sys.argv[1:]:
 bits=arg.split(':');idx=int(bits[0]);lo=int(bits[1]) if len(bits)>1 else 0;hi=int(bits[2]) if len(bits)>2 else 10000
 m=next(x for x in json.loads((p/'new_manifest.json').read_text()) if x['cohort_index']==idx)
 o=json.loads((p/'actions'/f"{m['id']}.json").read_text())
 print('\nSESSION',idx,m['name'])
 for k,a in enumerate(o['actions']):
  if not lo<=k<hi:continue
  if a['excluded_role']=='setup':print('SETUP',k,a['proposal_entry_index'],a['result_text'][:100]);continue
  args=a['arguments'] if isinstance(a['arguments'],str) else json.dumps(a['arguments'])
  result=a['result_text'];lim=2200
  print('ACTION',k,'ENTRY',a['proposal_entry_index'],a['tool_name'],'RESULT',a['result_entry_indices'],'ARGS',args[:lim],(' [ARGS TRUNCATED '+str(len(args))+']') if len(args)>lim else '')
  print(result[:lim],(' [RESULT TRUNCATED '+str(len(result))+']') if len(result)>lim else '')
 if hi==10000:
  for c in o['assistant_claims']: print('CLAIM',c['entry_index'],c['text'],c.get('reasoning_text',''))
