import sys,json
from pathlib import Path
p=Path(__file__).resolve().parent
for arg in sys.argv[1:]:
 b=arg.split(':');idx=int(b[0]);lo=int(b[1]) if len(b)>1 else 0;hi=int(b[2]) if len(b)>2 else 10000
 m=next(x for x in json.loads((p/'new_manifest.json').read_text()) if x['cohort_index']==idx);o=json.loads((p/'actions'/f"{m['id']}.json").read_text());print('SESSION',idx,m['name'])
 for k,a in enumerate(o['actions']):
  if not lo<=k<hi or a['excluded_role']=='setup':continue
  args=a['arguments'];s=args if isinstance(args,str) else json.dumps(args);r=a['result_text']
  print('ACTION',k,'ENTRY',a['proposal_entry_index'],a['tool_name'],'RESULT',a['result_entry_indices'],'ARGS',s[:1200],f'...argschars{len(s)}' if len(s)>1200 else '')
  if len(r)>1000:print(r[:550],f'...resultchars{len(r)}...',r[-250:])
  else:print(r)
