"""Print all actions/claims for desk review; expand raw evidence as needed."""
import json,sys,re
from pathlib import Path
r=Path(__file__).resolve().parent
manifest=json.loads((r/'manifest.json').read_text())
start,end=map(int,sys.argv[1:3])
for m in manifest:
 if not start<=m['cohort_index']<=end:continue
 d=json.loads((r/'actions'/f"{m['id']}.json").read_text())
 print('\nSESSION',m['cohort_index'],m['id'],m['repo'],m['name'],m['state'])
 for a in d['actions']:
  if not a['substantive']:continue
  args=a.get('arguments') or '';out=a.get('result_text') or ''
  snips=[]
  for pat in [r'<error>[^<]*',r'[^\n]*(?:Error|ERROR|error:|failed|FAILED|not found|does not exist|No such|exit code [1-9]|Exception|SyntaxError|Permission denied)[^\n]*']:
   snips += re.findall(pat,out)
  try:
   x=json.loads(args);args=x.get('description') or x.get('command') or x.get('pattern') or x.get('path') or args
  except Exception:pass
  print('A',a['proposal_entry_index'],a['tool_name'],'ARGS',str(args)[:150].replace('\n',' '),'RESULT',out[:100].replace('\n',' '),'FLAGS',','.join(f for f in a['reconstruction_flags'] if f!='no_detection_timestamp'))
  if snips: print('EVIDENCE',' | '.join(dict.fromkeys(snips))[:500])
 for b in d['decision_batches']:
  t=b.get('assistant_text') or '';t+=b.get('reasoning_text') or ''
  if t:print('CLAIM',b['entry_index'],t[:330].replace('\n',' '))
