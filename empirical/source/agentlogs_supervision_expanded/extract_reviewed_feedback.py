from pathlib import Path
import json,re,hashlib,collections
O=Path(__file__).resolve().parent.parent; R=Path(__file__).resolve().parent
old={x['sid']:x for x in json.loads((O/'agentlogs_supervision_study/treatment_annotations.json').read_text())}
metas={x['id']:x for x in json.loads((O/'agentlogs_supervision_study/local_metadata.json').read_text())}
sids=set(p.stem for d in ['agentlogs_pilot','agentlogs_expanded_withinrepo','agentlogs_expansion_v2'] for p in (O/d/'annotations').glob('*.json'))
rows=[];(R/'feedback_packets').mkdir(exist_ok=True)
for sid in sorted(sids):
 m=metas.get(sid)
 if not m or m['session_index']==0:continue
 rawpath=next(O.glob('agentlogs_*/raw/'+sid+'.json'));raw=json.loads(rawpath.read_text());packets=[]
 for r in raw:
  d=r.get('data')or{}
  if d.get('role')=='user':
   content=d.get('content')or[];text=content if isinstance(content,str) else '\n'.join(z.get('text')or'' for z in content if isinstance(z,dict));packets.append({'entry':r['entry_index'],'text':text})
 packet=next((z for z in packets if '<problem_statement>' in z['text']),packets[0] if packets else {'entry':None,'text':''})
 comments=re.findall(r'<comment_new>(.*?)</comment_new>',packet['text'],re.S)
 e=m.get('event')or{}
 x=dict(sid=sid,repo=m['repo'],task=m['task']['id'],session_index=m['session_index'],event_type=e.get('type'),event_content=e.get('content'),prompt=m.get('prompt'),user=m.get('user'),new_comments=comments,initial_packet_entry=packet['entry'],raw_source=str(rawpath),raw_sha256=hashlib.sha256(rawpath.read_bytes()).hexdigest())
 if sid in old:x=old[sid]
 else:x['expanded_review_index']=len([z for z in rows if 'expanded_review_index'in z])+1
 (R/'feedback_packets'/f'{sid}.txt').write_text(packet['text']);rows.append(x)
(R/'feedback_evidence_reviewed.json').write_text(json.dumps(rows,indent=2))
new=[x for x in rows if 'expanded_review_index'in x]
for a in range(0,len(new),20):
 lines=[]
 for x in new[a:a+20]:
  lines.append(f"\n### {x['expanded_review_index']} {x['repo']} index={x['session_index']} event={x['event_type']} sid={x['sid']}")
  if x['event_content']or x['prompt']:lines.append('DIRECT: '+(x['event_content']or x['prompt']))
  for c in x['new_comments']:lines.append('NEW COMMENT: '+c)
  if not(x['event_content']or x['prompt']or x['new_comments']):lines.append('MISSING NEW CONTENT; inspect initial packet')
 (R/f'feedback_review_new_{a//20:02d}.txt').write_text('\n'.join(lines))
print('Annotated session filenames',len(sids),'followups',len(rows),'old',len(rows)-len(new),'new',len(new),'missingmetadata',len(sids-set(metas)))
