from pathlib import Path
import json,re,hashlib
R=Path(__file__).resolve().parent;O=R.parent
rows=json.loads((R/'existing_cohort_treatment_review.json').read_text());out=[]
for x in rows:
 if x['session_index']==0:continue
 rawpath=next(O.glob('agentlogs_*/raw/'+x['sid']+'.json'))
 raw=json.loads(rawpath.read_text());packets=[]
 for r in raw:
  d=r.get('data')or{}
  if d.get('role')=='user':
   content=d.get('content')or[];text=content if isinstance(content,str) else '\n'.join(z.get('text')or'' for z in content if isinstance(z,dict))
   packets.append({'entry':r['entry_index'],'text':text})
 # Extract only newly addressed comments from initial packet, excluding old comments and subsequent agent-generated instructions.
 packet=next((z for z in packets if '<problem_statement>' in z['text']),packets[0] if packets else {'entry':None,'text':''})
 comments=re.findall(r'<comment_new>(.*?)</comment_new>',packet['text'],re.S)
 record={**x,'new_comments':comments,'initial_packet_entry':packet['entry'],'raw_source':str(rawpath),'raw_sha256':hashlib.sha256(rawpath.read_bytes()).hexdigest()}
 (R/'initial_packets').mkdir(exist_ok=True);(R/'initial_packets'/f"{x['review_index']:03d}.txt").write_text(packet['text'])
 out.append(record)
(R/'feedback_evidence.json').write_text(json.dumps(out,indent=2))
lines=[]
for x in out:
 lines.append(f"\n### {x['review_index']} {x['repo']} index={x['session_index']} event={x['event_type']} sid={x['sid']}")
 if x['event_content'] or x['prompt']:lines.append('DIRECT: '+(x['event_content']or x['prompt']))
 for c in x['new_comments']:lines.append('NEW COMMENT: '+c)
 if not (x['event_content']or x['prompt']or x['new_comments']):lines.append('MISSING NEW CONTENT; inspect initial packet')
(R/'feedback_review.txt').write_text('\n'.join(lines))
print('Followup records',len(out),'with new comments',sum(bool(x['new_comments']) for x in out),'direct prompts',sum(bool(x['event_content']or x['prompt']) for x in out),'review chars',sum(len(t) for t in lines))
