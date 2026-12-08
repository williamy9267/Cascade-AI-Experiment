"""Inventory every release log shard using only session IDs and entry indices.
Range reads never execute or interpret commands from archived logs.
"""
from pathlib import Path
import io,json,urllib.request,hashlib,time,concurrent.futures
import pyarrow.parquet as pq
import pyarrow as pa
R=Path(__file__).resolve().parent
class Remote(io.RawIOBase):
 def __init__(self,url,size):self.url=url;self.size=size;self.pos=0;self.bytes=0
 def readable(self):return True
 def seekable(self):return True
 def tell(self):return self.pos
 def seek(self,offset,whence=0):
  self.pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
  return self.pos
 def read(self,n=-1):
  if n<0:n=self.size-self.pos
  n=min(n,self.size-self.pos)
  if n<=0:return b''
  start=self.pos;end=start+n-1
  req=urllib.request.Request(self.url,headers={'Range':f'bytes={start}-{end}'})
  for attempt in range(4):
   try:
    with urllib.request.urlopen(req,timeout=60) as r:
     cr=r.headers.get('Content-Range','')
     if not cr.startswith(f'bytes {start}-{end}/'):raise RuntimeError(f'Range not honored: {r.status} {cr}')
     data=r.read(n+1)
    if len(data)!=n:raise RuntimeError('Unexpected range size')
    self.pos+=n;self.bytes+=n;return data
   except Exception:
    if attempt==3:raise
    time.sleep(1+attempt)
def one(x):
 name=Path(x['path']).stem;out=R/'release_index'/f'{name}.parquet';audit=out.with_suffix('.json')
 if out.exists() and audit.exists():return json.loads(audit.read_text())
 f=Remote('https://huggingface.co/datasets/risenlab/agentlogs/resolve/1.0-20261008/'+x['path'],x['size'])
 pf=pq.ParquetFile(f);table=pf.read(columns=['session.id','entry_index'],use_threads=False)
 ids=table.column('session').combine_chunks().field('id').to_pylist();ix=table.column('entry_index').to_pylist()
 from collections import defaultdict
 d=defaultdict(list)
 for s,i in zip(ids,ix):d[s].append(i)
 rows=[{'sid':s,'n':len(v),'n_distinct':len(set(v)),'lo':min(v),'hi':max(v)} for s,v in d.items()]
 out.parent.mkdir(exist_ok=True);pq.write_table(pa.Table.from_pylist(rows),out)
 result={'file':x['path'],'sessions':len(rows),'rows':len(ids),'remote_bytes':f.bytes,'first_sid':ids[0],'last_sid':ids[-1],'file_bytes':x['size']};audit.write_text(json.dumps(result,indent=2));return result
if __name__=='__main__':
 import sys
 files=json.loads((R/'release_log_files.json').read_text());files=files[:int(sys.argv[1])] if len(sys.argv)>1 else files
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
  for i,r in enumerate(pool.map(one,files),1):print(i,r,flush=True)
