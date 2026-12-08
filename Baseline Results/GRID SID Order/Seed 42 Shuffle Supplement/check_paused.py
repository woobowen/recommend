import json, hashlib, datetime
from pathlib import Path
base=Path('/home/jcy/GRID_wmh_Qwen_TIGER_20261009/experiments/strict_shuffle2_20261207/attempt-v3')
result={}
for mode in ('causal','bidirectional'):
 root=base/'formal'/('letter-'+mode)
 progress=json.loads((root/'progress.json').read_text())
 rows=0
 receipts=[]
 for count,p in enumerate(sorted((root/'shuffle2_nonidentity').glob('part-*.json'))):
  assert p.name==f'part-{count:05d}.json'
  raw=p.read_bytes()
  records=json.loads(raw)
  assert len(records)==100
  for record in records:
   assert record['row']==rows and len(record['scores'])==20
   rows+=1
  receipts.append(dict(name=p.name,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw)))
 assert rows>=progress['done'] and rows-progress['done']<=100
 result[mode]=dict(rows=rows, progress=progress,parts=receipts)
print(json.dumps(dict(time=datetime.datetime.now().astimezone().isoformat(), attempt=str(base), modes=result)))
