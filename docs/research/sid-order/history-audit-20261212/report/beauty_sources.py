"""Bind the Beauty historical candidate projection to both original releases in their joint ZIP."""
import hashlib,json,sys,time,zipfile,numpy as np
from pathlib import Path
assert __debug__
t=time.monotonic()
zpath,support=map(Path,sys.argv[1:])
def sha(b):return hashlib.sha256(b).hexdigest()
h=support/'beauty-ed-final-20261207/comparison/historical'
obs=json.load(open('report/probe_beauty.json'))
assert sha(zpath.read_bytes())==obs['sha256'] and obs['complete']
res=dict(release=obs['sha256'],python=sys.version,numpy=np.__version__,argv=sys.argv,records={},projection={},candidate_count=0)
z=zipfile.ZipFile(zpath)
def save(name):
 b=z.read(name);p=Path('beauty_extra')/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
 res['records'][name]=sha(b)
 return json.loads(b)
assert sha((h/'arrays.npz').read_bytes())==sha(z.read('A-prime/run/attempt-r1/comparison/arrays.npz'))
for folder,model in [('A-prime','Aprime'),('B','B')]:
 prefix=folder+'/run/'
 save(prefix+'generation/final/generation.json')
 training=save(prefix+'training-r1/rank0.json')
 assert training['status']=='TRAINING_COMPLETE'
 run=save(prefix+'training-result.json')
 assert run['run_commit']==training['run_commit']
 x=np.load(h/'candidates'/(model+'.npz'),allow_pickle=False)
 info=json.loads(str(x['source_receipts']))
 a,b,c,s,o,hh=(x[k] for k in ['user_id','target_item_id','target_sid','sequence_score','sorted_generation_order','input_nonpadding_tokens_sha256'])
 codes=x['generated_token_ids']
 for j,mode in enumerate(x['condition']):
  f=prefix+'generation/final/'+mode+'/'
  save(f+'rank0.json')
  name=f+'predictions.rank0.jsonl'
  seen=set();d=hashlib.sha256()
  with z.open(name) as fp:
   for line in fp:
    d.update(line);r=json.loads(line);i=r['row_idx']
    assert 0<=i<22363 and i not in seen
    seen.add(i)
    assert (a[i],b[i],c[i])==(r['user_id'],r['target_item_id'],r['target'])
    prompt=r['input_token_ids'][-r['input_nonpadding_tokens']:]
    assert hashlib.sha256(json.dumps(prompt,separators=(',',':')).encode()).digest()==hh[j,i].tobytes()
    assert o[j,i].tolist()==r['sorted_generation_order']
    beams=r['candidates']
    assert len(beams)==20 and s[j,i].tolist()==[v['sequence_score'] for v in beams]
    assert codes[j,i].tolist()==[v['generated_token_ids'][:5] for v in beams]
    assert all(k==v['generation_order'] and v['eos_position']==4 and all(u in (0,2) for u in v['generated_token_ids'][5:]) for k,v in enumerate(beams))
  claim,=info[str(mode)]
  assert d.hexdigest()==claim['sha256'] and z.getinfo(name).file_size==claim['bytes'] and len(seen)==claim['rows']==22363
  res['projection'][name]={'sha256':d.hexdigest(),'bytes':z.getinfo(name).file_size,'rows':len(seen)}
  res['candidate_count']+=len(seen)*20
res['seconds']=time.monotonic()-t
print(json.dumps(res,indent=2))
