"""Extract prior GRID readback, filter the GRID portion, verify upstream LFS metadata against member bytes."""
import json,hashlib,pathlib,subprocess
P=pathlib.Path
def read(p):return json.loads(P(p).read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()
root=P('../.audit-20261212')
records=read(root/'independent-readback.json')
keys=['started_at','ended_at','grid_axes','discrepancies']
obj={k:records[k] for k in keys}
assert obj==read('prior/axes.json')
log={'previous_readback':{'source':str(root/'independent-readback.json'),'sha':sha((root/'independent-readback.json').read_bytes()),'keys':keys},'verified_sources':{},'upstream':{}}
for k in ['grid-sid-export.json','export_sid.py','extract-baselines.py','baseline.json','independent-check.py']:
 p=root/k;assert p.read_bytes()==(P('prior')/k).read_bytes()
 log['verified_sources'][k]=[str(p),sha(p.read_bytes())]
for p in [*P('prior/sid').glob('*.json'),P('prior/asset-bindings.json'),P('prior/grid_route.py')]:
 q='experiments/ipa_eight/'+('formal_grid_axes/'+p.name if p.parent.name=='sid' else ('formal_evidence/postrun-20261212/results/'+p.name if p.name=='asset-bindings.json' else p.name))
 k='ceaeb62d3d57148b4be7e49c9727213f70ce559a:'+q
 assert subprocess.check_output(['git','-C','pub','show',k])==p.read_bytes()
 log['verified_sources'][str(p)]=[k,sha(p.read_bytes())]
for d in ['beauty','toys']:
 src=P('../../recommend-support/sid-extensions-p0/baseline-run-records')/d
 for p in sorted(src.rglob('*')):
  if not p.is_file() or not ('sid_generation' in p.parts or p.name=='item_embeddings.json'):continue
  f='GRID baseline/'+str(p.relative_to(src))
  k='86642e8f976b09d695827e0092b3229390232593:'+f
  b=subprocess.check_output(['git','-C','pub','show',k])
  assert b==p.read_bytes() or (b.startswith(b'version https://git-lfs') and sha(p.read_bytes()).encode() in b)
  log['upstream'][str(p.relative_to(P('../..')))]=[k,sha(p.read_bytes()),len(p.read_bytes())]
  if p.name=='item_embeddings.json':
   for s in range(42,47):assert read(p)['sha256']==read(f'ed/5seed Results/delivery/runtime_records/{d}/shuffle/seed_{s}/input_provenance.json')['inputs']['text_vectors']['sha256']
print(json.dumps(log,indent=2))
