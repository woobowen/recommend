"""Read packaged receipts. --git pub regenerates the two-domain LFS pointer projection from a local Git object database."""
import sys,subprocess,csv,time,hashlib,json,platform
from pathlib import Path as P
assert __debug__
start=time.monotonic()
j=lambda p:json.loads(P(p).read_bytes())
arch=j('prior/axes.json')['grid_axes']
bindings=j('prior/asset-bindings.json')
E=P('ed/5seed Results/delivery');I=P('main/Baseline Results/Instruments GRID Qwen')
ref='86642e8f976b09d695827e0092b3229390232593'
def blob(x):return hashlib.sha1(b'blob '+str(len(x)).encode()+b'\0'+x).hexdigest()
summary={'argv':sys.argv,'python':platform.python_version(),'ref':ref,'inputs':{},'runs':{}}
paths={}
for domain in ('beauty','toys','instruments'):
 ax=arch[f'grid-{domain}-ed-42'];records=j(f'prior/sid/{domain}.json')
 sid=j('prior/grid-sid-export.json')[domain]
 assert records['sid_sha256']==ax['sid']['sha256']==sid['sha256']
 assert records['split']=='validation' and records['test_axis']==ax['test_axis']
 assert len(records['rows'])==len({r['user_id'] for r in records['rows']})==512
 for r in records['rows']:
  assert 0<=r['target_item']<len(sid['catalog']) and r['target_sid']==sid['catalog'][r['target_item']]
  assert all(0<=n<len(sid['catalog']) for n in r['history_items'])
 for m in ('ed','decoder','causal-ed'):
  b=bindings[domain.title()+'|'+m];a=arch[f'grid-{domain}-{m}-42']
  assert a['b0']==b['checkpoint'] and b['verified_files']==a['data_files']==ax['data_files']
  assert a['test_axis']==ax['test_axis'] and b['semantic_ids']['sha256']==sid['sha256']
 if domain=='instruments':
  assert records['item_mapping']['sha256']==j(I/'run/data_audit.json')['mapping_sha256']
 else:
  for k,v in ax['data_files'].items():paths[f'GRID baseline/original_assets/data/amazon_data/{domain}/{k}']=v
  stamp='012253' if domain=='beauty' else '093036'
  paths[f'GRID baseline/experiments/{domain}_rkmeans_qwen_20261010_{stamp}/semantic_ids.pt']=sid['sha256']
 summary['inputs'][domain]=dict(validation_rows_checked=len(records['rows']),archived_test_axis=ax['test_axis'],file_count=len(ax['data_files']))
p=P('prior/lfs.json')
if len(sys.argv)>1:
 assert sys.argv[1]=='--git'
 git=['git','-C',sys.argv[2]]
 lines=subprocess.check_output(git+['ls-tree','-r',ref,'--','GRID baseline']).decode().splitlines()
 ids={l.split('\t')[1]:l.split()[2] for l in lines}
 out=subprocess.check_output(git+['cat-file','--batch'],input=''.join(ids[f]+'\n' for f in paths).encode()).splitlines()
 values={}
 for n,f in enumerate(paths):
  oid,typ,size=out[n*5].split();assert typ==b'blob' and oid.decode()==ids[f]
  data=b'\n'.join(out[n*5+1:n*5+4])+b'\n'
  assert len(data)==int(size) and blob(data)==ids[f]
  values[f]=[ids[f],data.decode()]
 p.write_text(json.dumps(values,indent=1))
values=j(p);assert values.keys()==paths.keys()
for f,(oid,pointer) in values.items():
 assert blob(pointer.encode())==oid and pointer.splitlines()[1]=='oid sha256:'+paths[f]
summary['lfs_pointer_matches']=len(paths)
schedule={}
for p in (E/'control').glob('*round*/T*_status.json'):
 if 'preflight' in str(p):continue
 r=j(p)
 if r['variant']=='shuffle':schedule[(r['dataset'],r['train_seed'])]=p
assert len(schedule)==10
grid=list(csv.DictReader(open('report/grid-values.csv')))
matched=0
for run in csv.DictReader(open('report/grid-assets.csv')):
 key=run['unit'];partition,archname,seed=key.split('-',1)[0],key.split('-',1)[-1].rsplit('-',1)[0],int(key.split('-')[-1])
 cfg=P(run['config']);path=cfg.parent.parent if cfg.parent.name=='.hydra' else cfg.parent
 if archname=='ed' and partition=='instruments':st=path.parent/'status.json'
 elif archname=='ed':st=schedule[partition,seed]
 else:st=path.parent/'status.json'
 checks=[st]
 if run['extra']:checks.append(P(run['extra']).parent/'status.json')
 for s in checks:
  state=j(s)
  assert state.get('state',state.get('phase')) in ['completed','complete'] and state.get('exit_code',state.get('returncode'))==0
 vals=[]
 for q in grid:
  if q['unit']!=key:continue
  raw=P(q['raw'])
  if raw.name=='preflight.json':continue
  folder=(raw.parent.parent if raw.parent.name=='bidirectional_control' else raw.parent) if raw.name!='result.json' else path
  fp=folder/'csv/version_0/metrics.csv'
  metrics=['loss','ndcg@5','ndcg@10','recall@5','recall@10']
  records=[i for i,z in enumerate(csv.DictReader(open(fp)),2) if z['test/loss'] and all(float(q[k])==float(z['test/'+k]) for k in metrics)]
  assert len(records)==1,(key,raw,records)
  vals.append([q['condition'],str(fp),records[0]]);matched+=1
 summary['runs'][key]={'zero_exit':list(map(str,checks)),'metrics_csv_matches':vals}
assert matched==75
summary.update(matched=matched,seconds=time.monotonic()-start)
print(json.dumps(summary,ensure_ascii=False,indent=2))
