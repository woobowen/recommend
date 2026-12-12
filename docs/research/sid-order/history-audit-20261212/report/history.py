"""CPU audit of GRID records. From the root of the restored evidence, run python3 report/history.py."""
import csv,hashlib,json,platform,sys,time,re
from pathlib import Path as P
t0=time.monotonic()
out=P('report')
def read(p):return json.loads(P(p).read_bytes())
def sha(p):return hashlib.sha256(P(p).read_bytes()).hexdigest()
def write(name,rows):
 with (out/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n');w.writeheader();w.writerows(rows)
E=P('ed/5seed Results/delivery')
D=P('do/Baseline Results/GRID SID Order')
F=D/'Follow-up';S=D/'Seed 42 Shuffle Supplement';I=P('main/Baseline Results/Instruments GRID Qwen')
G=P('g3/GRID baseline/codex/beauty_g3_identity')
axes=read('prior/axes.json')['grid_axes'];catalogs=read('prior/grid-sid-export.json')
previous=read('prior/baseline.json')
raw=read(out/'releases.json')['release_metadata']
published={a['name']:a for v in raw.values() for a in v['assets']}
index={};rows=[];runs=[];maps={};hist={};supp=read(S/'formal-g5-g6-r0/all-14-native-results.json')
for p in (E,I):
 for name,x in read(p/'assets.json')['assets'].items():
  if not name.startswith(('order-checkpoints','instruments-grid-original')):continue
  for member in x['members']:
   if member['member'].endswith('.ckpt') and 'mlp/' not in member['member']:
    index[member['sha256']]=(x,member['member'],member['bytes'])
for p in (D,F,I/'Seeds 43 and 44'):
 for x in read(p/'assets.json'):index[x['sha256']]=(x,'',x['bytes'])
for d,x in catalogs.items():
 a=x['catalog'];assert x['shape']==[4,len(a)] and len({tuple(l) for l in a})==len(a)
 assert all(len(v)==4 and all(0<=z<=255 for z in v) for v in a)
 maps[d]={'items':len(a),'distinct':len({tuple(l) for l in a}),'max':list(map(max,zip(*a))),'sid':x['sha256']}
 if d=='beauty':
  for f,n in [('beauty_g3_item_mapping.csv',4),('beauty_g3_keyed_predictions.csv',3)]:
   seen=set()
   for r in csv.DictReader(open(G/f)):
    j=int(r['grid_item_id' if n==4 else 'item_id'])
    if n==4:assert int(r['sid_column'])==j
    assert j not in seen and a[j][:n]==[int(r['sid_'+str(i+1)]) for i in range(n)]
    seen.add(j)
   assert seen==set(range(len(a)));maps[d][f]=len(seen)
  assert len({v['original_item_id'] for v in csv.DictReader(open(G/'beauty_g3_item_mapping.csv'))})==len(a)
labels={'unshuffled':'Normal','unshuffle':'Normal','shuffle3':'S3a','shuffle_3':'S3a','shuffle4':'S4','shuffle_4':'S4','keep2_shuffle_suffix':'S2','keep1_shuffle_suffix':'S3b'}
order=['Normal','S2','S3a','S3b','S4']
def unit(d,m,s,path,extra=None):
 key=f'{d}-{m}-{s}'; source=f'grid-{d}-{m}-42';axis=axes[source]
 a=axis['test_axis'];users=a['users'];sid=catalogs[d]['sha256']
 assert sid==axis['sid']['sha256']
 tests={};files={}
 def add(f):
  x=read(f)
  assert x['eval_seed']==2026 and x.get('preflight',False)==False
  for k,r in x['test_metrics'].items():
   name=labels[k];single=f.parent/f'test_{k}.json'
   assert read(single)==r,(single,'raw vs stage')
   if 'permutation_applications' in r:
    h=r['permutation_applications']
    assert r['prefix_length']==(2 if name=='S2' else 1)
    assert all(n%2==0 for n in h.values())
    assert hist.setdefault(d+'-'+name,h)==h
   tests[name]=r;files[name]=str(single)
 def add_sup(g):
  for cond in ['S2','S3b']:
   p=S/'formal-r0'/g/cond/'preflight.json';x=read(p)
   y=next(v for v in supp if v['model']==g and v['condition']==cond)
   assert y['completed'] and x['full_test'] and x['candidate_capture'] and x['eval_seed']==2026 and x['train_seed']==42
   assert x['checkpoint_sha256']==y['checkpoint_sha256'] and x['metrics']==y['native_metrics']
   tests[cond]=x;files[cond]=str(p)
 if d=='instruments' and m=='ed':
  stage=path/'result.json';b=read(stage);cfg=path/'formal/.hydra/config.yaml'
  assert read(path/'formal/exit.json')['returncode']==0
  audit=read(I/'run/data_audit.json');assert audit['sid_sha256']==sid
  if s==42:
   add(D/'causal-instruments/formal/run/bidirectional_control/stage_result.json')
   assert b['test_metrics'][0]==tests['Normal']['metrics']
   add_sup('G3');cp=tests['Normal']['checkpoint_sha256']
  else:
   assert audit==read(path/'input_provenance.json')['data_audit']
   cp=b['checkpoint_sha256'];assert b['test_users']==users and b['full_test_set'] and b['train_seed']==s
   tests['Normal']=dict(metrics=b['test_metrics'],checkpoint_sha256=cp,full_test_set=True,users=users)
   files['Normal']=str(stage)
  data={k+'/part-00000.tfrecord.gz':v['sha256'] for k,v in audit['splits'].items()}
  identity='split SHA per partition, filename from paired training inputs'
 else:
  stage=path/'stage_result.json';b=read(stage);add(stage);cp=b['checkpoint_sha256']
  assert b.get('train_seed',b.get('seed'))==s
  if m=='ed':
   cfg=path/'.hydra/config.yaml';z=read(path/'input_provenance.json')
   assert b['train_completed'] and b['trained_from_scratch'] and z['inputs']['semantic_ids']['sha256']==sid
   idx=next(r for r in read(E/'run_index.json') if r['key']==f'{d}/shuffle/seed_{s}')
   assert idx['stage_result_sha256']==sha(stage) and idx['checkpoint_sha256']==cp
   if d=='beauty' and s==42:add_sup('G1')
  else:
   cfg=path/'config.yaml';z=read(path/'inputs.json')
   assert z['sha256']==sid and read(path.parent/'status.json')['state']=='completed'
   add(extra/'stage_result.json')
  data={'/'.join(k.split('/')[-2:]):v for k,v in z['data_files'].items()}
  assert len(data)==len(z['data_files']);identity='relative last two components and sha256'
 assert data==axis['data_files'],(key,len(data),len(axis['data_files']))
 assert cfg.is_file()
 best=int(re.search(r'step=(\d+)',b['checkpoint'])[1]);last=b.get('train_steps',b.get('global_step'))
 asset,member,n=index[cp];remote=published[asset['name']]
 assert remote['size']==asset['bytes'] and remote['digest']=='sha256:'+asset['sha256'] and remote['state']=='uploaded'
 if s==42:assert (axis['b0']['sha256'],axis['b0']['step'],axis['b0']['bytes'])==(cp,best,n)
 for name in order:
  if name not in tests:continue
  r=tests[name]
  assert r['checkpoint_sha256']==cp and r.get('full_test',r.get('full_test_set'))
  assert r.get('users',users)==users and r.get('eval_seed',2026)==2026
  if name!='Normal':assert r['shuffle_calls']>0
  v=r['metrics'];v=v[0] if isinstance(v,list) else v
  if s==42:
   old=previous[d.title()+'|'+m][name]
   assert old['metrics']=={k[5:]:q for k,q in v.items()} and old['checkpoint_sha256']==cp and old['users']==users
  if name=='Normal':base=v
  rec={'unit':key,'condition':name,'users':users,'denominator_source':'test record' if 'users' in r else 'full flag + archived test axis','call_count':r.get('shuffle_calls',''),'sha256':cp,'raw':files[name]}
  for k in ['loss','recall@5','recall@10','ndcg@5','ndcg@10']:
   q=v['test/'+k];bn=base['test/'+k];rec[k]=q;rec['delta_'+k]=q-bn;rec['fraction_change_'+k]=(q-bn)/bn
  rows.append(rec)
 runs.append(dict(unit=key,best=best,last=last,users=users,conditions=' '.join(c for c in order if c in tests),checkpoint=cp,bytes=n,original=b['checkpoint'],release=remote['browser_download_url'],member=member,external_copy=axis['b0']['path'] if s==42 else '',sid_sha256=sid,split_files=len(data),comparison=identity,axis_reference=source,config=str(cfg),stage=str(stage),stage_sha=sha(stage),extra=str(extra or '')))
for d in ('beauty','toys'):
 for s in range(42,47):unit(d,'ed',s,E/f'runtime_records/{d}/shuffle/seed_{s}')
for s in range(42,45):unit('instruments','ed',s,I/('run' if s==42 else f'Seeds 43 and 44/run/seed_{s}'))
for m,t in [('causal-ed','causal'),('decoder','decoder')]:
 for d in ('beauty','instruments'):
  r=D/f'{t}-{d}/formal/run' if (d,t)!=('beauty','decoder') else D.parent/'Beauty GRID Decoder Only/formal_v1/run'
  unit(d,m,42,r,F/f'prior_suffix/{t}-{d}/formal_v1/run')
 for d,s in [('toys',42),('instruments',43)]:
  r=F/f'followup/{d}-{t}-seed{s}';unit(d,m,s,r/'formal_v1/run',r/'keep1_formal_v1/run')
assert len({r['checkpoint'] for r in runs})==len(runs)==21 and len(rows)==79
write('grid-assets.csv',runs);write('grid-values.csv',rows)
print(json.dumps(dict(python=sys.version,host=platform.machine(),argv=sys.argv,cwd='evidence root',seconds=time.monotonic()-t0,unique_runs=len(runs),conditions=len(rows),main_seed42=sum(r['unit'].endswith('-42') for r in rows),catalogs=maps,exact_double_application_histograms_by_domain=hist,release_matches=len(runs),prior_matches=43),indent=2))
