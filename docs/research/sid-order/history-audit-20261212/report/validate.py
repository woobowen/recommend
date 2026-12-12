"""Verify ZIP contents and optionally test a fresh restoration and CPU replay. Run only on the trusted audit package."""
import csv,io,hashlib,re,subprocess,json,sys,platform,time,zipfile
from pathlib import Path as P
from urllib.parse import unquote
assert __debug__
start=time.monotonic()
z=zipfile.ZipFile(sys.argv[1])
names=z.namelist()
assert len(names)==len(set(x.casefold() for x in names)) and z.testzip() is None
manifest=list(csv.DictReader(io.StringIO(z.read('MANIFEST.tsv').decode()),delimiter='\t'))
assert {r['member'] for r in manifest}|{'MANIFEST.tsv'}==set(names)
def sha(b):return hashlib.sha256(b).hexdigest()
checked={}
for name in names:
 assert not P(name).is_absolute() and '..' not in P(name).parts and not re.search(r'[:\\]',name)
 assert z.getinfo(name).external_attr>>28!=10
 b=z.read(name)
 checked[name]=(len(b),sha(b))
assert len(set(s for n,s in checked.values()))==len(checked)
logical={r['logical']:r for r in manifest}
assert len(logical)==len(manifest)
for r in manifest:assert checked[r['member']]==(int(r['bytes']),r['sha256'])
def get(p):return z.read(logical[p]['member'])
def read(p):return json.loads(get(p))
links=0
for k in logical:
 if k.endswith('.md') and (k.split('/')[0] in ['grid','report','llama','review'] or k in ['README.md','START.md','FINAL_REVIEW.md']):
  for path in re.findall(r'\]\(([^)]+)\)',get(k).decode()):
   if '://' in path or path.startswith('#'):continue
   p=(P('/')/P(k).parent/unquote(path.split('#')[0])).resolve()
   assert str(p)[1:] in logical,(k,path)
   links+=1
csvrows=lambda k:list(csv.DictReader(io.StringIO(get(k).decode())))
assert len(csvrows('report/grid-values.csv'))==79 and len(csvrows('report/grid-assets.csv'))==21
for r in csvrows('report/grid-values.csv'):assert r['raw'] in logical
for t in csvrows('report/grid-assets.csv'):
 assert t['config'] in logical and sha(get(t['stage']))==t['stage_sha']
assert len(read('grid/grid_audit.json')['runs'])==21 and len(read('llama/ll_checks.json')['aggregates'])==20
units={k.lower().replace('-seed','-').replace('-causal-','-causal-ed-'):v for k,v in read('grid/grid_audit.json')['runs'].items()}
for t in csvrows('report/grid-assets.csv'):assert sha(get(t['config']))==units[t['unit']]['config_sha']
for name,digest in read('llama/instruments_projection.json')['originals'].items():assert sha(get('instrument_extra/'+name))==digest
for name,digest in read('report/beauty_sources.json')['records'].items():assert sha(get('beauty_extra/'+name))==digest
assert sha(get('instrument_extra/Instruments-B.npz'))==read('llama/instruments_projection.json')['projection_sha256']
if 'PUBLISHED.json' in logical:
 pub=read('PUBLISHED.json')
 for p,h in pub['content'].items():assert sha(get(p))==h
stats=dict(member_count=len(names),logical=len(manifest),links=links,python=platform.python_version(),bundle_bytes=P(sys.argv[1]).stat().st_size,sha256=sha(P(sys.argv[1]).read_bytes()),crc_all=True,sha_all=True,unique=True)
if len(sys.argv)>2:
 dest=P(sys.argv[2]).resolve()
 dest.mkdir(exist_ok=False)
 z.extractall(dest)
 root=dest/'restored'
 subprocess.run([sys.executable,'-B',str(dest/'restore.py'),str(root)],check=True,stdout=sys.stderr)
 cmds={'report/history':[],'report/trace':[],'grid/grid_audit':[],'review/check_suffix':['do/Baseline Results/GRID SID Order','prior/grid-sid-export.json'],'llama/check_llama':['recommend-support','ll/lc_rec'],'llama/ll_inputs':['recommend-support','ll/lc_rec'],'llama/ll_dependencies':['recommend-support']}
 results={}
 for cmd,args in cmds.items():
  raw=subprocess.check_output([sys.executable,'-B',cmd+'.py',*args],cwd=root)
  got=json.loads(raw);saved=read({'review/check_suffix':'review/suffix','llama/check_llama':'llama/ll_checks'}.get(cmd,cmd)+'.json')
  for d in [got,saved]:
   for key in ['argv','time_seconds','seconds','elapsed_s','elapsed_seconds','runtime_seconds','wall_seconds']:d.pop(key,None)
  results[cmd]=got==saved
  if got!=saved:print(cmd,[k for k in got if got[k]!=saved.get(k)],file=sys.stderr)
 for p in ['report/grid-assets.csv','report/grid-values.csv']:assert (root/p).read_bytes()==get(p)
 stats['replays']=results
stats['elapsed_s']=time.monotonic()-start
print(json.dumps(stats,indent=2))
if 'replays' in stats:assert all(stats['replays'].values())
