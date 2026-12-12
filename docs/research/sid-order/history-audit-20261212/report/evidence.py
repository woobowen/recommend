"""Collect selected logical files for review in the original, isolated staging area. No training."""
import hashlib,csv,json,zipfile,sys,re,collections,gzip,io
from pathlib import Path as P
assert __debug__
W=P.cwd();base=W.parents[1]
rev={'ed':'a614d9f13871a90c7f4629bf1bf1f7cecfecdee2','do':'86642e8f976b09d695827e0092b3229390232593','ll':'47eb914f3e03cb727cb8d88a3a648faaa5eb7254','main':'3632b0524ebf6ac09b87b53945025bf4334aaff1','g3':'52e922210442d2c0f42a086081e8751e704522bd'}
def sha(b):return hashlib.sha256(b).hexdigest()
def git_id(b):return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def read(p):return json.loads(P(p).read_bytes())
def files():
 for root in ['ed','do','main','g3']:
  for p in sorted(P(root).rglob('*')):
   if not p.is_file():continue
   k=str(p)
   if root=='ed':
    if '/control/' in k:
     if 'attention_visualization' in k or 'mlp' in k or 'execution_report_latest' in k:continue
     if re.match(r'T\d+',p.name):
      q=p.parent/(p.name[:3]+'_status.json')
      if not q.is_file() or read(q).get('variant')!='shuffle':continue
    if '/runs/' in k or '/closeout_review/' in k or 'historical_search_closeout' in k:continue
   if root=='main' and not k.startswith('main/Baseline Results/'):continue
   if root=='do':
    if '/GRID baseline/' in k and not k.endswith('GRID baseline/README.md'):continue
    if '/Instruments GRID Qwen/' in k and not ('/run/' in k or '/upstream_control/' in k):continue
    if '/Seed 42 Shuffle Supplement/' in k:
     part=k.split('/Seed 42 Shuffle Supplement/')[1]
     if part.startswith('formal-g5-g6-r0/') and not part.endswith('/all-14-native-results.json'):continue
     if part.startswith(('v2/','g5/','G6_','paused-','release_paused','check_paused')):continue
     if re.search(r'/G[24]([.\-/]|$)',k):continue
   yield str(p),p
 for f in read('report/intake.json')['upstream']:yield f,base/f
 for line in P('report/llama-files.tsv').read_text().splitlines():
  yield line, (base if line.startswith('recommend-support/') else W)/line
 for folder in ['prior','instrument_extra','beauty_extra']:
  for p in sorted(P(folder).rglob('*')):
   if p.is_file():yield str(p),p
 for folder in ['grid','review','llama','report']:
  for p in sorted(P(folder).glob('*')):
   if p.is_file() and p.suffix in ('.py','.md','.json','.csv','.tsv','.log') and (folder!='grid' or p.name in ['grid_audit.py','grid_audit.json','GRID.md']):yield str(p),p
 for filename in ('README.md','START.md','restore.py','PUBLISHED.json','FINAL_REVIEW.md','navigation.md'):
  if P(filename).is_file():yield filename,P(filename)
def scan(k,b):
 if k.endswith('.gz'):b=gzip.decompress(b)
 if k.endswith('.npz'):
  with zipfile.ZipFile(io.BytesIO(b)) as f:
   assert f.testzip() is None
   for name in f.namelist():
    if f.getinfo(name).file_size<4000000:scan(k+'/'+name,f.read(name))
  return
 assert not re.search(rb'-----BEGIN (?:RSA |OPENSSH |EC |DSA )?PRIVATE KEY-----|(?:gh[pousr]_|github_pat_|hf_|sk-proj-)[A-Za-z0-9_]{29,}|AKIA[0-9A-Z]{16}|https?://[^\s/@:]+:[^\s/@]+@|[?&](?:X-Amz-Signature|sig|access_token)=[\w%]{12,}|Bearer [A-Za-z0-9_.=-]{28,}',b),k
 assert not re.search(r'(^|/)(id_rsa|id_ed25519|\.env|\.git|credentials|\.ssh)($|/)|\.(pem|key|pfx)$',k)
 if k.endswith('.json'):json.loads(b)
 if k.endswith('.py') and k.split('/')[0] in ['grid','review','llama','report']:compile(b,k,'exec')
def build(filename):
 tables={k:{l.split('\t',1)[1]:l.split()[2] for l in P(k+'.tree').read_text().splitlines()} for k in rev}
 allfiles=dict(files()); index={};unique={};header='logical\tmember\tbytes\tsha256\tsource\tblob\n'
 archive=zipfile.ZipFile(filename,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=8) if filename else None
 counts=collections.Counter()
 for k,p in sorted(allfiles.items(),key=lambda item:(item[0].split('/')[0] in rev or '/' in item[0] and item[0].split('/')[0] not in ['grid','review','llama','report'],item[0])):
  assert p.is_file() and not p.is_symlink() and '..' not in P(k).parts and not k.startswith('/') and not re.search(r'[:\\\t\n]',k),k
  b=p.read_bytes();digest=sha(b);root=k.split('/')[0]
  source=rev.get(root,root);oid=''
  if root in tables:
   oid=tables[root][k.split('/',1)[1]]
   assert git_id(b)==oid,(k,oid)
  if digest not in unique:
   path=k
   if len(k)>183:path='long/'+digest[:16]+'/'+p.name[-105:]
   assert path.casefold() not in counts and len(path)<205
   counts[path.casefold()]+=1
   scan(k,b)
   if archive:archive.writestr(path,b)
   unique[digest]=path
  index[k]=(unique[digest],len(b),digest,source,oid)
 header+=''.join('\t'.join(map(str,[k,*v]))+'\n' for k,v in sorted(index.items()))
 if archive:archive.writestr('MANIFEST.tsv',header.encode());archive.close()
 else:P('assets/MANIFEST.tsv').write_text(header)
 print(json.dumps(dict(logical=len(index),stored=len(unique),bytes=sum(x[1] for k,x in index.items()),roots=collections.Counter(k.split('/')[0] for k in index),verified_git_blobs=sum(bool(x[-1]) for x in index.values()),largest=sorted([(x[1],k) for k,x in index.items()],reverse=True)[:10]),indent=2))
if __name__=='__main__':build(sys.argv[1] if len(sys.argv)>1 else '')
