"""Read exact files at pinned Git commits for the manifest paths, independent of the extraction tree lists."""
import csv,hashlib,json,subprocess as sp,sys,time,platform
from pathlib import Path as P
from collections import Counter
assert __debug__
start=time.monotonic()
repo,manifest=sys.argv[1:]
rows=[r for r in csv.DictReader(open(manifest),delimiter='\t') if r['blob']]
trees={};blobs={};counts=Counter()
def git(*args):return sp.check_output(['git','-C',repo,'-c','core.quotepath=false',*args])
for r in rows:
 ref=r['source'];root,path=r['logical'].split('/',1)
 if ref not in trees:
  listing=git('ls-tree','-r',ref,'--',*({'main':['Baseline Results/Instruments GRID Qwen'],'g3':['GRID baseline/codex/beauty_g3_identity']}.get(root,[])))
  trees[ref]={l.split('\t',1)[1]:l.split()[2] for l in listing.decode().splitlines()}
 assert trees[ref][path]==r['blob']
 if r['blob'] in blobs:assert blobs[r['blob']]==r['sha256']
 blobs[r['blob']]=r['sha256'];counts[ref]+=1
p=sp.Popen(['git','-C',repo,'cat-file','--batch'],stdin=sp.PIPE,stdout=sp.PIPE)
for k,sha in blobs.items():
 p.stdin.write(k.encode()+b'\n');p.stdin.flush()
 oid,kind,n=p.stdout.readline().split()
 assert oid.decode()==k and kind==b'blob'
 b=p.stdout.read(int(n))
 assert p.stdout.read(1)==b'\n' and hashlib.sha256(b).hexdigest()==sha
p.stdin.close();assert p.wait()==0
print(json.dumps(dict(argv=sys.argv,python=platform.python_version(),counts=counts,paths=len(rows),objects=len(blobs),seconds=time.monotonic()-start),indent=2))
