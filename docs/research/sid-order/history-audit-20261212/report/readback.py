"""Fetch remote ref, tree and selected blobs into an empty local Git store. No checkout."""
import sys,datetime,hashlib,json,subprocess as sp,platform,time
from pathlib import Path as P
assert __debug__
start=time.monotonic()
scratch=P(sys.argv[1]).resolve()
assert not scratch.exists()
url='https://github.com/woobowen/recommend.git'
short='wbw-sid-order'
ref='refs/heads/'+short
prefix='docs/research/sid-order/'
topic=prefix+'history-audit-20261212/'
nav=prefix+'README.md'
def git(root,*args):
 return sp.check_output(['git','-C',str(root),'-c','maintenance.auto=false','-c','gc.auto=0','-c','core.quotepath=false',*args])
def sha(b):return hashlib.sha256(b).hexdigest()
head=git('pub','rev-parse','HEAD').decode().strip()
assert git('pub','remote','get-url','origin').decode().strip()==url
tip=git('pub','ls-remote','origin',ref).decode().split()[0]
assert head==tip
sp.run(['git','init','-q','--bare',str(scratch)],check=True)
git(scratch,'fetch','--quiet','--depth=1','--no-tags','--filter=blob:none',url,ref)
assert git(scratch,'rev-parse','FETCH_HEAD').decode().strip()==head
tree=git(scratch,'ls-tree','-r',head,'--',topic,nav)
assert tree==git('pub','ls-tree','-r',head,'--',topic,nav)
entries={l.split('\t')[1]:l.split()[2] for l in tree.decode().splitlines()}
assert nav in entries and topic+'README.md' in entries
git(scratch,'fetch','--quiet','--no-tags','--no-write-fetch-head',url,*sorted(set(entries.values())))
remote={'commit':head,'branch':short,'remote':url,'ref_readback':tip,'tree':git(scratch,'rev-parse',head+'^{tree}').decode().strip(),'parent':git('pub','rev-parse','HEAD^').decode().strip(),'url':url[:-4]+'/tree/'+head+'/'+topic,'content':{},'git_objects':entries}
for path,oid in entries.items():
 b=git(scratch,'cat-file','blob',oid)
 assert b==(P('pub')/path).read_bytes()
 if path==nav:
  assert b'history-audit-20261212/README.md' in b
  remote['navigation']=sha(b)
 else:
  k=path[len(topic):]
  assert b==P(k).read_bytes()
  remote['content'][k]=sha(b)
remote.update(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),seconds=time.monotonic()-start,verified_files=len(entries),method='ls-remote, isolated shallow ref and tree, fresh Git blob fetch, byte equality with staged and review copies',argv=sys.argv,git=git('pub','version').decode().strip(),python=platform.python_version())
print(json.dumps(remote,indent=2))
