"""Verify the full public Beauty evidence archive if served, never persist a signed URL."""
import sys,hashlib,json,time,urllib.request,zipfile
from pathlib import Path
t=time.monotonic()
tag='letter-beauty-aprime-b-final-review-20261201'
x=json.load(urllib.request.urlopen('https://api.github.com/repos/woobowen/recommend/releases/tags/'+tag,timeout=20))['assets'][0]
res={'name':x['name'],'expected':x['size'],'url':x['browser_download_url'],'argv':sys.argv}
p=Path(sys.argv[1]);dig=hashlib.sha256()
try:
 with urllib.request.urlopen(res['url'],timeout=35) as r,p.open('xb') as o:
  res.update(http=r.status,length=r.headers.get('Content-Length'),returned_range=r.headers.get('Content-Range'))
  while block:=r.read(1<<20):
   o.write(block);dig.update(block)
 res.update(bytes=p.stat().st_size,sha256=dig.hexdigest())
 res['complete']=res['bytes']==x['size'] and x['digest']=='sha256:'+dig.hexdigest()
 if res['complete']:
  with zipfile.ZipFile(p) as f:res['members']=len(f.namelist());res['crc_issue']=f.testzip()
except OSError as e:res.update(error=type(e).__name__,status=getattr(e,'code',None),reason=str(getattr(e,'reason',''))[:80])
res.update(seconds=time.monotonic()-t)
print(json.dumps(res,indent=2))
