"""Validate immutable transport bytes and safe regular members, then merge originals."""
import argparse,hashlib,json,shutil,tarfile
from pathlib import Path,PurePosixPath
ap=argparse.ArgumentParser();ap.add_argument('archive',type=Path);ap.add_argument('sha256');ap.add_argument('kind',choices=['light','full']);a=ap.parse_args()
s=Path('/home/addaswsw/recommend-support/beauty-ed-repair-20261204');r=s/'raw-new';r.mkdir(exist_ok=True,mode=0o700)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(a.archive)==a.sha256,'transport checksum mismatch'
records=[]
with tarfile.open(a.archive,'r:gz') as tar:
 names=set()
 for m in tar:
  p=PurePosixPath(m.name)
  assert not p.is_absolute() and '..' not in p.parts and '\\' not in m.name and (m.isfile() or m.isdir()),m.name
  name=p.as_posix();assert name not in names,name;names.add(name)
  out=r/name
  if m.isdir():out.mkdir(parents=True,exist_ok=True);continue
  assert not out.is_symlink();out.parent.mkdir(parents=True,exist_ok=True)
  stream=tar.extractfile(m)
  if out.exists():
   before=sha(out);digest=hashlib.sha256()
   for b in iter(lambda:stream.read(1024**2),b''):digest.update(b)
   assert digest.hexdigest()==before,('light/full members differ',name)
  else:
   with out.open('xb') as dest:shutil.copyfileobj(stream,dest,4*1024**2)
   before=sha(out)
  assert out.stat().st_size==m.size
  records.append(dict(path=name,bytes=m.size,sha256=before))
receipt=dict(status='PASS',kind=a.kind,source=str(a.archive),transport_sha256=a.sha256,members=records,
            logical_bytes=sum(x['bytes'] for x in records),merge='Existing bytes must match; only new regular files created')
(s/'observations'/('transport-'+a.kind+'-verified.json')).write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({k:v for k,v in receipt.items() if k!='members'},indent=2))
