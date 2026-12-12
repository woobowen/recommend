"""Restore all exact file aliases under a NEW directory after extracting the delivery once."""
import csv,hashlib,sys
from pathlib import Path
def safe(name):
 p=Path(name)
 if not name or p.is_absolute() or '..' in p.parts or '\\' in name or ':' in name:raise ValueError(name)
 return p
def restore(root,target):
 target.mkdir(parents=True,exist_ok=False)
 seen=set()
 with (root/'MANIFEST.tsv').open(encoding='utf8',newline='') as f:
  for row in csv.DictReader(f,delimiter='\t'):
   path=safe(row['logical']);member=safe(row['member'])
   if path in seen:raise ValueError(path)
   seen.add(path)
   src=root/member
   if not src.resolve().is_relative_to(root.resolve()) or src.is_symlink():raise ValueError(src)
   data=src.read_bytes()
   if len(data)!=int(row['bytes']) or hashlib.sha256(data).hexdigest()!=row['sha256']:raise ValueError(path)
   dst=target/path;dst.parent.mkdir(parents=True,exist_ok=True)
   with dst.open('xb') as out:out.write(data)
 print('Restored and verified',len(seen),'logical files')
if __name__=='__main__':
 if len(sys.argv)!=2:raise SystemExit('python3 restore.py NEW_DIRECTORY')
 restore(Path(__file__).resolve().parent,Path(sys.argv[1]))
