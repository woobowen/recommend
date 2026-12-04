"""Curate task evidence for the actual research branch; big originals go in one ZIP."""
import hashlib,json,shutil,subprocess
from pathlib import Path
s=Path('/home/addaswsw/recommend-support/beauty-ed-repair-20261204')
r=Path('/home/addaswsw/recommend-worktrees/shuffle-v2')
out=r/'lc_rec/beauty_llama_ed/evidence/repair-20261204'
assert not out.exists()
allowed={'.json','.jsonl','.csv','.log','.txt','.md','.py','.sh','.sha256','.stdout','.stderr','.cu','.diff','.npz'}
origins={}; omitted=[]
def copy_tree(source,destination):
 for path in sorted(source.rglob('*')):
  if path.is_dir(): continue
  assert path.is_file() and not path.is_symlink()
  if '__pycache__' in path.parts or path.suffix not in allowed:
   omitted.append(dict(path=str(path),reason='runtime cache or large numerical tensor original retained in the single review ZIP'))
   continue
  rel=destination/path.relative_to(source); target=out/rel
  target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
  origins[str(rel)]=dict(source=str(path),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
copy_tree(s/'raw-new',Path('execution'))
copy_tree(s/'nonauthor',Path('nonauthor'))
copy_tree(s/'delivery_audit',Path('delivery-audit'))
copy_tree(s/'control',Path('control-local'))
copy_tree(s/'observations',Path('observations'))
for name in ('FINAL_REPORT.md','requirements-current.md','internal-review-static.json','final-status.json'):
 p=s/name;assert p.is_file();shutil.copy2(p,out/name)
(out/'publication-curation.json').write_text(json.dumps(dict(files=origins,excluded_from_git=omitted,
 note='Git evidence complements the complete one-ZIP delivery; exclusions here do not remove required package evidence.'),indent=2)+'\n')
(out/'repair-vs-start.diff').write_bytes(subprocess.check_output(['git','diff','--binary','16309abf4e76ac8949f2e8555072f01a89e4e722','d372569b26a377db598d5e6cdc9b57b195e1ca71','--','lc_rec/beauty_llama_ed'],cwd=r))
print(json.dumps(dict(files=len(list(out.rglob('*'))),bytes=sum(p.stat().st_size for p in out.rglob('*') if p.is_file())),indent=2))
