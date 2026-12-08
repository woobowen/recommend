from pathlib import Path
import hashlib,json,time
ROOT=Path('/home/jcy/GRID_wmh_Qwen_TIGER_20261009')
HISTORY=ROOT/'codex/title_categories_hierarchy_20261127/runs/20261127_014125'
HERE=ROOT/'codex/beauty_encoder_categories_20261128'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def rows(p):return [json.loads(s) for s in Path(p).read_text(encoding='utf8').splitlines() if s]
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');tmp.replace(p)
def status(run,phase,**kw):write(run/'status.json',dict(phase=phase,time=time.strftime('%Y-%m-%d %H:%M:%S %z'),**kw))
