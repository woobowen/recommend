"""Detached two-experiment pipeline; preserve historical vectors and all source identities."""
import argparse,fcntl,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
from common import ROOT,HERE,HISTORY,read,rows,sha,write,status
PY=ROOT/'environments/llm2vec_sid_eval/bin/python'
def worker(run):
 children=[]
 try:
  for name,h in read(run/'launch.json')['sources'].items():assert sha(run/'source'/name)==h
  source=HISTORY/'inputs/beauty';audit=read(HISTORY/'input_audit.json')['domains']['beauty']
  assert sha(source/'unique_texts.jsonl')==audit['text_sha256'] and sha(source/'item_text_map.jsonl')==audit['map_sha256']
  dest=run/'inputs';dest.mkdir()
  for name in ['unique_texts.jsonl','item_text_map.jsonl','items.jsonl','qwen_sids.jsonl','letter_sids.jsonl']:shutil.copy2(source/name,dest/name)
  for name in ['items.jsonl','item_text_map.jsonl','qwen_sids.jsonl','letter_sids.jsonl']:
   values=rows(dest/name);assert len(values)==12101 and [r['item_id'] for r in values]==list(range(12101)),name
  docs=rows(dest/'unique_texts.jsonl');assert [r['item_id'] for r in docs]==list(range(len(docs)))
  for r in rows(dest/'item_text_map.jsonl'):
   for field,label in [('title','Title'),('categories','Categories')]:
    j=r[field+'_text_id'];assert (j==-1 and not r[field]) or (j>=0 and docs[j]['text']==label+': '+r[field])
  for method,h in audit['sid_sha256'].items():assert sha(dest/(method+'_sids.jsonl'))==h
  history=read(HISTORY/'beauty/encoding_complete.json');assert history['complete'] and history['input_text_sha256']==audit['text_sha256'] and history['map_sha256']==audit['map_sha256']
  for name in ['fused_normalized.npy','title_normalized.npy','field_valid.npy']:assert sha(HISTORY/'beauty'/name)==history['outputs'][name]
  write(run/'historical_reuse.json',dict(llm2vec_history=str(HISTORY),embedding_manifest=history,text_hash=audit['text_sha256'],input_hashes={p.name:sha(p) for p in dest.iterdir()},
   qwen_historical_not_reused='Historical title+brand+categories+price differs; new Qwen uses the exact field documents of reused LLM2Vec.',same_input='Two independently encoded fields then raw average and final L2; not concatenated text encoding'))
  weights=read(ROOT/'codex/weights_manifest.json');verified=[]
  for row in weights['files']:
   file=ROOT/row['path'];assert file.stat().st_size==row['bytes'] and sha(file)==row['sha256'];verified.append({k:row[k] for k in ['path','bytes','sha256']})
  write(run/'qwen_weights_verified.json',dict(passed=True,files=verified))
  import importlib.metadata as md
  write(run/'environment.json',dict(python=sys.version,packages={n:md.version(n) for n in ['torch','numpy','scipy','transformers','accelerate']},history_dimensions=4096,qwen_dimension=3584))
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
  def start(name,script,gpus):
   folder=run/name;folder.mkdir();argv=[str(PY),'-u',str(run/'source'/script),'--run',str(run)]
   with (folder/'console.log').open('ab',buffering=0) as log:p=subprocess.Popen(argv,cwd=run/'source',env=dict(env,CUDA_VISIBLE_DEVICES=gpus),stdin=subprocess.DEVNULL,stdout=log,stderr=log)
   write(folder/'command.json',dict(argv=argv,cwd=str(run/'source'),CUDA_VISIBLE_DEVICES=gpus,pid=p.pid));children.append((name,p));return p
  cat=start('category_job','category_sid.py','');qwen=start('qwen_job','qwen_encode.py','0,1');status(run,'running',qwen_pid=qwen.pid,categories_pid=cat.pid)
  deadline=time.monotonic()+6*3600
  while qwen.poll() is None or cat.poll() is None:
   for n,p in children:
    if p.poll() not in [None,0]:raise RuntimeError(f'{n} exit={p.returncode}')
   if time.monotonic()>deadline:raise TimeoutError('6h encoding budget')
   time.sleep(5)
  for n,p in children:write(run/n/'exit.json',dict(returncode=p.returncode))
  assert read(run/'qwen/complete.json')['complete'] and read(run/'categories/result.json')['complete']
  geom=start('geometry_job','compare_geometry.py','2');status(run,'geometry',pid=geom.pid)
  try:rc=geom.wait(timeout=2*3600)
  except subprocess.TimeoutExpired:raise TimeoutError('2h geometry budget')
  write(run/'geometry_job/exit.json',dict(returncode=rc));assert rc==0
  assert read(run/'geometry_result.json')['complete'];status(run,'complete',returncode=0)
 except BaseException as e:
  for n,p in children:
   if p.poll() is None:
    p.terminate()
    try:p.wait(timeout=30)
    except subprocess.TimeoutExpired:p.kill();p.wait()
   write(run/n/'exit.json',dict(returncode=p.returncode))
  status(run,'failed',error=repr(e),traceback=traceback.format_exc());raise
def main():
 p=argparse.ArgumentParser();p.add_argument('--worker',type=Path);a=p.parse_args()
 if a.worker:worker(a.worker);return
 lock=(HERE/'launch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (HERE/'latest_run.json').exists():
  old=read(HERE/'latest_run.json');proc=Path('/proc')/str(old['pid'])
  if proc.exists() and old['run'] in (proc/'cmdline').read_bytes().decode(errors='replace'):raise RuntimeError('Existing job alive')
 run=HERE/'runs'/time.strftime('%Y%m%d_%H%M%S');(run/'source').mkdir(parents=True)
 for f in HERE.glob('*.py'):shutil.copy2(f,run/'source'/f.name)
 for f in HERE.glob('*.md'):shutil.copy2(f,run/'source'/f.name)
 write(run/'launch.json',dict(user_authorized=True,run=str(run),sources={p.name:sha(p) for p in (run/'source').iterdir() if p.is_file()},gpus={'qwen':[0,1],'geometry':[2],'categories':'CPU'},seed=20261128))
 with (run/'supervisor.log').open('ab',buffering=0) as log:p=subprocess.Popen([str(PY),'-u',str(run/'source/launch.py'),'--worker',str(run)],cwd=run/'source',stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
 r=dict(run=str(run),pid=p.pid);write(HERE/'latest_run.json',r);print(r,flush=True)
if __name__=='__main__':main()
