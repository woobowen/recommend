"""Frozen Qwen re-encoding of the same field documents used by historical LLM2Vec."""
import os
os.environ.update(USE_TF='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
import argparse,fcntl,time
from pathlib import Path
import numpy as np,torch
from transformers import AutoModel,AutoTokenizer
from common import ROOT,HISTORY,rows,read,write,sha
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();run=a.run;out=run/'qwen';out.mkdir()
 locks=[]
 for gpu in ['0','1']:
  for f in [ROOT/'stage_gpu_locks'/f'gpu_{gpu}.lock',ROOT/'codex/letter_lc_rec_smoke_20261121'/f'gpu{gpu}.lock']:
   lock=f.open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(lock)
 import subprocess
 snapshot=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True)
 active=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
 for line in snapshot.splitlines():
  i,u,m=map(str.strip,line.split(','))
  if i in ['0','1']:assert int(m)<512 and u not in active
 write(out/'gpu.json',dict(devices=os.environ['CUDA_VISIBLE_DEVICES'],snapshot=snapshot))
 docs=rows(run/'inputs/unique_texts.jsonl');mapping=rows(run/'inputs/item_text_map.jsonl');modelpath=ROOT/'models/Qwen2.5-7B-Instruct'
 torch.set_num_threads(4);torch.manual_seed(42)
 tok=AutoTokenizer.from_pretrained(modelpath,local_files_only=True);tok.pad_token=tok.eos_token;tok.padding_side='right'
 model=AutoModel.from_pretrained(modelpath,local_files_only=True,torch_dtype=torch.float16,device_map='auto',max_memory={0:'9GiB',1:'9GiB'},low_cpu_mem_usage=True).eval();model.config.use_cache=False
 assert all(str(v) not in ['cpu','disk'] for v in model.hf_device_map.values())
 device=model.get_input_embeddings().weight.device
 def batch(ids):
  tokens=tok([docs[i]['text'] for i in ids],max_length=128,padding='max_length',truncation=True,add_special_tokens=True,return_tensors='pt').to(device)
  with torch.inference_mode():
   h=model(**tokens,use_cache=False).last_hidden_state.float();mask=tokens.attention_mask.to(h.device).unsqueeze(-1).to(h.dtype);z=((h*mask).sum(1)/mask.sum(1)).cpu()
  assert z.shape==(len(ids),3584) and torch.isfinite(z).all() and (z.norm(dim=1)>1e-12).all();return z.numpy()
 ids=sorted(range(len(docs)),key=lambda i:-len(docs[i]['text']))[:2];b=batch(ids);s=batch(ids[:1]);cos=float((b[0]@s[0])/(np.linalg.norm(b[0])*np.linalg.norm(s[0])));assert cos>.999
 write(out/'preflight.json',dict(passed=True,dimension=3584,batch_padding_cosine=cos,ids=ids))
 vec=np.lib.format.open_memmap(out/'unique_raw.npy',mode='w+',dtype=np.float32,shape=(len(docs),3584));start=time.monotonic()
 for at in range(0,len(docs),2):
  ids=list(range(at,min(at+2,len(docs))));vec[ids]=batch(ids)
  if at%128==0 or at+2>=len(docs):vec.flush();write(out/'progress.json',dict(completed=min(at+2,len(docs)),total=len(docs),elapsed=time.monotonic()-start))
 vec.flush();z=np.empty((len(mapping),3584),np.float32);t=np.zeros_like(z)
 for i,r in enumerate(mapping):
  valid=[v for v in [r['title_text_id'],r['categories_text_id']] if v>=0];assert valid
  raw=np.mean(vec[valid],axis=0);z[i]=raw/np.linalg.norm(raw.astype(np.float64))
  if r['title_text_id']>=0:
   raw=vec[r['title_text_id']];t[i]=raw/np.linalg.norm(raw.astype(np.float64))
 np.save(out/'fused_normalized.npy',z);np.save(out/'title_normalized.npy',t)
 lengths=[len(tok(d['text'],add_special_tokens=True)['input_ids']) for d in docs]
 np.save(out/'document_token_lengths.npy',np.array(lengths))
 write(out/'complete.json',dict(complete=True,items=len(z),documents=len(docs),model='Qwen2.5-7B-Instruct',dimension=3584,seconds=time.monotonic()-start,
  pooling='masked last hidden mean; native historical Qwen encoder',max_length=128,instruction=None,history_reused=False,
  text_sha256=sha(run/'inputs/unique_texts.jsonl'),map_sha256=sha(run/'inputs/item_text_map.jsonl'),outputs={p.name:sha(p) for p in out.glob('*.npy')},
  truncated_documents=sum(n>128 for n in lengths),device_map=model.hf_device_map,precision='fp16',fusion='raw field average then L2'))
if __name__=='__main__':main()
