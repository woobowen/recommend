"""Compare unaligned representation geometries; never take cross-model vector cosine."""
import os
os.environ.update(USE_TF='0',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
import argparse,fcntl,time
from pathlib import Path
import numpy as np,torch
from scipy.stats import spearmanr,pearsonr
from common import ROOT,HISTORY,read,write,sha
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();run=a.run
 locks=[]
 for path in [ROOT/'stage_gpu_locks/gpu_2.lock',ROOT/'codex/letter_lc_rec_smoke_20261121/gpu2.lock']:
  f=path.open('a');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
 import subprocess
 inventory=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used','--format=csv,noheader,nounits'],text=True)
 active=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
 row=next(v for v in inventory.splitlines() if v.split(',')[0].strip()=='2');_,uuid,used=map(str.strip,row.split(','));assert int(used)<512 and uuid not in active
 assert torch.cuda.mem_get_info(0)[0]>9*1024**3
 from common import rows
 mapping=rows(run/'inputs/item_text_map.jsonl');docs=rows(run/'inputs/unique_texts.jsonl')
 from transformers import AutoTokenizer
 tok=AutoTokenizer.from_pretrained(ROOT/'models/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp',local_files_only=True)
 llama_lengths=np.array([len(tok(d['text'],add_special_tokens=False)['input_ids']) for d in docs]);qwen_lengths=np.load(run/'qwen/document_token_lengths.npy')
 masks=np.load(HISTORY/'beauty/field_valid.npy');good=masks.all(axis=1)
 for i,r in enumerate(mapping):
  if good[i]:good[i]=all(qwen_lengths[j]<=128 and llama_lengths[j]<=224 for j in [r['title_text_id'],r['categories_text_id']])
 ids=np.flatnonzero(good);np.save(run/'comparison_item_ids.npy',ids)
 write(run/'shared_input_audit.json',dict(double_field_items=int(masks.all(1).sum()),untruncated_common_items=len(ids),excluded_due_to_either_tokenizer_truncation=int(masks.all(1).sum())-len(ids),qwen_max_length=128,llm2vec_doc_max_length=224,document_input_sha256=sha(run/'inputs/unique_texts.jsonl')))
 result={}
 for variant in ['fused_normalized','title_normalized']:
  q=np.load(run/'qwen'/(variant+'.npy'),mmap_mode='r')[ids];l=np.load(HISTORY/'beauty'/(variant+'.npy'),mmap_mode='r')[ids]
  assert q.shape==(len(ids),3584) and l.shape==(len(ids),4096) and np.isfinite(q).all() and np.isfinite(l).all()
  assert max(abs(np.linalg.norm(q,axis=1)-1))<1e-5 and max(abs(np.linalg.norm(l,axis=1)-1))<1e-5
  torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
  # All-pair within-model cosine kernels are comparable despite independent bases/dimensions.
  x=torch.tensor(q,device='cuda');k=x@x.T;del x
  x=torch.tensor(l,device='cuda');h=x@x.T;del x;n=len(ids)
  rng=np.random.default_rng(20261128);pairset=set()
  while len(pairset)<1000000:
   aa=rng.integers(0,n,size=200000);bb=rng.integers(0,n,size=200000)
   pairset.update((min(int(i),int(j)),max(int(i),int(j))) for i,j in zip(aa,bb) if i!=j)
  pairs=np.array(sorted(pairset)[:1000000],dtype=np.int64)
  # Sorting a larger sampled set then truncating biases IDs; resample uniformly from the set instead.
  allpairs=np.array(sorted(pairset),dtype=np.int64);pick=rng.choice(len(allpairs),1000000,replace=False);pairs=allpairs[pick]
  ii=torch.tensor(pairs[:,0],device='cuda');jj=torch.tensor(pairs[:,1],device='cuda')
  qc=k[ii,jj].cpu().numpy();lc=h[ii,jj].cpu().numpy();del ii,jj
  np.savez_compressed(run/(variant+'_pair_sample.npz'),item_i=ids[pairs[:,0]],item_j=ids[pairs[:,1]],qwen_cosine=qc,llm2vec_cosine=lc)
  correlation=dict(spearman=float(spearmanr(qc,lc).statistic),pearson=float(pearsonr(qc,lc).statistic),sample_pairs=len(pairs),seed=20261128)
  # Neighbour agreement excludes self; each item's neighbours are ranked in its own model space.
  k.fill_diagonal_(-float('inf'));h.fill_diagonal_(-float('inf'))
  qnn=torch.topk(k,20,dim=1).indices.cpu().numpy();lnn=torch.topk(h,20,dim=1).indices.cpu().numpy()
  np.savez_compressed(run/(variant+'_neighbors.npz'),item_ids=ids,qwen_neighbors=ids[qnn],llm2vec_neighbors=ids[lnn])
  near={}
  for top in [10,20]:
   overlap=np.array([len(set(qnn[i,:top])&set(lnn[i,:top]))/top for i in range(n)])
   near[str(top)]=dict(mean_overlap_fraction=float(overlap.mean()),median_overlap_fraction=float(np.median(overlap)),chance_expectation=top/(n-1),mean_shared_neighbors=float(overlap.mean()*top))
  # Restore self cosine then double-center both Gram matrices, without coordinate alignment.
  k.fill_diagonal_(1);h.fill_diagonal_(1)
  for gram in [k,h]:
   means=gram.mean(1,keepdim=True);overall=means.mean();gram.sub_(means);gram.sub_(means.T);gram.add_(overall)
  numerator=torch.tensor(0.,device='cuda',dtype=torch.float64);den1=numerator.clone();den2=numerator.clone()
  for start in range(0,n,256):
   kb=k[start:start+256].double();hb=h[start:start+256].double();numerator+=(kb*hb).sum();den1+=(kb*kb).sum();den2+=(hb*hb).sum()
  cka=float((numerator/torch.sqrt(den1*den2)).cpu())
  result[variant]=dict(items=n,qwen_dimension=3584,llm2vec_dimension=4096,pairwise_similarity=correlation,neighbors=near,linear_centered_kernel_alignment=cka,
   same_field_documents=True,direct_cross_model_cosine=False)
  del k,h;torch.cuda.empty_cache()
 write(run/'geometry_result.json',dict(complete=True,results=result,scope='Same document fields and fusion, native frozen encoder recipes. Different tokenizers, instruction/attention/length limits are preserved and audited; not an isolated architecture-only experiment.',item_ids_sha256=sha(run/'comparison_item_ids.npy')))
 lines=['| 文本 | 商品数 | 余弦排序Spearman | 余弦Pearson | top10邻居重合率 | top20邻居重合率 | linear CKA |','|---|---:|---:|---:|---:|---:|---:|']
 for variant,r in result.items():lines.append('| '+variant+' | '+str(r['items'])+' | '+' | '.join(f'{v:.6f}' for v in [r['pairwise_similarity']['spearman'],r['pairwise_similarity']['pearson'],r['neighbors']['10']['mean_overlap_fraction'],r['neighbors']['20']['mean_overlap_fraction'],r['linear_centered_kernel_alignment']])+' |')
 (run/'编码器比较指标.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':main()
