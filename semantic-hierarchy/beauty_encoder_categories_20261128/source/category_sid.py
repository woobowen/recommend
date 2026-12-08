"""Exact reverse hierarchy: category-prefix groups -> SID common prefix distributions."""
import argparse,collections,itertools
from pathlib import Path
import numpy as np
from common import read,rows,write
def choose(n):return n*(n-1)//2
def stats(groups,codes):
 total=sum(choose(len(ids)) for ids in groups);same=np.zeros(4,dtype=np.int64);macro=[]
 for ids in groups:
  pairs=choose(len(ids))
  if not pairs:continue
  counts=[sum(choose(v) for v in collections.Counter(tuple(codes[i][:d]) for i in ids).values()) for d in range(1,5)]
  same+=counts;macro.append(np.array(counts)/pairs)
 prob=same/total if total else np.zeros(4)
 return dict(groups=len(groups),evaluable_groups=sum(len(g)>=2 for g in groups),covered_items=sum(len(g) for g in groups if len(g)>=2),pairs=total,
  matched_pairs=same.tolist(),p_sid_prefix_ge=prob.tolist() if total else None,mean_sid_lcp_semantic3=float(prob[:3].sum()) if total else None,mean_sid_lcp4=float(prob.sum()) if total else None,
  group_macro_p=np.mean(macro,axis=0).tolist() if macro else None)
def main():
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args();run=a.run;items=rows(run/'inputs/items.jsonl');paths=[]
 for i,r in enumerate(items):
  text=r['categories'];assert '\n' not in text,'Multi-path category requires explicit overlap policy'
  path=tuple(s.strip() for s in text.split(' > '));assert all(path);paths.append(path)
 assert len(items)==12101 and all(p[0]=='Beauty' for p in paths)
 codes={m:[r['sid'] for r in rows(run/'inputs'/(m+'_sids.jsonl'))] for m in ['qwen','letter']};results={};depthmax=max(map(len,paths));levels={}
 for k in range(1,depthmax+1):
  g=collections.defaultdict(list)
  for i,p in enumerate(paths):
   if len(p)>=k:g[p[:k]].append(i)
  levels[k]=g
 for method,table in codes.items():
  assert len(table)==len(items) and all(len(c)==4 for c in table)
  cumulative=[];exact=[];node_records=[]
  for k,g in levels.items():
   s=stats(list(g.values()),table);s.update(category_depth=k,eligible_items=sum(map(len,g.values())));cumulative.append(s)
   for path,ids in g.items():
    if len(ids)>=2:node_records.append(dict(category_depth=k,category_prefix=path,**stats([ids],table)))
   # Exact category LCP k, including paths ending at k. Deeper pairs are removed once.
   deeper=stats(list(levels[k+1].values()),table) if k<depthmax else dict(pairs=0,matched_pairs=[0]*4)
   n=s['pairs']-deeper['pairs'];c=np.array(s['matched_pairs'])-np.array(deeper['matched_pairs']);assert n>=0 and (c>=0).all()
   exact.append(dict(category_lcp=k,pairs=int(n),matched_pairs=c.tolist(),p_sid_prefix_ge=(c/n).tolist() if n else None,mean_sid_lcp_semantic3=float(c[:3].sum()/n) if n else None))
  # Small explicit pair enumeration checks on real category groups.
  checked=0
  for path,ids in levels[depthmax].items():
   if 2<=len(ids)<=40:
    hits=np.zeros(4,dtype=int)
    for i,j in itertools.combinations(ids,2):
     for d in range(1,5):hits[d-1]+=table[i][:d]==table[j][:d]
    assert hits.tolist()==stats([ids],table)['matched_pairs'];checked+=1
    if checked==3:break
  baseline=np.array(cumulative[0]['p_sid_prefix_ge'])
  for r in cumulative:
   if r['p_sid_prefix_ge'] is not None:r['lift_vs_global']=[float(v/b) if b else None for v,b in zip(r['p_sid_prefix_ge'],baseline)]
  results[method]=dict(cumulative=cumulative,exact_category_lcp=exact,explicit_groups_checked=checked)
  write(run/'categories'/f'{method}_nodes.json',node_records)
 write(run/'categories/result.json',dict(complete=True,items=len(items),category_root='Beauty (depth1 baseline equals all item pairs)',weighting='primary exact pair-weighted; macro also reported',
  full_sid4_diagnostic='Qwen fourth digit is disambiguator; LETTER fourth is quantized layer; compare first3 as common semantic depth',results=results))
 lines=['| SID | categories共享层数≥k | 商品对数 | P(SID≥1) | P(SID≥2) | P(SID≥3) | 平均SID共享长度(前3位) |','|---|---:|---:|---:|---:|---:|---:|']
 for method,res in results.items():
  for r in res['cumulative']:
   if r['pairs']:lines.append('| '+method+' | '+str(r['category_depth'])+' | '+str(r['pairs'])+' | '+' | '.join(f'{x:.6f}' for x in r['p_sid_prefix_ge'][:3]+[r['mean_sid_lcp_semantic3']])+' |')
 (run/'categories/指标.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':main()
