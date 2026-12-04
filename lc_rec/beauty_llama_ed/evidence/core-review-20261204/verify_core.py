"""Lightweight CPU checks of curated bytes, numeric extraction and complete real results.

This is packaging verification, not another 7B/model audit. Existing independent
CCE fixtures and model reviews are reused unchanged.
"""
from collections import Counter
import argparse,csv,hashlib,json,math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--root',type=Path,default=HERE/'core' if (HERE/'core').is_dir() else HERE.parent)
parser.add_argument('--output',type=Path,default=HERE/'coverage-check.json')
args=parser.parse_args()
ROOT=args.root.resolve()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text())
origins=read(ROOT/'evidence/material-origins.json')
aliases=read(ROOT/'evidence/curation.json')['aliases']
checked=0
for name,record in origins.items():
    p=ROOT/aliases.get(name,name)
    assert p.is_file() and sha(p)==record['sha256'],name
    assert p.stat().st_size==record['bytes'],name
    checked+=1

numeric=read(ROOT/'evidence/numerical/extraction.json')
q=[]
for item in numeric['q_witnesses']:
    with np.load(ROOT/f'evidence/numerical/q-user-{item["user"]}.npz',allow_pickle=False) as archive:
        def array(key):
            record=item['arrays'][key]
            a=archive[record['array']]
            assert list(a.shape)==record['shape'] and a.dtype.str==record['numpy_dtype']
            if record['torch_storage']=='BFloat16Storage':return (a.astype('<u4')<<16).view('<f4')
            return a
        prefix='layer.0.self.q_proj:'
        assert np.array_equal(array(prefix+'full:input'),array(prefix+'incremental:input'))
        bf=float(np.max(np.abs(array(prefix+'full:output').astype('f8')-array(prefix+'incremental:output').astype('f8'))))
        fp=float(np.max(np.abs(array(prefix+'fp32_full').astype('f8')-array(prefix+'fp32_incremental').astype('f8'))))
        assert bf==item['q_bf16_max'] and fp==item['q_fp32_max']
        q.append(dict(user=item['user'],bf16_max=bf,fp32_max=fp,shape=[20,5,4096]))

beam_rows=0;pruning_steps=0;max_reference=0.
for directory in sorted((ROOT/'evidence/numerical/beam').iterdir()):
    scorer=read(directory/'scorer.original.json')
    scores=np.full(20,-1e9,dtype='<f4');scores[0]=0.
    with np.load(directory/'probabilities.npz',allow_pickle=False) as archive:
        for step,r in enumerate(scorer['per_step']):
            allowed=archive[f'step{step}_allowed_token_ids']
            logp=archive[f'step{step}_logp_allowed']
            logits=archive[f'step{step}_logits_allowed']
            denominator=archive[f'step{step}_full_vocab_lse_fp64']
            assert logp.shape==logits.shape==(20,len(allowed))
            difference=np.abs(logits.astype('f8')-denominator[:,None]-logp.astype('f8'))
            assert float(difference.max())<0.000244140625
            max_reference=max(max_reference,float(difference.max()))
            cumulative=logp+scores[:,None]
            expected=np.asarray(r['top40_scores'],dtype='<f4').ravel()
            ordered=np.sort(cumulative.ravel())[::-1]
            if len(ordered)<40:ordered=np.pad(ordered,(0,40-len(ordered)),constant_values=-np.inf)
            assert np.array_equal(ordered[:40],expected),(directory,step,'all legal pruning scores')
            tokens=np.asarray(r['top40_tokens']).ravel();parents=np.asarray(r['top40_parents']).ravel()
            by_token={int(token):i for i,token in enumerate(allowed)}
            for token,parent,value in zip(tokens,parents,expected):
                if math.isfinite(float(value)):
                    assert int(token) in by_token
                    assert cumulative[int(parent),by_token[int(token)]]==value
            scores=np.asarray(r['native_scores'],dtype='<f4').ravel()
            pruning_steps+=1;beam_rows+=20
    assert scorer['ordered_candidates_equal'] and scorer['unnormalized_top40_sums_exact']
assert pruning_steps==100 and beam_rows==2000

index=read(ROOT/'results/Beauty.index.json')
widths=Counter(''.join(sid) for sid in index.values())
token_names=sorted({token for sid in index.values() for token in sid})
id_to_name={i+32000:token for i,token in enumerate(token_names)}
slots=[{sid[i] for sid in index.values()} for i in range(4)]
with (ROOT/'results/metrics/per_user.csv').open() as f:
    metrics={(r['condition'],int(r['row_idx'])):r for r in csv.DictReader(f)}
conditions=['normal','shuffle2','shuffle3a','shuffle3b','shuffle4']
counts=Counter();axes=[];maximum=0.
for mode in conditions:
    rows=[json.loads(line) for line in (ROOT/f'results/generation/final/{mode}/predictions.rank0.jsonl').read_text().splitlines()]
    axes.append([row['row_idx'] for row in rows])
    assert len(rows)==12
    for row in rows:
        assert row['target']==''.join(index[str(row['target_item_id'])])
        assert row['beam']['actual_source_ids']==[row['input_token_ids']]
        assert row['beam']['actual_source_positions']==[list(range(len(row['input_token_ids'])))]
        candidates=row['candidates'];assert len(candidates)==20
        assert row['sorted_generation_order']==list(range(20))
        sids=[]
        for i,c in enumerate(candidates):
            assert c['generation_order']==i and c['eos_position']==4
            assert len(c['generated_token_ids'])==5 and c['generated_token_ids'][-1]==2
            names=[id_to_name[t] for t in c['generated_token_ids'][:4]]
            assert all(name in slots[j] for j,name in enumerate(names))
            assert ''.join(names)==c['sid']==c['raw_decoded'].strip().replace(' ','')
            sids.append(c['sid'])
        assert [c['sequence_score'] for c in candidates]==sorted([c['sequence_score'] for c in candidates],reverse=True)
        hits=[i for i,sid in enumerate(sids,1) if sid==row['target']]
        rank=min(hits,default=0);width=widths[row['target']]
        start=sum(widths.get(sid,1) for sid in sids[:rank-1]) if rank else 0
        expected={f'hit@{k}':float(0<rank<=k) for k in [1,5,10,20]}
        for k in [5,10,20]:
            expected[f'ndcg@{k}']=sum(1/math.log2(i+1) for i in hits if i<=k)
            expected[f'mrr@{k}']=1/rank if 0<rank<=k else 0.
            credit=min(width,max(0,k-start)) if rank else 0
            expected[f'ItemHit@{k}']=credit/width
            expected[f'ItemNDCG@{k}']=sum(1/math.log2(start+i+1) for i in range(1,credit+1))/width
        actual=metrics[(mode,row['row_idx'])]
        assert int(actual['first_target_rank'])==rank
        assert len(expected)==16
        maximum=max(maximum,*(abs(value-float(actual[key])) for key,value in expected.items()))
        counts['rows']+=1;counts['candidates']+=20;counts['metric_values']+=16
        counts['off_catalog']+=sum(sid not in widths for sid in sids)
        counts['hit_rows']+=rank>0
assert all(axis==axes[0] for axis in axes) and len(set(axes[0]))==12
assert len(metrics)==60 and maximum<1e-13
assert counts['rows']==60 and counts['candidates']==1200 and counts['metric_values']==960

result=dict(status='PASS',scope='PACKAGING_AND_CPU_NUMERIC_CONSISTENCY_ONLY',
    provenance_records_checked=checked,original_model_experiments_rerun=False,
    exact_tensor_extraction_roundtrip='PASS',q_witnesses=q,
    beam_fixtures=20,beam_rows=beam_rows,pruning_steps=pruning_steps,
    every_legal_token_pruning_and_recorded_parent_score='PASS',
    extracted_legal_logprob_vs_full_vocab_fp64_denominator_max=max_reference,
    real_predictions_and_metrics=dict(counts),metric_difference_max=maximum,
    reused_nonzero_cce_fixtures=read(ROOT/'evidence/reviews/nonauthor/final-metrics-independent-review.json'),
    research_state='PARTIAL_UNCHANGED',web_second_review='PENDING',
    limitations=['No model/optimizer loads and no new model review.',
      '20 saved beam fixtures support all legal-token pruning checks; 40 fixed-prefix native comparison raw paired matrices were not retained by the original run.',
      'FP64 normalizers are CPU extractions from full saved vocab logits; non-position-legal raw values remain in the original archive.',
      'Restore audit is reviewed from actual existing records, not newly rerun or asserted from absent complete cursor20 checkpoint.'])
args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='reused_nonzero_cce_fixtures'},indent=2))
