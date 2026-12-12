"""Read only frozen evidence. Args: GRID SID Order directory and grid-sid-export.json."""
import collections
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import struct
import sys
import time

assert __debug__
start = time.perf_counter()
root, exported = map(Path, sys.argv[1:])
catalogs = json.loads(exported.read_bytes())
report = dict(python=platform.python_version(), platform=platform.system(), argv=sys.argv,
              export_sha256=hashlib.sha256(exported.read_bytes()).hexdigest(),
              suffix={}, paired={}, histogram_comparisons={})
for group, dataset in [('G1','beauty'), ('G3','instruments')]:
    axis_ids = []
    for condition, prefix in [('S2',2), ('S3b',1)]:
        folder = root/'Seed 42 Shuffle Supplement'/'formal-r0'/group/condition
        evidence = json.loads((folder/'preflight.json').read_bytes())
        binding = json.loads((folder/'binding.json').read_bytes())
        assert evidence['full_test'] and evidence['eval_seed'] == 2026
        assert binding['files'][binding['sid']] == catalogs[dataset]['sha256']
        assert binding['files'][binding['checkpoint']] == evidence['checkpoint_sha256']
        catalog = catalogs[dataset]['catalog']
        legal = set(map(tuple,catalog))
        assert len(legal)==len(catalog)
        words = [''.join(x) for x in itertools.permutations('1234') if x[:prefix]==tuple('1234'[:prefix])]
        hist = collections.Counter()
        sums = collections.Counter()
        seen = set()
        axis, raw = hashlib.sha256(), hashlib.sha256()
        invalid = repeats = invalid_rows = ties = 0
        with gzip.open(folder/'candidates.jsonl.gz','rb') as f:
            for j, data in enumerate(f):
                raw.update(data)
                row = json.loads(data)
                uid = row['user_id']
                assert uid not in seen and j == row['row']
                seen.add(uid)
                target = row['target_sid']
                assert 0 <= row['target_item'] < len(catalog)
                assert catalog[row['target_item']] == target
                axis.update(json.dumps([row[k] for k in ('user_id','target_item','target_sid','history_sid','history_mask')],
                                       separators=(',',':')).encode()+b'\n')
                padded = False
                for pos,(sid,mask,permutation) in enumerate(zip(row['history_sid'],row['history_mask'],row['permutation'],strict=True)):
                    word = ''.join(str(n+1) for n in permutation)
                    if any(mask):
                        assert not padded and all(mask) and tuple(sid) in legal
                        token = f'2026|{dataset}|{uid}|{pos}|keep{prefix}_shuffle_suffix'
                        assert word == words[int(hashlib.sha256(token.encode()).hexdigest(),16)%len(words)]
                        hist[word]+=1
                    else:
                        padded=True
                        assert word=='1234' and sid==[-1]*4
                assert row['score_dtype']=='torch.float32'
                scores=struct.unpack('<10f', bytes.fromhex(row['scores_hex']))
                assert all(math.isfinite(t) and 0<=t<=1 for t in scores)
                candidates = list(map(tuple,row['candidate_sid']))
                assert len(candidates)==10
                n_invalid=sum(t not in legal for t in candidates)
                invalid+=n_invalid
                invalid_rows+=int(n_invalid>0)
                repeats+=len(candidates)-len(set(candidates))
                ties+=int(len(set(scores))<10)
                hits=[v==tuple(target) for v in candidates]
                for k in [5,10]:
                    idx=row['topk_indices'][str(k)]
                    assert len(idx)==len(set(idx))==k and min(idx)>=0 and max(idx)<10
                    assert [scores[t] for t in idx] == sorted(scores,reverse=True)[:k]
                    n=min(k,sum(hits))
                    sums[f'test/recall@{k}']+=sum(hits[t] for t in idx)/max(1,n)
                    sums[f'test/ndcg@{k}']+=(sum(1/math.log2(i+2) for i,t in enumerate(idx) if hits[t]) /
                                             sum(1/math.log2(i+2) for i in range(n)) if n else 0)
        n=len(seen)
        assert n==binding['expected_users']==evidence['users']
        assert raw.hexdigest()==evidence['candidate_identity_sha256']
        axis_ids.append(axis.hexdigest())
        replay={k:v/n for k,v in sums.items()}
        delta=max(abs(replay[k]-evidence['metrics'][k]) for k in sums)
        assert delta <= 1e-7
        report['suffix'][dataset+'/'+condition]=dict(rows=n, candidate_slots=10*n, slots_not_in_catalog=invalid,
            rows_with_non_catalog=invalid_rows, duplicate_slots=repeats, rows_with_tied_scores=ties,
            native_checkpoint=evidence['checkpoint_sha256'], sid_container=catalogs[dataset]['sha256'],
            candidate_text=raw.hexdigest(), axis_sha256=axis.hexdigest(), replay=replay,
            max_abs_delta=delta, history_count=sum(hist.values()), histogram=hist)
    assert axis_ids[0]==axis_ids[1]
    report['paired'][dataset]=axis_ids[0]
for dataset in ('beauty','toys','instruments'):
    for name,prefix in (('S2',2),('S3b',1)):
        key=dataset+'/'+name
        hists={}
        for arch in ('causal','decoder'):
            for seed in ((42,43) if dataset=='instruments' else (42,)):
                if dataset=='toys' or seed==43:
                    base=root/'Follow-up'/'followup'/f'{dataset}-{arch}-seed{seed}'/('keep1_formal_v1' if prefix==1 else 'formal_v1')
                else:
                    base=root/'Follow-up'/'prior_suffix'/f'{arch}-{dataset}'/'formal_v1'
                record=json.loads((base/'run'/f'test_keep{prefix}_shuffle_suffix.json').read_bytes())
                assert record['full_test'] and record['shuffle_calls']==2*record['batches']
                assert all(v%2==0 for v in record['permutation_applications'].values())
                hists[f'{arch}-{seed}']={k:v//2 for k,v in record['permutation_applications'].items()}
        if key in report['suffix']:
            hists['native-42']=report['suffix'][key]['histogram']
        assert all(x==hists['causal-42'] for x in hists.values())
        report['histogram_comparisons'][key]=dict(roles=list(hists), per_pass=hists['causal-42'])
report['wall_seconds']=time.perf_counter()-start
print(json.dumps(report,ensure_ascii=False,indent=2))
