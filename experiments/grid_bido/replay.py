"""Offline recomputation. Uses only the standard library, no GPU or network."""
from collections import Counter
import hashlib
from itertools import permutations
import json
import math
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
CONDITIONS = json.loads((HERE/'settings.json').read_text())['conditions']


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def order(name, d, uid, pos):
    a,b,mode = {'S2':(2,4,'keep2_shuffle_suffix'), 'S3a':(0,3,'shuffle_3'),
                'S3b':(1,4,'keep1_shuffle_suffix'), 'S4':(0,4,'shuffle_4')}[name]
    options = list(permutations(range(a,b)))
    h = hashlib.sha256(f'2026|{d}|{uid}|{pos}|{mode}'.encode()).hexdigest()
    return list(range(a))+list(options[int(h,16)%len(options)])+list(range(b,4))


def recalc(batches, mode, d, catalog, frozen):
    test_axis = lines(HERE/'history'/d/'test-prefix.jsonl')
    inverse = {tuple(x):i for i,x in enumerate(catalog)}
    assert len(inverse)==len(catalog)
    distinct_lists, distinct_scores, legal = set(),set(),set()
    axis, count, by_order, metrics = [], Counter(), Counter(), Counter()
    test = mode in CONDITIONS and mode!='Normal'
    for i, batch in enumerate(batches):
        assert batch['batch']==i and len(batch['rows'])==8
        for row in batch['rows']:
            assert row['index']==len(axis)
            uid, target = row['uid'], row['target']
            axis.append([uid,row['n'],row['history_sha'],target,row['target_item']])
            if test:
                expected = [order(mode,d,uid,j) for j in range(row['n'])]
                assert expected==row['perm']
                by_order.update(''.join(str(v+1) for v in x) for x in expected)
            else:
                assert row['perm'] is None
            ids, scores = row['ids'],row['scores']
            assert len(ids)==len(scores)==len(row['items'])==10 and len(target)==4
            assert all(len(x)==4 and all(0<=a<=255 for a in x) for x in ids)
            assert all(0<=s<=1 for s in scores)
            assert catalog[row['target_item']]==target
            assert row['items']==[inverse.get(tuple(x)) for x in ids]
            distinct_lists.add(tuple(map(tuple,ids)))
            distinct_scores.add(tuple(scores))
            legal.update(x for x in row['items'] if x is not None)
            if mode!='val-100' or row['index']<512:
                ref = (frozen['rows'] if mode=='val-100' else test_axis)[row['index']]
                assert uid==ref['user_id'] and row['target_item']==ref['target_item']
                if mode=='val-100':
                    assert target==ref['target_sid']
                codes = bytes(v for item in ref['history_items'] for v in catalog[item])
                assert hashlib.sha256(codes).hexdigest()==row['history_sha']
            hit = [int(x==target) for x in ids]
            assert hit==[int(x==row['target_item']) for x in row['items']]
            count.update(invalid=row['items'].count(None), duplicates=10-len(set(map(tuple,ids))),
                         tied_rows=int(len(set(scores))!=10))
            for k in (5,10):
                idx = row[f'top{k}']
                assert len(set(idx))==len(idx)==k and min(idx)>=0 and max(idx)<10
                assert [scores[j] for j in idx]==sorted(scores, reverse=True)[:k]
                r = min(k,sum(hit))
                dcg = sum(hit[j]/math.log2(l+2) for l,j in enumerate(idx))
                ideal = sum(1/math.log2(l+2) for l in range(r))
                metrics[f'recall@{k}']+=sum(hit[j] for j in idx)/max(1,r)
                metrics[f'ndcg@{k}']+=dcg/ideal if r else 0
    count.update(distinct_legal=len(legal), distinct_lists=len(distinct_lists), distinct_scores=len(distinct_scores))
    n = len(axis)
    assert len(set(x[0] for x in axis))==n
    prefix = 'test' if mode in CONDITIONS else 'val'
    values={f'{prefix}/{m}':v/n for m,v in metrics.items()}
    values[prefix+'/loss']=mean(b['ce'] for b in batches)
    return dict(rows=n, axis_sha=hashlib.sha256(json.dumps(axis).encode()).hexdigest(), counts=count,
                permutations=by_order, metrics=values)


def replay(root):
    result = read(root/'result.json')
    d = result['domain']
    assert result['completed'] and result['updates']==result['best_step']==100
    assert result['identity']['purpose']=='engineering-only'
    job = read(root/'runner/query.json')
    runtime = read(root/'runtime.json')
    request = read(root/'runner/request.json')
    assert job['exit_code']==0 and job['cleanup_verified'] and job['job_id']==runtime['job']==request['job_id']
    assert request['capture_version']==runtime['commit']==result['commit']
    assert result['sha256'] in (root/'external.txt').read_text().split()
    updates = lines(root/'updates.jsonl')
    assert [x['step'] for x in updates]==list(range(1,101))
    for u in updates:
        assert 0<u['grad_norm']<math.inf and len(u['micros'])==16
        assert all(0<x[0]<math.inf and 0<x[1]<=128 and 1<=x[2]<=29 for x in u['micros'])
        assert math.isclose(u['mean_ce'],mean(x[0] for x in u['micros']))
    restore = read(root/'restore.json')
    assert restore['best_step']==100 and not restore['unchanged_tensors']
    assert restore['optimizer_restored_states']==len(restore['max_grad_by_tensor'])
    assert min(restore['max_grad_by_tensor'].values())>0
    check=read(root/'checks.json')
    for k in ('B','archived_D'):
        obj=check[k]
        assert len(obj['layers'])==8 and all(l['max_forbidden']==0 for l in obj['layers'])
        assert len(obj['target_perturbations'])==4 and all(l['max_protected_delta']==0 for l in obj['target_perturbations'])
        assert obj['left_and_right_pad_max_delta']==0 and len(obj['beam']['trace'])==len(obj['forced'])==4
        assert (max(l['first_to_final_sep_max'] for l in obj['layers'])>0)==(k=='B')
    summary = {}
    frozen = read(HERE.parent/f'ipa_eight/formal_grid_axes/{d}.json')
    sid = read(HERE/'history/grid-sid-export.json')[d]
    inputs = read(root/'inputs.json')
    assert sid['sha256']==inputs['sid_sha']==frozen['sid_sha256']==result['identity']['sid_sha256']
    assert inputs['unique']==len(sid['catalog']) and inputs['binding']==frozen['item_mapping']
    assert inputs['axes']['test']['rows']==frozen['test_axis']['users']
    assert set(result['test'])==set(CONDITIONS)
    for mode in ['val-100',*CONDITIONS]:
        batches = lines(root/(mode+'.jsonl'))
        data = recalc(batches,mode,d,sid['catalog'],frozen)
        if mode=='Normal':
            baseline = [r for b in batches for r in b['rows']]
        elif mode in CONDITIONS:
            paired = list(zip(baseline, [r for b in batches for r in b['rows']]))
            data['changed_users']={k:sum(a[k]!=b[k] for a,b in paired) for k in ('scores','ids')}
            assert data['changed_users']['scores']>0
        if mode in CONDITIONS:
            saved=result['test'][mode]
            assert saved['sha256']==result['sha256'] and saved['rows']==data['rows']==1024
            assert saved['calls']==(0 if mode=='Normal' else len(batches)*2)
            if mode!='Normal':
                assert data['axis_sha']==summary['Normal']['axis_sha']
        else:
            saved=result['best_val']
            assert saved['rows']==data['rows']==2048
        delta={m:abs(saved['metrics'][m]-v) for m,v in data['metrics'].items()}
        # Float32 sequential accumulations in the native metrics vs float64 offline.
        assert all(x < (5e-5 if m.endswith('loss') else 1e-6) for m,x in delta.items()),delta
        summary[mode]=dict(data,abs_delta=delta)
    for name in list(CONDITIONS)[1:]:
        a,b=summary[name]['metrics'],summary['Normal']['metrics']
        summary[name]['paired_delta']={m:[a[m]-b[m],a[m]/b[m]-1 if b[m] else None] for m in b}
    return dict(dataset=d,commit=result['commit'],job=job['job_id'],windows=sum(x[1] for u in updates for x in u['micros']),
                beam_slot_mismatches={k:check[k]['beam']['mismatched_slots'] for k in ('B','archived_D')},
                summaries=summary)


if __name__=='__main__':
    for p in sys.argv[1:] or sorted((HERE/'results').glob('grid-bido-*/')):
        p=Path(p)
        a=replay(p)
        print(json.dumps(a,sort_keys=True,allow_nan=False))
