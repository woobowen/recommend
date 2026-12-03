"""Read-only nonauthor check of every bounded raw generation row and its CPU metrics."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path


CONDITIONS = ('normal', 'shuffle2', 'shuffle3a', 'shuffle3b', 'shuffle4')
CUTOFFS = (5, 10, 20)


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def candidates(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def named_events(path, event):
    return [json.loads(line) for line in path.read_text().splitlines()
            if line.startswith('{"event":') and json.loads(line)['event'] == event]


def primary(sids, target, sizes):
    hits = [rank for rank, sid in enumerate(sids, 1) if sid == target]
    first_rank = hits[0] if hits else 0
    item_index = sum(sizes.get(sid, 1) for sid in sids[:first_rank - 1]) if hits else 0
    width = sizes[target]
    out = {f'hit@{k}': float(0 < first_rank <= k) for k in (1, *CUTOFFS)}
    for k in CUTOFFS:
        out[f'ndcg@{k}'] = sum((1 / math.log2(rank + 1)) for rank in hits if rank <= k)
        out[f'mrr@{k}'] = 1 / first_rank if 0 < first_rank <= k else 0.
        credit = max(0, min(width, k - item_index)) if hits else 0
        out[f'ItemHit@{k}'] = credit / width
        out[f'ItemNDCG@{k}'] = sum(
            1 / math.log2(item_index + offset + 1) for offset in range(1, credit + 1)
        ) / width
    assert len(out) == 16
    return out


def original_committed(generation, assignments):
    chunks = sorted(generation.joinpath('chunks').iterdir())
    assert len(chunks) == 4
    assert not (generation / 'final').exists(), 'Original publication state differs from failed gate'
    spec_sha = sha(generation / 'generation-spec.json')
    gathered = {condition: [] for condition in CONDITIONS}
    chunk_receipts = {}
    for ordinal, chunk in enumerate(chunks):
        receipt = load(chunk / 'chunk.json')
        assert receipt['spec_sha256'] == spec_sha and receipt['ordinal'] == ordinal
        assert receipt['assignment'] == assignments[ordinal * 3:(ordinal + 1) * 3]
        assert set(receipt['files']) == set(CONDITIONS)
        chunk_receipts[chunk.name] = sha(chunk / 'chunk.json')
        for condition, expected in receipt['files'].items():
            p = chunk / (condition + '.jsonl')
            assert p.stat().st_size == expected['bytes'] and sha(p) == expected['sha256']
            rows = candidates(p)
            assert [r['row_idx'] for r in rows] == receipt['assignment']
            gathered[condition].extend(rows)
    return gathered, chunk_receipts


def run(args):
    assignments = load(args.assignment)
    train_receipt = load(args.output / 'training/complete.json')
    data = load(args.beauty / 'Beauty.index.json')
    multiplicities = Counter(''.join(tokens) for tokens in data.values())
    names = sorted({token for sid in data.values() for token in sid})
    ids = {name: token for token, name in enumerate(names, 32000)}
    slots = [{ids[sid[i]]: sid[i] for sid in data.values()} for i in range(4)]
    generation = args.output / 'generation'
    spec = load(generation / 'generation-spec.json')
    runtime_attempts = {item['resumed_after_chunks']: item for item in
                        (load(p) for p in generation.glob('attempts/*/attempt.json'))}
    assert set(runtime_attempts) == {0, 1}
    digests = runtime_attempts[0]['strict_trainable_sha256']
    assert len(digests) == 470 and digests == runtime_attempts[1]['strict_trainable_sha256']
    selected_sha = train_receipt['selected_sha256']
    assert spec['assignment'] == assignments and spec['binding']['selection'] == selected_sha
    requests = [load(p / 'request.json') for p in (args.job1, args.job2)]
    for index, (request, job) in enumerate(zip(requests, (args.job1, args.job2), strict=True)):
        status = load(job / 'status.json')
        failed = index == 1 and args.committed
        assert status['status'] == ('FAILED' if failed else 'SUCCEEDED')
        assert status['exit_code'] == int(failed) and status['cleanup']['verified']
        assert status['worker_may_be_live'] is False
        if failed:
            text = (job / 'work.log').read_text()
            assert 'ValueError: beam cohort divergence: no_cache' in text
        folder = Path(request['cwd']) / 'lc_rec/beauty_llama_ed'
        required = {Path(x['path']): x['sha256'] for x in request['inputs']}
        assert sha(folder / 'generate.py') == required[folder / 'generate.py']
        assert sha(args.assignment) == required[args.assignment]
    assert requests[0]['capture_version'] == requests[1]['capture_version'] == spec['binding']['commit']
    assert [e['committed'] for e in named_events(args.job1 / 'work.log', 'chunk')] == [1]
    after = named_events(args.job2 / 'work.log', 'chunk')
    assert [e['committed'] for e in after] == [2, 3, 4] and all(e['prior'] == 1 for e in after)
    if args.committed:
        real, chunk_receipts = original_committed(generation, assignments)
        probe = None
    else:
        complete = load(generation / 'final/completion.json')
        for name, fingerprint in complete['files'].items():
            path = generation / 'final' / name
            assert path.stat().st_size == fingerprint['bytes'] and sha(path) == fingerprint['sha256']
        probe, = named_events(args.job2 / 'work.log', 'generation_probe')
        chunk_receipts = None
        real = {condition: candidates(generation / 'final' / condition / 'predictions.rank0.jsonl')
                for condition in CONDITIONS}
    with (args.metrics / 'per_user.csv').open(newline='') as stream:
        indexed = {(row['condition'], int(row['row_idx'])): row for row in csv.DictReader(stream)}
    assert set(indexed) == {(condition, i) for condition in CONDITIONS for i in assignments}
    diagnostics = Counter()
    measured_lengths = []
    maximum = 0.
    for mode in CONDITIONS:
        assert [r['row_idx'] for r in real[mode]] == assignments
        for row, normal in zip(real[mode], real['normal'], strict=True):
            number = row['row_idx']
            target = ''.join(data[str(row['target_item_id'])])
            assert row['target'] == normal['target'] == target and row['user_id'] == normal['user_id']
            diagnostics['colliding_target_rows'] += multiplicities[target] > 1
            if mode != 'normal':
                if not row['shuffle']['input_changed']:
                    assert row['candidates'] == normal['candidates']
                    diagnostics['natural_identity_rows_matched'] += 1
                else:
                    assert row['input_token_ids'] != normal['input_token_ids']
                    diagnostics['nonidentity_rows'] += 1
            inputs, trace = row['input_token_ids'], row['beam']
            assert trace['actual_source_ids'] == [inputs] and trace['actual_source_masks'] == [[1] * len(inputs)]
            assert trace['actual_source_positions'] == [list(range(len(inputs)))]
            assert trace['encoder_calls'] == trace['source_count'] == 1 and trace['beam_expansion'] == 20
            assert trace['cross_cache'] is True and trace['self_cache'] is True
            assert len(trace['ancestry']) == 5
            assert all(len(step[0]) == 20 and all(0 <= parent < 20 for parent in step[0])
                       for step in trace['ancestry'])
            measured_lengths.append(len(inputs))
            ranked = row['candidates']
            assert len(ranked) == 20
            score_order = sorted(range(20), key=lambda i: ranked[i]['sequence_score'], reverse=True)
            assert row['sorted_generation_order'] == score_order
            sids = []
            for j, source_order in enumerate(score_order):
                candidate = ranked[source_order]
                pred = candidate['generated_token_ids']
                assert candidate['generation_order'] == source_order
                assert len(pred) == 5 and pred[-1] == 2 and candidate['eos_position'] == 4
                assert math.isfinite(candidate['sequence_score']), (mode, number, j)
                sid = ''.join(slot[token] for slot, token in zip(slots, pred[:4], strict=True))
                assert sid == candidate['sid'] == candidate['raw_decoded'].strip().replace(' ', '')
                diagnostics['off_catalog_candidates'] += sid not in multiplicities
                diagnostics['colliding_candidates'] += multiplicities[sid] > 1
                sids.append(sid)
            assert row['relevance'] == [int(sid == target) for sid in sids]
            diagnostics['repeated_candidates'] += len(sids) - len(set(sids))
            independent = primary(sids, target, multiplicities)
            maximum = max(maximum, *(abs(score - float(indexed[mode, number][name]))
                                    for name, score in independent.items()))
    assert maximum <= 1e-13
    result = dict(status='PASS_COMMITTED_ROWS_ONLY' if args.committed else 'PASS_PUBLISHED_ROWS',
                  original_generation_job='FAILED' if args.committed else 'SUCCEEDED',
                  selected_sha256=selected_sha, users=len(assignments),
                  candidates=sum(len(v) * 20 for v in real.values()), rules=dict(diagnostics),
                  source_length_range=[min(measured_lengths), max(measured_lengths)],
                  maximum_per_user_metric_difference=maximum, resumed_prior_chunks=1,
                  raw_chunk_receipts=chunk_receipts, strict_reload_tensor_digests_matched=len(digests))
    if probe:
        result.update(visibility=probe['visibility'], beam_paths={
            path: [dict(common=row['common'], max_abs_score_drift=row['max_abs_score_drift'],
                        same_order=row['same_order']) for row in samples]
            for path, samples in probe['paths'].items()},
            teacher_score_maximum_error=max(v['max_abs'] for v in probe['teacher_scoring']),
            memory=probe['memory'])
    print(json.dumps(result, allow_nan=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('output', 'assignment', 'beauty', 'metrics', 'job1', 'job2'):
        ap.add_argument('--' + name, type=Path, required=True)
    ap.add_argument('--committed', action='store_true', help='Audit the original four chunks after failed publication')
    run(ap.parse_args())


if __name__ == '__main__':
    main()
