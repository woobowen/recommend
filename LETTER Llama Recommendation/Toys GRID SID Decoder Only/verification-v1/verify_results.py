"""Verify saved LETTER predictions, paired inputs, and published metrics."""
import argparse
import csv
from hashlib import sha256
from itertools import zip_longest
import json
import math
from pathlib import Path

CONDITIONS = ('normal', 'shuffle2', 'shuffle3a', 'shuffle3b', 'shuffle4')
CUTOFFS = (5, 10, 20)
METRICS = tuple(f'{metric}@{cutoff}' for metric in ('hit', 'ndcg') for cutoff in CUTOFFS)
SHARED = ('row', 'user_id', 'target', 'original_input_sha256', 'input_sha256', 'permutations')


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as stream:
        result = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
        return result.hexdigest()


def records(folder):
    for part in sorted(folder.glob('part-*.json')):
        yield from read_json(part)


def verify_row(row, index, user, catalog):
    if (row['row'], row['user_id'], row['target']) != (index, *user):
        raise ValueError(f'Test row identity differs at row {index}')
    candidates, scores = row['candidates'], row['scores']
    if len(candidates) != 20 or len(scores) != 20 or not all(map(math.isfinite, scores)):
        raise ValueError(f'Invalid Beam20 output at row {index}')
    if sum(c in catalog for c in candidates) != row['catalog_candidates']:
        raise ValueError(f'Incorrect catalog candidate count at row {index}')
    ranked = sorted(zip(candidates, scores), key=lambda x: -x[1])
    hits = [candidate == row['target'] for candidate, _ in ranked]
    values = {}
    for cutoff in CUTOFFS:
        values[f'hit@{cutoff}'] = float(any(hits[:cutoff]))
        values[f'ndcg@{cutoff}'] = sum(hit / math.log2(pos + 2)
                                       for pos, hit in enumerate(hits[:cutoff]))
    for key, value in values.items():
        if not math.isclose(value, row['metrics'][key], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f'Saved per-user {key} differs at row {index}')
    return values, row['catalog_candidates']


def verify(root, preflight):
    data = root / 'data/Toys'
    input_files = read_json(data / 'provenance.json')['files']
    for name, expected in input_files.items():
        if digest(data / name) != expected:
            raise ValueError(f'Input digest differs for {name}')
    indices = read_json(data / 'Toys.index.json')
    users = [(user, ''.join(indices[str(sequence[-1])]))
             for user, sequence in read_json(data / 'Toys.inter.json').items()]
    if preflight:
        users = users[:4]
    catalog = {''.join(sid) for sid in indices.values()}
    names = ('causal', 'bidirectional')
    label = 'preflight_eval_micro8' if preflight else 'testing'
    evaluations = [root / name / label for name in names]
    summaries = [read_json(p / 'evaluation_result.json') for p in evaluations]
    if not all(summary['complete'] and summary['users_per_condition'] == len(users)
               for summary in summaries):
        raise ValueError('One or both mode summaries are incomplete')
    output = []
    normal_inputs = []
    for condition in CONDITIONS:
        totals = [{key: 0. for key in METRICS} for _ in names]
        total_candidates = [0 for _ in names]
        folders = [evaluation / condition for evaluation in evaluations]
        actual_count = 0
        for index, (causal, bidirectional) in enumerate(zip_longest(*(records(p) for p in folders))):
            if index >= len(users) or causal is None or bidirectional is None:
                raise ValueError(f'Unexpected row coverage for {condition} at row {index}')
            if any(causal[key] != bidirectional[key] for key in SHARED):
                raise ValueError(f'Models received different {condition} input at row {index}')
            original = causal['original_input_sha256']
            if condition == 'normal':
                if original != causal['input_sha256']:
                    raise ValueError(f'Normal input changed at row {index}')
                normal_inputs.append(original)
            elif original != normal_inputs[index]:
                raise ValueError(f'Shuffle input source changed at row {index}')
            for i, record in enumerate((causal, bidirectional)):
                values, valid = verify_row(record, index, users[index], catalog)
                for key, value in values.items():
                    totals[i][key] += value
                total_candidates[i] += valid
            actual_count += 1
        if actual_count != len(users):
            raise ValueError(f'Expected {len(users)} rows but found {actual_count} in {condition}')
        for i, name in enumerate(names):
            current = summaries[i]['results'][condition]
            metrics = {key: value / actual_count for key, value in totals[i].items()}
            for key, value in metrics.items():
                if not math.isclose(value, current['metrics'][key], rel_tol=0, abs_tol=1e-12):
                    raise ValueError(f'Saved aggregate {key} differs for {name}/{condition}')
            candidate_rate = total_candidates[i] / (20 * actual_count)
            if not math.isclose(candidate_rate, current['catalog_candidate_fraction'],
                                rel_tol=0, abs_tol=1e-12):
                raise ValueError(f'Candidate count differs for {name}/{condition}')
            output.append(dict(model=name, condition=condition, users=actual_count,
                               **metrics, catalog_candidate_fraction=candidate_rate))
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args()
    output = verify(args.run, args.preflight)
    if args.csv:
        with args.csv.open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=output[0].keys())
            writer.writeheader()
            writer.writerows(output)
    print(json.dumps({'verified': True, 'model_condition_pairs': len(output),
                      'users_per_condition': output[0]['users'],
                      'candidate_count': sum(r['users'] * 20 for r in output)}))


if __name__ == '__main__':
    main()

