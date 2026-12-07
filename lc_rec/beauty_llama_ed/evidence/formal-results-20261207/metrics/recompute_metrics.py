#!/usr/bin/env python3
"""Recompute all ED metrics from the portable candidates without a project evaluator."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from capture_predictions import (
    ACTIVE, BEAMS, FROZEN_AXIS, FROZEN_DATA, FROZEN_REPLAY, MODES, USERS,
    draw, file_identity, hashed, read, require, source_for, vocabulary,
)

CUTOFFS = (5, 10, 20)
KEYS = [f'hit@{k}' for k in (1, *CUTOFFS)] + [
    f'{m}@{k}' for m in ('ndcg', 'mrr', 'ItemHit', 'ItemNDCG') for k in CUTOFFS]
TOLERANCE = 1e-13


def score(candidates, target, catalog_count):
    relevant = [rank for rank, sid in enumerate(candidates, 1) if sid == target]
    first = relevant[0] if relevant else 0
    values = [float(0 < first <= k) for k in (1, *CUTOFFS)]
    values.extend(math.fsum(1. / math.log2(r + 1) for r in relevant if r <= k) for k in CUTOFFS)
    values.extend(1. / first if 0 < first <= k else 0. for k in CUTOFFS)
    width = catalog_count[target]
    # Evaluate expected item-level credit by enumerating the possible item
    # positions of the first matching SID. Invalid SIDs consume one rank.
    preceding = sum(catalog_count.get(sid, 1) for sid in candidates[:first - 1]) if first else 0
    ranks = tuple(preceding + i for i in range(1, width + 1)) if first else ()
    values.extend(sum(k >= r for r in ranks) / width for k in CUTOFFS)
    values.extend(math.fsum(1. / math.log2(r + 1) for r in ranks if r <= k) / width for k in CUTOFFS)
    return first, values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('report', type=Path)
    parser.add_argument('--arrays', type=Path, help='Optional independent arrays for downstream checks')
    args = parser.parse_args()
    path = args.capture
    candidates_file = path / 'candidates.jsonl.gz'
    receipt = read(path / 'capture-receipt.json')
    require(file_identity(candidates_file) == receipt['candidate_projection'], 'projection transport identity')
    index_file = path / 'frozen' / 'Beauty.index.json'
    require(file_identity(index_file)['sha256'] == FROZEN_DATA[index_file.name], 'catalog SHA')
    index = read(index_file)
    by_token, by_symbol, allowed = vocabulary(index)
    catalog = Counter(tuple(s) for s in index.values())
    original = path / 'official'
    completion = read(original / 'completion.json')
    require(file_identity(original / 'completion.json')['sha256'] == receipt['publication']['metrics']['sha256'],
            'metric completion identity')
    for name, info in completion['files'].items():
        require(file_identity(original / name) == {key: info[key] for key in ('sha256', 'bytes')},
                name, 'formal metric transport')
    reference = np.load(original / 'arrays.npz', allow_pickle=False)
    stored = reference['per_user_values']
    stored_ranks = reference['first_target_rank']
    shape = (len(MODES), USERS, len(KEYS))
    require(stored.shape == shape and stored.dtype == np.float64 and stored_ranks.shape == shape[:2] and
            list(reference['metric']) == KEYS and list(reference['condition']) == list(MODES) and
            np.array_equal(reference['row_idx'], np.arange(USERS)), 'formal numeric axes')
    values = np.empty(shape, dtype=np.float64)
    ranks = np.empty(shape[:2], dtype=np.int64)
    users, targets, sids = [], [], []
    digest = hashlib.sha256()
    diag = {mode: Counter() for mode in MODES}
    with gzip.open(candidates_file, 'rb') as stream, \
            gzip.open(path / 'frozen' / 'inputs.jsonl.gz', 'rb') as replay, \
            (path / 'frozen' / 'visible-history.csv').open(newline='') as hstream:
        for i, (line, expected, history) in enumerate(zip(stream, replay, csv.DictReader(hstream), strict=True)):
            digest.update(expected)
            row, user, item, sid, normal, conditions = json.loads(line)
            frozen = json.loads(expected)
            target = tuple(index[item])
            require(i == row == frozen['row_idx'] and user == frozen['user_id'] == history['user_id']
                    and sid == ''.join(target) == frozen['target'] and item == history['target_item_id']
                    and len(conditions) == len(MODES) and len(normal) == frozen['encoded_length']
                    and hashed(normal) == frozen['original_sha256'], row, 'fixed user/target/Prompt0')
            users.append(user)
            targets.append(item)
            sids.append(sid)
            normal_context = [j for j, t in enumerate(normal) if t in by_token]
            wanted_context = [by_symbol[s] for item_id in json.loads(history['visible_item_ids'])
                              for s in index[item_id]]
            require([normal[j] for j in normal_context] == wanted_context and
                    len(normal_context) == 4 * frozen['visible_history_length'] and
                    hashed([1] * len(normal)) == frozen['attention_mask_sha256'],
                    row, 'visible item order or mask')
            for mi, mode in enumerate(MODES):
                perms, beams, order, _seconds, overrides = conditions[mi]
                expected_cond = frozen['conditions'][mode] if mi else dict(
                    permutation_ids=[], input_changed=False, input_sha256=frozen['original_sha256'])
                expected_ids = [draw(len(ACTIVE[mi]), row, j)
                                for j in range(frozen['visible_history_length'])] if mi else []
                source = source_for(normal, normal_context, mi, perms)
                require(perms == expected_ids == expected_cond['permutation_ids'] and
                        hashed(source) == expected_cond['input_sha256'] and
                        (source != normal) is expected_cond['input_changed'], row, mode, 'frozen V2')
                natural_identity = mi and source == normal
                if natural_identity:
                    require(conditions[0][1:3] == [beams, order] and conditions[0][4] == overrides,
                            row, mode, 'identity candidate scores and ranks')
                require(len(beams) == BEAMS and
                        order == sorted(range(BEAMS), key=lambda b: (-beams[b][-1], b)), row, mode, 'order')
                ranked_sids = []
                for b in order:
                    a, c, d, e, log_score = beams[b]
                    token_ids = (a, c, d, e)
                    require(math.isfinite(log_score) and log_score <= 0. and
                            all(token in slot for token, slot in zip(token_ids, allowed, strict=True)),
                            row, mode, b, 'beam token constraints')
                    ranked_sids.append(tuple(by_token[t] for t in token_ids))
                diag[mode].update(rows=1, candidates=len(ranked_sids), identity_predictions=int(bool(natural_identity)),
                                  outside_catalog=sum(s not in catalog for s in ranked_sids),
                                  duplicate_sids=len(ranked_sids)-len(set(ranked_sids)),
                                  collision_target=int(catalog[target] > 1),
                                  collision_candidate=sum(catalog[s] > 1 for s in ranked_sids))
                ranks[mi, i], values[mi, i] = score(ranked_sids, target, catalog)
    require(len(users) == len(set(users)) == USERS and hashed(users) == FROZEN_AXIS
            and digest.hexdigest() == FROZEN_REPLAY['inputs.jsonl'], 'complete frozen raw user axis or replay bytes')
    require(all(np.array_equal(reference[key], axis) for key, axis in
                (('user_id', users), ('target_item_id', targets), ('target_sid', sids))) and
            np.array_equal(ranks, stored_ranks), 'formal vs recomputed row metadata or ranks')
    reference.close()
    for mode, counts in diag.items():
        require(all(count == receipt['conditions'][mode][key] for key, count in counts.items()), mode, 'diagnostics')
    max_per_user = float(np.max(np.abs(values - stored)))
    max_csv = 0.
    with (original / 'per_user.csv').open(newline='') as stream:
        records = csv.DictReader(stream)
        expected_rows = ((i, j) for j in range(USERS) for i in range(len(MODES)))
        for raw, (i, j) in zip(records, expected_rows, strict=True):
            require((raw['condition'], int(raw['row_idx']), raw['user_id'], raw['target_item_id'],
                     raw['target_sid'], int(raw['first_target_rank'])) ==
                    (MODES[i], j, users[j], targets[j], sids[j], ranks[i, j]), 'formal CSV axis')
            observed = np.array([float(raw[key]) for key in KEYS])
            require(np.array_equal(observed, stored[i, j]), 'formal CSV and NPZ disagree')
            max_csv = max(max_csv, float(np.max(np.abs(observed - values[i, j]))))
    aggregate = [[math.fsum(column) / USERS for column in values[i].T] for i in range(len(MODES))]
    max_summary = 0.
    with (original / 'metrics.csv').open(newline='') as stream:
        for mi, (mode, row) in enumerate(zip(MODES, csv.DictReader(stream), strict=True)):
            require(row['condition'] == mode, mode, 'formal aggregate axes')
            max_summary = max(max_summary, *(abs(float(row[key]) - value)
                                             for key, value in zip(KEYS, aggregate[mi], strict=True)))
    require(max(max_per_user, max_csv, max_summary) <= TOLERANCE, 'metric numerical discrepancy')
    result = dict(status='PASS', users_per_condition=USERS, user_axis_sha256=FROZEN_AXIS,
                  verified_user_condition_rows=USERS*len(MODES), verified_candidates=USERS*len(MODES)*BEAMS,
                  verified_metric_values=values.size, metric_keys=KEYS, candidate_diagnostics=diag,
                  exact_metric_value_count=int(np.count_nonzero(values == stored)),
                  max_absolute_per_user_difference_npz=max_per_user,
                  max_absolute_per_user_difference_csv=max_csv, max_absolute_aggregate_difference=max_summary,
                  comparison_tolerance=TOLERANCE, ranks_equal=True, all_formal_csv_and_npz_values_identical=True,
                  recomputed_metrics=dict(zip(MODES, (dict(zip(KEYS, row)) for row in aggregate))))
    if args.arrays is not None:
        np.savez_compressed(args.arrays, condition=MODES, metric=KEYS, row_idx=np.arange(USERS),
                            user_id=users, target_item_id=targets, target_sid=sids,
                            per_user_values=values, first_target_rank=ranks)
    args.report.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
