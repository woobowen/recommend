#!/usr/bin/env python3
"""Independently score the final Instruments A projection and raw B predictions on CPU."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import importlib.util
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np


MODES = ('normal', 'shuffle2', 'shuffle3a', 'shuffle3b', 'shuffle4')
KS = (5, 10, 20)
KEYS = ([f'hit@{k}' for k in (1, *KS)]
        + [f'{name}@{k}' for name in ('ndcg', 'mrr', 'ItemHit', 'ItemNDCG') for k in KS])
LIMIT = 1e-13
BEAMS = 20
USERS = 24772
AXIS = '1daf63ce4c77b0265777a46b61939006aafab0276b9106c742de602c8c7e867a'
OFFICIAL_SHA = '173c257a8711a885e8f6d5abcdb0ad2510ad4fab01c1700631b5ec261f50cd2d'


def need(ok, problem):
    if not ok:
        raise ValueError(problem)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    checksum = sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def canonical(value):
    return sha256(json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def load_official(path):
    need(digest(path) == OFFICIAL_SHA, 'Wrong author-supplied CCE source')
    spec = importlib.util.spec_from_file_location('official_cce', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ranked_result(candidates, scores, order, relevance, target, sizes, official):
    need(len(candidates) == len(scores) == BEAMS and all(math.isfinite(score) for score in scores), 'Beam width or nonfinite score')
    expected = sorted(range(BEAMS), key=lambda j: (-scores[j], j))
    ranked = [candidates[j] for j in expected]
    hits = [j + 1 for j, sid in enumerate(ranked) if sid == target]
    need(expected == order and [int(sid == target) for sid in ranked] == relevance, 'Stable ranking or relevance')
    first = hits[0] if hits else 0
    values = {f'hit@{k}': float(0 < first <= k) for k in (1, *KS)}
    values.update({f'ndcg@{k}': math.fsum(1 / math.log2(j + 1) for j in hits if j <= k) for k in KS})
    values.update({f'mrr@{k}': 1 / first if 0 < first <= k else 0.0 for k in KS})
    values.update(official.compute_cce_metrics(ranked, target, sizes, KS))
    return ranked, [values[key] for key in KEYS], first


class Diagnostics:
    def __init__(self):
        self.totals = {k: Counter() for k in KS}
        self.sids = {k: set() for k in KS}

    def add(self, ranked, sizes):
        for k in KS:
            accepted = [sid for sid in ranked[:k] if sid in sizes]
            invalid = k - len(accepted)
            duplicate = k - len(set(ranked[:k]))
            collision = sum(sizes[sid] > 1 for sid in accepted)
            self.totals[k].update(candidates=k, valid=len(accepted), invalid=invalid,
                                  duplicates=duplicate, colliding=collision,
                                  users_invalid=int(invalid > 0), users_duplicate=int(duplicate > 0),
                                  users_colliding=int(collision > 0))
            self.sids[k].update(accepted)

    def result(self):
        return {str(k): dict(self.totals[k], unique_valid_sids=len(self.sids[k])) for k in KS}


def check_metric_arrays(matrix, archived, columns):
    need(set(columns) == set(KEYS) and len(columns) == len(KEYS), 'Metric columns')
    expected = archived[:, [columns.index(key) for key in KEYS]]
    need(expected.shape == matrix.shape and np.isfinite(expected).all(), 'Metric matrix shape or nonfinite data')
    delta = abs(matrix - expected)
    return dict(max_abs=float(delta.max()), mismatch_over_tolerance=int((delta > LIMIT).sum()),
                values_compared=int(delta.size))


def audit_a(paths, manifest, replay, users, targets, sizes, allowed, official):
    bins = {}
    for key, claim in manifest['array_files'].items():
        file = paths.a_projection / key
        need((file.stat().st_size, digest(file)) == (claim['bytes'], claim['sha256']), (key, 'A projection identity'))
        arr = np.load(file, mmap_mode='r', allow_pickle=False)
        need(list(arr.shape) == claim['shape'] and arr.dtype.str == claim['dtype'], (key, 'A projection shape'))
        bins[key.removesuffix('.npy')] = arr
    beam_dict_file = paths.a_projection / 'beam_dictionary.json'
    need(digest(beam_dict_file) == manifest['beam_dictionary']['sha256'], 'A beam dictionary identity')
    dictionary = read(beam_dict_file)
    for sid, suffix, tokens, eos in dictionary:
        need(sid == suffix.strip().replace(' ', '') and eos == 4 and tokens[4] == 2
             and all(token in (0, 2) for token in tokens[5:])
             and ''.join(allowed[j][token] for j, token in enumerate(tokens[:4])) == sid, 'A beam dictionary code')
    notes = {}
    with np.load(paths.a_results / 'arrays.npz', allow_pickle=False) as archive:
        need(archive['condition'].tolist() == list(MODES) and str(archive['user_axis_sha256']) == AXIS
             and archive['row_idx'].tolist() == list(range(USERS)), 'A official user and condition axes')
        archived, keys = archive['per_user_values'], archive['keys'].tolist()
    with (paths.a_results / 'metrics.csv').open(encoding='utf-8', newline='') as stream:
        points = {row['condition']: row for row in csv.DictReader(stream)}
    a_sids = [row[0] for row in dictionary]
    for k, mode in enumerate(MODES):
        matrix = np.empty((USERS, len(KEYS)), dtype=np.float64)
        stats = Diagnostics()
        identity_rows = 0
        for i, target in enumerate(targets):
            length = int(bins['input_nonpadding_tokens'][k, i])
            inputs = bins['input_token_ids'][k, i, :length].tolist()
            expected = replay[i]['original_sha256'] if not k else replay[i]['conditions'][mode]['input_sha256']
            need(length == replay[i]['encoded_length'] and canonical(inputs) == expected, ('A actual replay hash', mode, i))
            code, scores = bins['beam_dictionary_indices'][k, i].tolist(), bins['sequence_scores'][k, i].tolist()
            order, relevance = bins['sorted_generation_order'][k, i].tolist(), bins['ranked_relevance'][k, i].tolist()
            ranked, matrix[i], _ = ranked_result([a_sids[index] for index in code], scores, order, relevance, target, sizes, official)
            if k:
                unchanged = not replay[i]['conditions'][mode]['input_changed']
                need(unchanged == (not bins['input_changed'][k - 1, i]), ('A identity mask', mode, i))
                if unchanged:
                    need(all(np.array_equal(bins[key][k, i], bins[key][0, i]) for key in (
                        'beam_dictionary_indices', 'sequence_scores', 'sorted_generation_order', 'ranked_relevance',
                        'input_token_ids', 'input_nonpadding_tokens')), ('A same-input candidate or score', mode, i))
                    identity_rows += 1
            stats.add(ranked, sizes)
        diagnostics = stats.result()
        stored = manifest['candidate_coverage'][mode]
        need(all(diagnostics['20'][key] == stored[key] for key in ('candidates', 'invalid', 'duplicates', 'colliding')),
             ('A diagnostic totals', mode))
        measure = check_metric_arrays(matrix, archived[k], keys)
        aggregate_delta = max(abs(float(points[mode][key]) - math.fsum(matrix[:, j]) / USERS) for j, key in enumerate(KEYS))
        notes[mode] = dict(identity_inputs_exact_candidates_scores_and_order=identity_rows,
                           diagnostics=diagnostics, per_user=measure, aggregate_max_abs=aggregate_delta)
        need(not measure['mismatch_over_tolerance'] and aggregate_delta <= LIMIT, ('A metric mismatch', mode, notes[mode]))
        print(f'A {mode}: {USERS} users, {USERS * BEAMS} candidates, {measure["max_abs"]:.5g} max absolute delta', flush=True)
    return bins, notes


def audit_b(paths, replay, users, items, targets, sizes, allowed, official, bins):
    identity_users = {i for i, row in enumerate(replay)
                      if any(not mode['input_changed'] for mode in row['conditions'].values())}
    original_identity = {}
    assignment = read(paths.b_generation / 'generation-spec.json')['assignment']
    need(sorted(assignment) == list(range(USERS)), 'B user coverage')
    generation_files = read(paths.b_generation / 'final/completion.json')['files']
    metric_files = read(paths.b_metrics / 'completion.json')['files']
    output = {}
    for k, mode in enumerate(MODES):
        identity_rows = 0
        matrix = np.empty((USERS, len(KEYS)), dtype=np.float64)
        ranks = np.empty(USERS, dtype=np.int64)
        stats = Diagnostics()
        raw_path = paths.b_generation / 'final' / mode / 'predictions.rank0.jsonl'
        checksum = sha256()
        with raw_path.open('rb') as stream:
            for i, line in zip(assignment, stream, strict=True):
                checksum.update(line)
                row = json.loads(line)
                candidates = row['candidates']
                need((row['row_idx'], row['user_id'], row['target_item_id'], row['target'], row['rank'], row['prompt_id']) ==
                     (i, users[i], items[i], targets[i], 0, 0), ('B formal axis, target and prompt', mode, i))
                ids = row['input_token_ids']
                condition = replay[i]['conditions'][mode] if k else None
                expected = condition['input_sha256'] if k else replay[i]['original_sha256']
                trace = row['shuffle']
                need(len(ids) == row['input_nonpadding_tokens'] == bins['input_nonpadding_tokens'][k, i]
                     and np.array_equal(ids, bins['input_token_ids'][k, i, :len(ids)])
                     and canonical(ids) == trace['actual_prefill']['input_sha256'] == expected
                     and trace['permutation_ids'] == (condition['permutation_ids'] if k else [])
                     and trace['input_changed'] == (condition['input_changed'] if k else False),
                     ('A/B actual inputs or permutation IDs', mode, i))
                sids, scores = [], []
                for j, candidate in enumerate(candidates):
                    tokens = candidate['generated_token_ids']
                    raw, delimiter, suffix = candidate['raw_decoded'].rpartition('Response:')
                    sid = candidate['sid']
                    need(raw and delimiter and suffix.strip().replace(' ', '') == sid
                         and candidate['generation_order'] == j and candidate['eos_position'] == 4 and tokens[4] == 2
                         and all(token in (0, 2) for token in tokens[5:])
                         and ''.join(allowed[slot][token] for slot, token in enumerate(tokens[:4])) == sid,
                         ('B candidate tokens and EOS', mode, i, j))
                    sids.append(sid)
                    scores.append(candidate['sequence_score'])
                order = row['sorted_generation_order']
                ranked, matrix[i], ranks[i] = ranked_result(sids, scores, order, row['relevance'], targets[i], sizes, official)
                if not k and i in identity_users:
                    original_identity[i] = candidates, order
                if k and not condition['input_changed']:
                    need(original_identity[i] == (candidates, order), ('B same-input candidate or score', mode, i))
                    identity_rows += 1
                stats.add(ranked, sizes)
        evidence = generation_files[f'{mode}/predictions.rank0.jsonl']
        need((raw_path.stat().st_size, checksum.hexdigest()) == (evidence['bytes'], evidence['sha256']), ('B raw completion pin', mode))
        for name in ('per_user_metrics.npz', 'per_user.csv', 'metrics.json'):
            relative = f'{mode}/primary/{name}'
            file = paths.b_metrics / relative
            need((file.stat().st_size, digest(file)) == (metric_files[relative]['bytes'], metric_files[relative]['sha256']),
                 ('B metric completion pin', relative))
        primary = paths.b_metrics / mode / 'primary'
        point = read(primary / 'metrics.json')
        diagnostics = stats.result()
        need(all(value == point['sid_statistics'][cut][key]
                 for cut, entries in diagnostics.items() for key, value in entries.items()), ('B diagnostics', mode))
        with np.load(primary / 'per_user_metrics.npz', allow_pickle=False) as archive:
            need(str(archive['user_axis_sha256']) == AXIS and archive['row_idx'].tolist() == list(range(USERS)), 'B persisted axes')
            archived, keys = archive['values'], archive['keys'].tolist()
        with (primary / 'per_user.csv').open(encoding='utf-8', newline='') as stream:
            for i, row in zip(range(USERS), csv.DictReader(stream), strict=True):
                need((int(row['row_idx']), row['user_id'], row['target_item_id'], row['target_sid'], int(row['first_target_rank']))
                     == (i, users[i], items[i], targets[i], ranks[i]) and row['user_axis_sha256'] == AXIS
                     and np.array_equal([float(row[key]) for key in keys], archived[i]), ('B CSV ranks, axes, or values', mode, i))
        stats_check = check_metric_arrays(matrix, archived, keys)
        aggregate_delta = max(abs(point['metrics'][key] - math.fsum(matrix[:, j]) / USERS) for j, key in enumerate(KEYS))
        output[mode] = dict(identity_inputs_exact_candidates_scores_and_order=identity_rows, diagnostics=diagnostics,
                            per_user=stats_check, aggregate_max_abs=aggregate_delta,
                            predictions_sha256=checksum.hexdigest(), predictions_bytes=raw_path.stat().st_size)
        need(not stats_check['mismatch_over_tolerance'] and aggregate_delta <= LIMIT, ('B metric mismatch', mode, output[mode]))
        print(f'B {mode}: {USERS} users, {USERS * BEAMS} candidates, {stats_check["max_abs"]:.5g} max absolute delta', flush=True)
    return output


def main():
    started = monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data-root', 'replay', 'a-projection', 'a-results', 'b-generation', 'b-metrics', 'official-cce', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    paths = parser.parse_args()
    official = load_official(paths.official_cce)
    index, inter = (read(paths.data_root / f'Instruments.{name}.json') for name in ('index', 'inter'))
    manifest = read(paths.a_results / 'review-export-manifest.json')
    symbols = read(paths.replay / 'audit.json')['token_ids']
    allowed = [{symbols[tokens[slot]]: tokens[slot] for tokens in index.values()} for slot in range(4)]
    sizes = official.build_sid_to_group_size(index)
    axis = list(inter)
    items = [str(sequence[-1]) for sequence in inter.values()]
    targets = [''.join(index[item]) for item in items]
    replay_file = paths.replay / 'inputs.jsonl'
    need(digest(replay_file) == manifest['fixed_inputs']['cpu-inputs.jsonl']['sha256'], 'Fixed common replay digest')
    with replay_file.open('rb') as stream:
        replay = [json.loads(line) for line in stream]
    need(canonical(axis) == AXIS and len(axis) == USERS and len(index) == 9922 and len(sizes) == 9897
         and sum(map(len, inter.values())) == 206153, 'Dataset axis/size')
    for i, row in enumerate(replay):
        need((row['row_idx'], row['user_id'], row['target']) == (i, axis[i], targets[i]) and
             row['conditions']['shuffle3a']['permutation_ids'] == row['conditions']['shuffle3b']['permutation_ids'],
             ('Shared target and Shuffle3a/Shuffle3b draw', i))
    bins, a = audit_a(paths, manifest, replay, axis, targets, sizes, allowed, official)
    b = audit_b(paths, replay, axis, items, targets, sizes, allowed, official, bins)
    need(all(a[mode]['identity_inputs_exact_candidates_scores_and_order'] == b[mode]['identity_inputs_exact_candidates_scores_and_order']
             for mode in MODES), 'AB identity user sets')
    summary = dict(status='PASS_FULL_RAW_AUTHOR_CCE_A_B', rows_per_model=USERS * len(MODES), metrics=KEYS,
                   candidates_per_model=USERS * len(MODES) * BEAMS, compared_metric_cells_per_model=USERS * len(MODES) * len(KEYS),
                   cce_cells_per_model=USERS * len(MODES) * 2 * len(KS), user_axis_sha256=AXIS,
                   exact_model_input_rows=USERS * len(MODES), target_collision_users=sum(sizes[sid] > 1 for sid in targets),
                   group_size_histogram=Counter(sizes.values()), official_cce_sha256=OFFICIAL_SHA, tolerance=LIMIT,
                   A=a, B=b, seconds=monotonic() - started,
                   identity_scope='Natural unchanged inputs by condition; zero Shuffle4 identity users so parity is vacuous for Shuffle4',
                   generation_constraint_scope='Actual slot vocabulary, four SID tokens, EOS and padding, and stable ordering checked from all saved output beams; per-step internal logits are not reconstructed')
    with paths.output.open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
