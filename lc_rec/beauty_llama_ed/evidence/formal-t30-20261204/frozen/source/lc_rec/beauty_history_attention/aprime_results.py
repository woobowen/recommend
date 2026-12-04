"""Recompute Beauty beam metrics and compare the fixed A, A′ and B runs on CPU."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
import time

import numpy as np

from lc_rec.beauty_history_attention.identity import IDENTITY_FILE, MODEL_REVISION
from lc_rec.shuffle_v2 import core, independent_beauty_review as reference


MODES = reference.MODES
METRICS = reference.METRICS
USERS = reference.USERS
BEAMS = reference.BEAMS
AXIS = reference.FROZEN_AXIS
TOLERANCE = reference.TOLERANCE
BOOTSTRAP_SEED = reference.BOOTSTRAP_SEED
REPLICATES = reference.REPLICATES
B_COMMIT = 'f35a06132c9a969b04b782f8d98f32de966da947'
B_ADAPTER = 'e30e158c35f5bc29c860e31a2bb42aa42db274ce902d75aa2c6dbba24cec306e'
B_GENERATION_COMPLETION = '257a71e8d60fef93f4e2d7ffdafba2745a3d448969468cc2653170adfce206bf'
B_METRICS_COMPLETION = '59f9c5a62165848d5c2b762f23bba432d6a117d0d641a90490755f118f826cec'
A_PUBLICATION = '6212bb302ff4f8db87232ca1e7993f411961eac9'
A_METRICS_SHA = 'e0bc4f5603e1d62942eb9ccedf056e850824b03a729610ae364b0b84b11b1378'
REPLAY_HASHES = {
    'audit.json': 'f5802e83be477126eccde54a1945ffacd900c9f4a9fa30999ac0e2543569a57a',
    'inputs.jsonl': '2e69ea72e47eb978e3d7375c47aa62cd3d3588fa633bdf7b6d1cf7000adc23b2',
    'single-shard.json': '00f4d70d297611a822191e7f3fa4aba45d4d657a2207e6a67824eba4b73cf2cd',
}
COMPARISON_FILES = ('summary.json', 'metrics.csv', 'effects.csv', 'arrays.npz')


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def identity(path):
    require(path.is_file() and not path.is_symlink(), ('expected regular file', path))
    return reference.file_identity(path)


def checked_file(path, claim):
    actual = identity(path)
    require(all(actual[key] == claim[key] for key in ('bytes', 'sha256')), ('file identity', path))
    return actual


def load_inputs(beauty, replay_root):
    records, sizes, allowed, assets = reference.catalog(beauty)
    replay_files = {name: identity(replay_root / name) for name in REPLAY_HASHES}
    require({key: value['sha256'] for key, value in replay_files.items()} == REPLAY_HASHES, 'replay identity')
    audit = reference.read(replay_root / 'audit.json')
    sampler = reference.read(replay_root / 'single-shard.json')
    require(audit['status'] == 'PASS_CPU_V2_FULL' and audit['user_axis_sha256'] == AXIS,
            'invalid replay or user axis')
    require(sampler['exact_interleave_of_frozen_normal_shards'] and sampler['permutation_ids_independently_verified'],
            'replay pairing evidence')
    with (replay_root / 'inputs.jsonl').open('rb') as stream:
        replay = list(map(json.loads, stream))
    require(len(replay) == USERS, 'replay user count')
    for i, (row, (user, _, sid)) in enumerate(zip(replay, records, strict=True)):
        require((row['row_idx'], row['user_id'], row['target']) == (i, user, sid), ('replay row', i))
        require(row['conditions']['shuffle3a']['permutation_ids'] == row['conditions']['shuffle3b']['permutation_ids'],
                ('paired three-slot permutations', i))
    sid_tokens = {token for slot in allowed for token in slot}
    require(sid_tokens == set(audit['token_ids'].values()), 'replay SID vocabulary')
    return records, sizes, allowed, assets, replay, sampler, replay_files, sid_tokens


def run_evidence(generation, metrics, run_commit, mode, sampler):
    final = generation / 'final'
    gen_id = identity(final / 'completion.json')
    met_id = identity(metrics / 'completion.json')
    if mode == 'bidirectional':
        require((gen_id['sha256'], met_id['sha256']) == (B_GENERATION_COMPLETION, B_METRICS_COMPLETION),
                'B completion identities differ from the audited formal B run')
    generated = reference.read(final / 'completion.json')
    evaluated = reference.read(metrics / 'completion.json')
    require(generated['schema'] == evaluated['schema'] == 1, 'completion schema')
    spec_path = generation / 'generation-spec.json'
    require(identity(spec_path)['sha256'] == generated['spec_sha256'], 'generation specification identity')
    require(identity(generation / 'generation-runtime.json')['sha256'] == generated['runtime_sha256'],
            'generation runtime identity')
    spec = reference.read(spec_path)
    assignment = spec['assignment']
    require(sorted(assignment) == list(range(USERS)) and
            core.canonical_sha256(assignment) == sampler['assignment_sha256'], 'frozen test assignment')
    gen_report_path = final / 'generation.json'
    gen_report_identity = checked_file(gen_report_path, generated['files']['generation.json'])
    report = reference.read(gen_report_path)
    binding = spec['binding']
    checkpoint = report['history_attention']
    adapter = report['adapter_files']['adapter_model.bin']['sha256']
    require(report['status'] == 'PASS' and report['prediction_binding'] == binding and
            report['RUN_COMMIT'] == binding['run_commit'] == checkpoint['run_commit'] == run_commit and
            report['backend'] == binding['backend'] == 'eager' and
            report['purpose'] == binding['purpose'] == checkpoint['checkpoint_purpose'] == 'formal' and
            binding['mode'] == checkpoint['mode'] == mode and binding['sample_budget'] is None and
            report['assigned_users'] == USERS and report['assignment_sha256'] == sampler['assignment_sha256'],
            ('formal generation scope', run_commit, mode))
    require(binding['user_axis_sha256'] == AXIS and binding['replay_sha256'] == REPLAY_HASHES and
            report['cpu_manifest_sha256'] == REPLAY_HASHES['inputs.jsonl'], 'generation replay identity')
    require(binding['checkpoint_run_commit'] == run_commit and binding['adapter_sha256'] == adapter ==
            checkpoint['adapter_sha256'] and report['checkpoint_manifest_sha256'] ==
            binding['checkpoint_manifest_sha256'] == report['adapter_files'][IDENTITY_FILE]['sha256'],
            'exported adapter is not bound to the predictions')
    require((adapter == B_ADAPTER if mode == 'bidirectional' else adapter not in (B_ADAPTER, reference.FROZEN_ADAPTER))
            and checkpoint['model_revision'] == MODEL_REVISION and checkpoint['dataset'] == 'Beauty' and
            checkpoint['data_identity'] == reference.FROZEN_DATA and
            {k: v['sha256'] for k, v in report['data_identity'].items()} == reference.FROZEN_DATA,
            'incorrect model or dataset identity')
    require(report['strict_adapter_reload']['keys'] == 450 and
            report['strict_adapter_reload']['elements'] == 290037760 and
            report['strict_adapter_reload']['no_missing_keys_tolerated'] and
            report['strict_adapter_reload']['all_active_embedding_head_and_sid_rows_checked'],
            'strict loader did not verify every active tensor')
    summary_path = metrics / 'summary.json'
    checked_file(summary_path, evaluated['files']['summary.json'])
    summary = reference.read(summary_path)
    require(summary['status'] == 'PASS_V2_EVALUATION' and summary['checkpoint'] == checkpoint and
            summary['users_per_condition'] == USERS and summary['condition_count'] == len(MODES) and
            summary['run_commit'] == summary['evaluation_commit'] == run_commit and
            summary['generation_completion_sha256'] == gen_id['sha256'] and
            summary['generation_sha256'] == gen_report_identity['sha256'], 'evaluation scope or generation binding')
    config_path = metrics / 'evaluation-config.json'
    checked_file(config_path, evaluated['files']['evaluation-config.json'])
    config = reference.read(config_path)
    require(config['user_axis_sha256'] == AXIS and config['asset_sha256'] == reference.FROZEN_DATA and
            config['dataset'] == 'Beauty' and config['original_run_commit'] == run_commit and
            config['users'] == USERS and config['beams'] == BEAMS, 'evaluation definition identity')
    evidence = dict(generation_completion=gen_id, metrics_completion=met_id, run_commit=run_commit,
                    mode=mode, adapter_sha256=adapter, checkpoint_step=checkpoint['checkpoint_source']['global_step'],
                    checkpoint_manifest_sha256=binding['checkpoint_manifest_sha256'])
    return generated['files'], evaluated['files'], report, config, assignment, evidence


def check_input(row, replay, mode, sid_tokens):
    where = (mode, row['row_idx'])
    trace = row['shuffle']
    if mode == 'normal':
        expected = dict(input_changed=False, input_sha256=replay['original_sha256'], permutation_ids=[])
    else:
        expected = replay['conditions'][mode]
        require(all(trace[key] == value for key, value in core.mode_metadata(mode).items()), (where, 'Shuffle protocol'))
    prefill = trace['actual_prefill']
    ids = row['input_token_ids']
    history = [token in sid_tokens for token in ids]
    require(row['rank'] == row['prompt_id'] == 0 and row['original_callback_verified_all_tokens'] is True and
            len(ids) == row['input_nonpadding_tokens'] == replay['encoded_length'] and
            sum(history) == replay['visible_history_length'] * 4 and all(type(i) is int for i in ids),
            (where, 'rank, Prompt0, input length, history or generation constraint'))
    require(trace['mode'] == mode and trace['row_idx'] == row['row_idx'] and
            trace['cpu_manifest_sha256'] == REPLAY_HASHES['inputs.jsonl'] and
            trace['history_group_count'] == replay['visible_history_length'] and
            trace['original_sha256'] == replay['original_sha256'] and
            trace['input_changed'] is expected['input_changed'] and
            trace['permutation_ids'] == expected['permutation_ids'], (where, 'replay evidence'))
    require(core.canonical_sha256(ids) == prefill['input_sha256'] == trace['shuffled_sha256'] ==
            expected['input_sha256'] and core.canonical_sha256([1] * len(ids)) ==
            prefill['attention_mask_sha256'] == trace['attention_mask_sha256'] == replay['attention_mask_sha256'] and
            core.canonical_sha256(history) == prefill['history_sid_mask_sha256'] == trace['history_sid_mask_sha256'] and
            core.canonical_sha256(list(range(len(ids)))) == prefill['position_ids_sha256'] and
            prefill['cache_length'] == 0 and prefill['beam_expansion'] == BEAMS, (where, 'model boundary'))
    # Include the actual IDs along with the verified model-boundary records.
    return core.canonical_bytes([row['row_idx'], row['user_id'], row['target_item_id'], row['target'], ids,
                                 expected['permutation_ids'], prefill])


def score_row(row, allowed, sizes):
    candidates = row['candidates']
    where = (row['row_idx'], row['shuffle']['mode'])
    require(len(candidates) == BEAMS, (where, 'candidate count'))
    sids, scores = [], []
    for j, candidate in enumerate(candidates):
        _, separator, text = candidate['raw_decoded'].rpartition('Response:')
        sid = text.strip().replace(' ', '')
        tokens = candidate['generated_token_ids']
        score = candidate['sequence_score']
        require(candidate['generation_order'] == j and separator and sid == candidate['sid'] and
                len(tokens) >= 5 and tokens[4] == 2 and candidate['eos_position'] == 4 and
                all(token in (0, 2) for token in tokens[5:]) and type(score) in (int, float),
                (where, 'candidate parsing, order, EOS or score', j))
        token_sid = ''.join(slot.get(token, '\0') for slot, token in zip(allowed, tokens[:4], strict=True))
        require(token_sid == sid, (where, 'SID token identity', j))
        sids.append(sid)
        scores.append(score)
    order, ranked = reference.rank_beams(sids, scores)
    target = row['target']
    require(order == row['sorted_generation_order'] and row['relevance'] == [int(sid == target) for sid in ranked],
            (where, 'stable score order or relevance'))
    values, first_rank = reference.row_metrics(ranked, target, sizes)
    return values, first_rank, ranked


def compare_saved_metrics(metrics, mode, matrix, first_ranks, records, official, report, stats):
    prefix = mode + '/primary/'
    csv_path = metrics / (prefix + 'per_user.csv')
    npz_path = metrics / (prefix + 'per_user_metrics.npz')
    inputs = {path.name: checked_file(path, official[prefix + path.name]) for path in (csv_path, npz_path)}
    with np.load(npz_path, allow_pickle=False) as npz:
        stored, keys = npz['values'], npz['keys'].tolist()
        require(len(keys) == len(METRICS) and set(keys) == set(METRICS) and stored.dtype == np.float64 and
                stored.shape == matrix.shape and np.array_equal(npz['row_idx'], np.arange(USERS)) and
                str(npz['user_axis_sha256']) == AXIS, (mode, 'saved numeric axes'))
    with csv_path.open(newline='', encoding='utf-8') as stream:
        rows = csv.DictReader(stream)
        require(len(rows.fieldnames) == len(set(rows.fieldnames)), (mode, 'CSV duplicate column'))
        for i, (row, expected) in enumerate(zip(rows, records, strict=True)):
            require((row['user_id'], row['target_item_id'], row['target_sid']) == expected and
                    row['user_axis_sha256'] == AXIS and int(row['row_idx']) == i and
                    int(row['first_target_rank']) == first_ranks[i] and
                    np.array_equal([float(row[key]) for key in keys], stored[i]), (mode, 'CSV/NPZ identity', i))
    max_per_user = reference.difference(matrix, stored[:, [keys.index(key) for key in METRICS]])
    point = reference.point_estimates(matrix)
    max_point = reference.difference(point, [report['metrics'][key] for key in METRICS])
    require(max(max_per_user, max_point) <= TOLERANCE, (mode, 'official metric mismatch', max_per_user, max_point))
    for cutoff, values in stats.items():
        require(all(report['sid_statistics'][str(cutoff)][key] == value for key, value in values.items()),
                (mode, 'candidate diagnostics mismatch', cutoff))
    return dict(max_per_user_delta=max_per_user, max_point_delta=max_point, saved_metrics=inputs,
                metrics=dict(zip(METRICS, point.tolist(), strict=True)), candidate_diagnostics=stats)


def audit_run(generation, metrics, run_commit, mode, inputs):
    records, sizes, allowed, _, replay, sampler, _, sid_tokens = inputs
    gen_files, met_files, gen, config, assignment, evidence = run_evidence(
        generation, metrics, run_commit, mode, sampler)
    matrix = np.empty((len(MODES), USERS, len(METRICS)), dtype=np.float64)
    first_ranks = np.empty((len(MODES), USERS), dtype=np.int64)
    same_as_normal = {condition: {i for i, row in enumerate(replay) if not row['conditions'][condition]['input_changed']}
                      for condition in MODES[1:]}
    normal_needed = set.union(*same_as_normal.values())
    normal_candidates = {}
    condition_reports = {}
    for k, condition in enumerate(MODES):
        basename = f'{condition}/predictions.rank0.jsonl'
        path = generation / 'final' / basename
        report_path = metrics / condition / 'summary.json'
        checked_file(report_path, met_files[f'{condition}/summary.json'])
        report = reference.read(report_path)
        claims, = report['prediction_files']
        require(path.is_file() and not path.is_symlink() and report['status'] == 'PASS_V2_EVALUATION' and
                report['users'] == claims['users'] == USERS and report['candidate_count'] == BEAMS * USERS and
                report['user_axis_sha256'] == AXIS and report['condition'] == condition and
                report['run_commit'] == report['evaluation_commit'] == run_commit and
                report['history_manifest_sha256'] == evidence['checkpoint_manifest_sha256'] and
                report['history_attention'] == gen['history_attention'] and claims['hash_recomputed'] and
                claims['assignment_sha256'] == sampler['assignment_sha256'], (condition, 'evaluation row scope'))
        stats = {cutoff: Counter(dict(candidates=0, valid=0, invalid=0, duplicates=0, colliding=0, users_invalid=0,
                                      users_duplicate=0, users_colliding=0)) for cutoff in reference.ITEM_CUTOFFS}
        unique_valid = {cutoff: set() for cutoff in stats}
        pred_hash, input_hash, pred_bytes, identities = sha256(), sha256(), 0, 0
        with path.open('rb') as stream:
            for i, raw in zip(assignment, stream, strict=True):
                pred_hash.update(raw)
                pred_bytes += len(raw)
                row = json.loads(raw)
                require(row['row_idx'] == i and (row['user_id'], row['target_item_id'], row['target']) == records[i],
                        (condition, 'ordered frozen user and target', i))
                input_hash.update(check_input(row, replay[i], condition, sid_tokens) + b'\n')
                matrix[k, i], first_ranks[k, i], ranked = score_row(row, allowed, sizes)
                for cutoff, counts in stats.items():
                    subset = ranked[:cutoff]
                    valid = {sid for sid in subset if sid in sizes}
                    invalid = sum(sid not in valid for sid in subset)
                    duplicates = len(subset) - len(set(subset))
                    colliding = sum(sizes[sid] > 1 for sid in subset if sid in valid)
                    counts.update(candidates=len(subset), valid=len(subset) - invalid, invalid=invalid,
                                  duplicates=duplicates, colliding=colliding, users_invalid=bool(invalid),
                                  users_duplicate=bool(duplicates), users_colliding=bool(colliding))
                    unique_valid[cutoff].update(valid)
                if (condition == 'normal' and i in normal_needed) or i in same_as_normal.get(condition, ()):
                    signature = core.canonical_sha256([row['input_token_ids'], row['candidates'],
                                                       row['sorted_generation_order'], row['relevance']])
                    if condition == 'normal':
                        normal_candidates[i] = signature
                    else:
                        require(signature == normal_candidates[i], (condition, 'identity input candidate mismatch', i))
                        identities += 1
        for cutoff, counts in stats.items():
            counts.update(unique_valid_sids=len(unique_valid[cutoff]), coverage_denominator=len(sizes))
        pred_id = {'bytes': pred_bytes, 'sha256': pred_hash.hexdigest()}
        require(pred_id == gen_files[basename] == {key: claims[key] for key in pred_id},
                (condition, 'raw prediction file identity'))
        require(identities == len(same_as_normal.get(condition, ())) ==
                gen['conditions'][condition]['identical_to_normal_rows'], (condition, 'identity coverage'))
        # B's official evaluator and this independent implementation must agree for every user and metric.
        condition_reports[condition] = dict(
            raw_predictions={**pred_id, 'path': str(path)}, users=USERS, candidates=BEAMS * USERS,
            input_trace_sha256=input_hash.hexdigest(), identity_inputs_exact_candidate_match=identities,
            **compare_saved_metrics(metrics, condition, matrix[k], first_ranks[k], records, met_files, report, stats))
        print(json.dumps(dict(stage='independent_recompute', mode=mode, condition=condition, users=USERS,
                              candidates=BEAMS * USERS), ensure_ascii=False), flush=True)
    evidence['conditions'] = condition_reports
    return matrix, first_ranks, evidence, gen, config


def historical_a(path):
    source = identity(path)
    require(source['sha256'] == A_METRICS_SHA, 'historical A table identity')
    with path.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    require([row['condition'] for row in rows] == list(MODES) and
            all(set(row) == {'condition', *METRICS} for row in rows), 'historical A table axes')
    table = np.asarray([[float(row[key]) for key in METRICS] for row in rows], dtype=np.float64)
    require(np.isfinite(table).all(), 'historical A table must be finite')
    return table, dict(source, publication_commit=A_PUBLICATION)


def condition_bootstrap(matrices, replicates=REPLICATES):
    """Use one PCG64 index stream and occurrence counts for all model/condition means."""
    runs, conditions, users, metrics = matrices.shape
    by_user = np.ascontiguousarray(matrices.transpose(2, 0, 1, 3)).reshape(users, -1)
    means = np.empty((replicates, runs, conditions, metrics), dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    indices_hash = sha256()
    for start in range(0, replicates, 32):
        stop = min(start + 32, replicates)
        sample = rng.integers(0, users, size=(stop - start, users), dtype=np.int64)
        indices_hash.update(sample.astype('<i8', copy=False).tobytes())
        weights = np.asarray([np.bincount(draw, minlength=users) for draw in sample], dtype=np.float64)
        means[start:stop] = ((weights @ by_user) / users).reshape(-1, runs, conditions, metrics)
    return means, indices_hash.hexdigest()


def bootstrap_reference(metrics, draws, indices_hash):
    completion = reference.read(metrics / 'completion.json')['files']
    report = metrics / 'paired' / 'summary.json'
    arrays = metrics / 'paired' / 'arrays.npz'
    checked_file(report, completion['paired/summary.json'])
    checked_file(arrays, completion['paired/arrays.npz'])
    summary = reference.read(report)
    expected = summary['bootstrap']['draw_indices_sha256_little_endian']
    require(indices_hash == expected, 'bootstrap draw stream differs from formal evaluation')
    with np.load(arrays, allow_pickle=False) as saved:
        keys = saved['keys'].tolist()
        require(saved['comparison'].tolist() == list(reference.PAIR_NAMES) and
                set(keys) == set(METRICS), 'saved bootstrap axes')
        actual = np.stack([draws[:, right] - draws[:, left] for left, right in reference.PAIRS])
        difference = reference.difference(actual, saved['bootstrap_difference_means'][:, :,
                                                                     [keys.index(key) for key in METRICS]])
    require(difference <= TOLERANCE, ('bootstrap differs from official saved draws', difference))
    return difference


def bootstrap_evidence(draws, digest, metrics_paths):
    return dict(rng='NumPy PCG64', seed=BOOTSTRAP_SEED, replicates=REPLICATES, replacement=True,
                input_index_sha256_little_endian=digest, percentile_method='linear', bounds=[2.5, 97.5],
                multiple_comparison_adjustment=False,
                scope='Paired user resampling with each trained seed-42 model held fixed',
                official_delta_draws_max_abs_error={label: bootstrap_reference(metrics_paths[label], draws[:, i], digest)
                                                      for i, label in enumerate(metrics_paths)})


def effect_rows(tables, draws):
    def paired(name, condition, left, right, left_draw=None, right_draw=None):
        delta = right - left
        bounds = np.percentile(right_draw - left_draw, [2.5, 97.5], axis=0, method='linear') if left_draw is not None else None
        return [dict(comparison=name, condition=condition, metric=metric, left=float(left[j]), right=float(right[j]),
                     absolute_change=float(delta[j]), percentage_point_change=float(delta[j] * 100),
                     relative_change_percent=float(delta[j] / left[j] * 100) if left[j] else None,
                     relative_normal_change_gap_pp=None,
                     ci95_low=float(bounds[0, j]) if bounds is not None else None,
                     ci95_high=float(bounds[1, j]) if bounds is not None else None) for j, metric in enumerate(METRICS)]

    rows = []
    for label, values in tables.items():
        model_draws = draws.get(label)
        for k, condition in enumerate(MODES[1:], 1):
            rows.extend(paired(label + ': Shuffle − Normal', condition, values[0], values[k],
                               None if model_draws is None else model_draws[:, 0],
                               None if model_draws is None else model_draws[:, k]))
    condition = 'normal'
    rows.extend(paired('A′ − A', condition, tables['A'][0], tables['A′'][0]))
    rows.extend(paired('B − A', condition, tables['A'][0], tables['B'][0]))
    for k, condition in enumerate(MODES):
        ap, b = tables['A′'], tables['B']
        ap_draw, b_draw = draws['A′'], draws['B']
        rows.extend(paired('B − A′', condition, ap[k], b[k], ap_draw[:, k], b_draw[:, k]))
        if not k:
            continue
        left, right = ap[k] - ap[0], b[k] - b[0]
        changes = paired('D: (B Shuffle − B Normal) − (A′ Shuffle − A′ Normal)', condition, left, right,
                         ap_draw[:, k] - ap_draw[:, 0], b_draw[:, k] - b_draw[:, 0])
        for j, row in enumerate(changes):
            row['relative_change_percent'] = None
            if ap[0, j] and b[0, j]:
                row['relative_normal_change_gap_pp'] = float(100 * (right[j] / b[0, j] - left[j] / ap[0, j]))
        rows.extend(changes)
    return rows


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_comparison(root, generation, metrics, run_commit):
    """Verify the published comparison and link it to completed A′ generation and metrics."""
    receipt_path = root / 'completion.json'
    require(root.is_dir() and not root.is_symlink() and receipt_path.is_file() and not receipt_path.is_symlink(),
            ('expected a completed comparison directory', root))
    receipt = reference.read(receipt_path)
    require(receipt['schema'] == 1 and set(receipt['files']) == set(COMPARISON_FILES), 'comparison inventory')
    require({path.name for path in root.iterdir()} == {'completion.json', *COMPARISON_FILES}, 'unexpected comparison member')
    for name, claim in receipt['files'].items():
        checked_file(root / name, claim)
    report = reference.read(root / 'summary.json')
    aprime = report['runs']['A′']
    require(report['status'] == 'PASS_APRIME_COMPARISON' and aprime['run_commit'] == run_commit and
            report['runs']['B']['run_commit'] == B_COMMIT, 'comparison run identity')
    checked_file(generation / 'final' / 'completion.json', aprime['generation_completion'])
    checked_file(metrics / 'completion.json', aprime['metrics_completion'])
    return report


def compare(args, inputs):
    started = time.monotonic()
    require(re.fullmatch('[0-9a-f]{40}', args.run_commit) and args.run_commit != B_COMMIT, 'A′ run commit')
    require(not args.output.exists() and not args.output.is_symlink(), ('output already exists', args.output))
    ar = audit_run(args.generation, args.metrics, args.run_commit, 'causal', inputs)
    br = audit_run(args.b_generation, args.b_metrics, B_COMMIT, 'bidirectional', inputs)
    ap_matrix, ap_ranks, ap_evidence, ap_gen, ap_config = ar
    b_matrix, b_ranks, b_evidence, b_gen, b_config = br
    for key in ('generation', 'versions', 'allowed_callback_sha256', 'tokenizer', 'author_sources', 'frozen_entry_sha256'):
        require(ap_gen[key] == b_gen[key], ('A′ and B generation setting differs', key))
    require(ap_gen['history_attention']['tokenizer_identity'] == b_gen['history_attention']['tokenizer_identity'] and
            {key: value['sha256'] for key, value in ap_gen['verified_base_files']['files'].items()} ==
            {key: value['sha256'] for key, value in b_gen['verified_base_files']['files'].items()},
            'base model or tokenizer differs between A′ and B')
    require(ap_config['user_axis'] == 'insertion order of frozen Beauty.inter.json', 'A′ evaluation user axis description')
    ignored = {'user_axis', 'original_run_commit'}
    require({k: v for k, v in ap_config.items() if k not in ignored} ==
            {k: v for k, v in b_config.items() if k not in ignored}, 'formal metric definitions differ between A′ and B')
    input_digests = {condition: ap_evidence['conditions'][condition]['input_trace_sha256'] for condition in MODES}
    require(input_digests == {condition: b_evidence['conditions'][condition]['input_trace_sha256'] for condition in MODES},
            'A′ and B have different final generated input streams')
    a_table, a_evidence = historical_a(args.a_metrics)
    matrices = np.stack((ap_matrix, b_matrix))
    tables = {'A': a_table, 'A′': np.stack(list(map(reference.point_estimates, ap_matrix))),
              'B': np.stack(list(map(reference.point_estimates, b_matrix)))}
    draws, digest = condition_bootstrap(matrices)
    sampling = bootstrap_evidence(draws, digest, {'A′': args.metrics, 'B': args.b_metrics})
    effects = effect_rows(tables, {'A′': draws[:, 0], 'B': draws[:, 1]})
    rows = [dict(model=model, condition=condition, **dict(zip(METRICS, values[k], strict=True)))
            for model, values in tables.items() for k, condition in enumerate(MODES)]
    # Build the result next to its final destination. An interrupted attempt can leave its own
    # staging directory, while a later attempt can use the same final path when it is still absent.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f'.{args.output.name}.', dir=args.output.parent))
    write_csv(stage / 'metrics.csv', rows)
    write_csv(stage / 'effects.csv', effects)
    np.savez_compressed(stage / 'arrays.npz', model=['A′', 'B'], condition=MODES, metric=METRICS,
                        row_idx=np.arange(USERS), user_axis_sha256=AXIS,
                        user_id=[row[0] for row in inputs[0]], target_item_id=[row[1] for row in inputs[0]],
                        target_sid=[row[2] for row in inputs[0]], per_user_values=matrices,
                        first_target_rank=np.stack((ap_ranks, b_ranks)), bootstrap_means=draws)
    summary = dict(status='PASS_APRIME_COMPARISON', runs={'A': a_evidence, 'A′': ap_evidence, 'B': b_evidence},
                   assets=inputs[3], replay=inputs[6], user_axis_sha256=AXIS, users=USERS, beams=BEAMS,
                   input_traces_sha256=input_digests, bootstrap=sampling,
                   effects=dict(absolute_change='right minus left, original metric units',
                                percentage_point_change='100 times absolute change',
                                relative_change_percent='100 times absolute change divided by left metric',
                                relative_normal_change_gap_pp='B relative change from its Normal minus A′ relative change from its Normal',
                                ci95='Unadjusted percentile bounds on absolute change',
                                zero_denominator='Undefined relative results are empty in the CSV'),
                   sources={'recompute': identity(Path(__file__)), 'independent_metrics': identity(Path(reference.__file__))},
                   elapsed_seconds=time.monotonic() - started)
    (stage / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    files = {name: {k: v for k, v in identity(stage / name).items() if k != 'path'} for name in COMPARISON_FILES}
    (stage / 'completion.json').write_text(json.dumps(dict(schema=1, files=files), indent=2, allow_nan=False) + '\n')
    require(not args.output.exists() and not args.output.is_symlink(), ('output already exists', args.output))
    stage.rename(args.output)
    verify_comparison(args.output, args.generation, args.metrics, args.run_commit)
    print(json.dumps(dict(status=summary['status'], output=str(args.output))), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest='command', required=True)
    for name in ('compare', 'audit-b', 'verify'):
        command = sub.add_parser(name, allow_abbrev=False)
        for key in ('generation', 'metrics', 'output'):
            command.add_argument('--' + key, type=Path, required=True)
        if name != 'verify':
            for key in ('replay', 'beauty'):
                command.add_argument('--' + key, type=Path, required=True)
        if name != 'audit-b':
            command.add_argument('--run-commit', required=True)
        if name == 'compare':
            for key in ('b-generation', 'b-metrics', 'a-metrics'):
                command.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    if sys.flags.optimize or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        parser.error('Run on CPU with CUDA_VISIBLE_DEVICES empty and Python optimization disabled')
    if args.command == 'verify':
        verify_comparison(args.output, args.generation, args.metrics, args.run_commit)
        return
    reference.selftest()
    inputs = load_inputs(args.beauty, args.replay)
    if args.command == 'compare':
        compare(args, inputs)
        return
    matrix, _, evidence, _, _ = audit_run(args.generation, args.metrics, B_COMMIT, 'bidirectional', inputs)
    draws, digest = condition_bootstrap(matrix[None])
    evidence['bootstrap'] = bootstrap_evidence(draws, digest, {'B': args.metrics})
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(evidence, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
