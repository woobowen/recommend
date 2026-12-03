#!/usr/bin/env python3
"""Independently verify the complete paired statistics from existing per-user metrics."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np


CONDITIONS = ('normal', 'shuffle2', 'shuffle3a', 'shuffle3b', 'shuffle4')
METRICS = (
    'hit@1', 'hit@5', 'hit@10', 'hit@20', 'ndcg@5', 'ndcg@10', 'ndcg@20',
    'mrr@5', 'mrr@10', 'mrr@20', 'ItemHit@5', 'ItemHit@10', 'ItemHit@20',
    'ItemNDCG@5', 'ItemNDCG@10', 'ItemNDCG@20',
)
AXIS = '1daf63ce4c77b0265777a46b61939006aafab0276b9106c742de602c8c7e867a'
EXPECTED_DRAW_SHA = 'db52e9d47cea6b73d2334551586477ad141a716e87f2bc65c541f042efc170a9'
BEAUTY_SHA = '19bd497a2959008d6b9bd85193a86619a1b623d90a435ee0d1e1ff5911ab5e32'
HISTORICAL_SHA = {
    'arrays.npz': 'c06cd5bc6fc91bc0a8e138044aaffd5328e7cb0426c2a64c3c4a5d833e339731',
    'summary.json': '27b8eee0588a498ef6cf6f88b6fca333622c7a5b5c1850a074f9d7788fcfdb28',
    'metrics.csv': 'ffa5e3e3aa25a918be9e0a3c6bbb3dd6e38e5eef50a63a7d8f5c21921328a7f9',
}
USERS = 24772
SEED = 20261113
DRAWS = 5000
TOLERANCE = 1e-13
WITHIN = tuple((0, k, f'{mode}-normal') for k, mode in enumerate(CONDITIONS) if k) + (
    (2, 3, 'shuffle3b-shuffle3a'),
)


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def identity(path, expected=None):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            digest.update(block)
    actual = {'sha256': digest.hexdigest(), 'bytes': path.stat().st_size}
    if isinstance(expected, str):
        assert actual['sha256'] == expected, path
    else:
        assert expected is None or all(actual[key] == expected[key] for key in actual), path
    return {'path': str(path), **actual}


def check_error(left, right):
    left, right = np.asarray(left), np.asarray(right)
    assert left.shape == right.shape and np.isfinite(left).all() and np.isfinite(right).all()
    difference = float(np.max(np.abs(left - right)))
    assert difference <= TOLERANCE, difference
    return difference


def check_axis(data, metric_key='keys'):
    assert data[metric_key].tolist() == list(METRICS)
    assert np.array_equal(data['row_idx'], np.arange(USERS))
    assert data['user_axis_sha256'].item() == AXIS


def points(matrices):
    return np.asarray([[math.fsum(column) / USERS for column in matrix.T] for matrix in matrices])


def bootstrap(matrices):
    # Resample by canonical user index. A single multiplicity row is shared by every
    # metric, model and condition, preserving user pairing throughout.
    matrix = matrices.transpose(2, 0, 1, 3).reshape(USERS, -1).copy()
    samples = np.empty((DRAWS, *matrices.shape[:2], len(METRICS)), dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(SEED))
    draw_digest = hashlib.sha256()
    for start in range(0, DRAWS, 64):
        stop = min(start + 64, DRAWS)
        indices = rng.integers(0, USERS, (stop - start, USERS), dtype=np.int64)
        draw_digest.update(indices.astype('<i8', copy=False).tobytes())
        weights = np.stack([np.bincount(draw, minlength=USERS) for draw in indices]).astype(np.float64)
        samples[start:stop] = (weights.dot(matrix) / USERS).reshape(samples[start:stop].shape)
    assert draw_digest.hexdigest() == EXPECTED_DRAW_SHA
    return samples, draw_digest.hexdigest()


def bounds(sample_means):
    # Reimplement NumPy's linear percentile convention from the sorted draw values.
    ordered = np.sort(sample_means, axis=0)
    point = (len(ordered) - 1) * np.array([0.025, 0.975])
    lo = np.floor(point).astype(int)
    hi = np.ceil(point).astype(int)
    return ordered[lo] + (point - lo)[:, None] * (ordered[hi] - ordered[lo])


def check_within(root, values, draws):
    summary = read_json(root / 'summary.json')
    verify_draw_parameters(summary['bootstrap'])
    saved_point = np.asarray([[summary['metrics'][mode][key] for key in METRICS] for mode in CONDITIONS])
    point_error = check_error(points(values), saved_point)
    contrasts = np.stack([draws[:, right] - draws[:, left] for left, right, _ in WITHIN])
    with np.load(root / 'arrays.npz', allow_pickle=False) as saved:
        check_axis(saved)
        assert saved['condition'].tolist() == list(CONDITIONS)
        assert saved['comparison'].tolist() == [name for _, _, name in WITHIN]
        assert np.array_equal(saved['per_user_values'], values)
        differences = np.stack([values[right] - values[left] for left, right, _ in WITHIN])
        assert np.array_equal(saved['per_user_differences'], differences)
        draw_error = check_error(contrasts, saved['bootstrap_difference_means'])
    ci_error, delta_error = 0, 0
    for i, (left, right, name) in enumerate(WITHIN):
        rows = summary['comparisons'][name]
        assert [row['metric'] for row in rows] == list(METRICS)
        stored_ci = [[row[key] for row in rows] for key in ('difference_CI95_low', 'difference_CI95_high')]
        ci_error = max(ci_error, check_error(bounds(contrasts[i]), stored_ci))
        delta = saved_point[right] - saved_point[left]
        delta_error = max(delta_error, check_error(delta, [row['absolute_difference'] for row in rows]))
    return {
        'point_max_abs_error': point_error, 'within_draw_max_abs_error': draw_error,
        'within_CI_max_abs_error': ci_error, 'within_point_difference_max_abs_error': delta_error,
    }


def verify_draw_parameters(params):
    assert params['rng'] == 'NumPy PCG64' and params['seed'] == SEED and params['replicates'] == DRAWS
    assert params['replacement'] is True and params['multiple_comparison_adjustment'] is False
    assert params['percentile_method'] == 'linear' and params['bounds'] == [2.5, 97.5]
    assert params['draw_indices_sha256_little_endian'] == EXPECTED_DRAW_SHA


def percent_change(left, right):
    return None if not left else (right - left) * 100 / left


def effect_rows(tables, draws):
    def add(group, condition, left, right, difference_draws, relative=True):
        interval = bounds(difference_draws)
        for i, key in enumerate(METRICS):
            delta = float(right[i] - left[i])
            yield {
                'comparison': group, 'condition': condition, 'metric': key,
                'left': float(left[i]), 'right': float(right[i]), 'absolute_change': delta,
                'percentage_point_change': 100 * delta,
                'relative_change_percent': percent_change(left[i], right[i]) if relative else None,
                'ci95_low': float(interval[0, i]), 'ci95_high': float(interval[1, i]),
            }

    output = []
    for model, table, samples in zip(('A', 'B'), tables, draws.transpose(1, 0, 2, 3), strict=True):
        for left, right, _ in WITHIN:
            label = 'Shuffle - Normal' if left == 0 else 'Shuffle3b - Shuffle3a'
            output.extend(add(f'{model}: {label}', CONDITIONS[right], table[left], table[right],
                              samples[:, right] - samples[:, left]))
    a, b = tables
    ad, bd = draws.transpose(1, 0, 2, 3)
    for k, mode in enumerate(CONDITIONS):
        delta = bd[:, k] - ad[:, k]
        output.extend(add('B - A', mode, a[k], b[k], delta))
        if k:
            output.extend(add('Difference in differences', mode, a[k] - a[0], b[k] - b[0],
                              (bd[:, k] - bd[:, 0]) - (ad[:, k] - ad[:, 0]), relative=False))
    return output


def verify_table(actual, stored, labels):
    assert len(actual) == len(stored)
    maxima = {}
    for recomputed, archived in zip(actual, stored, strict=True):
        assert archived.keys() == recomputed.keys()
        for key, value in recomputed.items():
            if key in labels:
                assert value == archived[key], (key, value, archived[key])
            elif value is None:
                assert archived[key] == '', (key, archived[key])
            else:
                maxima[key] = max(maxima.get(key, 0), abs(float(value) - float(archived[key])))
    assert max(maxima.values(), default=0) <= TOLERANCE, maxima
    return maxima


def existing_cross_rows(datasets):
    output = []
    for label, a, b in datasets:
        for k, mode in enumerate(CONDITIONS):
            for j, metric in enumerate(METRICS):
                output.append(dict(dataset_comparison=label, condition=mode, metric=metric,
                                   a=float(a[k, j]), b=float(b[k, j]),
                                   b_minus_a_pp=float(100 * (b[k, j] - a[k, j])),
                                   a_retained_percent=float(100 * a[k, j] / a[0, j]) if a[0, j] else None,
                                   b_retained_percent=float(100 * b[k, j] / b[0, j]) if b[0, j] else None,
                                   a_shuffle3b_minus_shuffle3a_pp=float(100 * (a[3, j] - a[2, j])),
                                   b_shuffle3b_minus_shuffle3a_pp=float(100 * (b[3, j] - b[2, j]))))
    return output


def contrast_rows(datasets):
    output = []
    for dataset, left, right, a, b in datasets:
        for k, condition in enumerate(CONDITIONS):
            for j, metric in enumerate(METRICS):
                a_value, b_value = float(a[k, j]), float(b[k, j])
                a_normal, b_normal = float(a[0, j]), float(b[0, j])
                a_relative, b_relative = percent_change(a_normal, a_value), percent_change(b_normal, b_value)
                output.append({
                    'dataset': dataset, 'left_model': left, 'right_model': right,
                    'condition': condition, 'metric': metric, 'left_value': a_value, 'right_value': b_value,
                    'left_normal': a_normal, 'right_normal': b_normal,
                    'left_change_vs_normal_percent': a_relative, 'right_change_vs_normal_percent': b_relative,
                    'left_retention_percent': 100 * a_value / a_normal if a_normal else None,
                    'right_retention_percent': 100 * b_value / b_normal if b_normal else None,
                    'relative_loss_narrowing_pp': (
                        b_relative - a_relative if a_relative is not None and b_relative is not None else None
                    ),
                    'right_minus_left_pp': (b_value - a_value) * 100,
                    'right_vs_left_percent': percent_change(a_value, b_value),
                    'absolute_loss_difference_in_differences_pp': (
                        (b_value - b_normal) - (a_value - a_normal)
                    ) * 100,
                    'left_shuffle3b_minus_shuffle3a_pp': float(a[3, j] - a[2, j]) * 100,
                    'right_shuffle3b_minus_shuffle3a_pp': float(b[3, j] - b[2, j]) * 100,
                })
    return output


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for name in ('historical', 'metrics', 'comparison', 'beauty', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not sys.flags.optimize
    started = time.monotonic()
    stats = {'inputs': [], 'per_user_values': 2 * len(CONDITIONS) * USERS * len(METRICS), 'checks': {}}
    stats['inputs'].extend(identity(args.historical / name, expected) for name, expected in HISTORICAL_SHA.items())
    stats['inputs'].append(identity(args.beauty, BEAUTY_SHA))
    comparison_members = read_json(args.comparison / 'completion.json')['files']
    metric_members = read_json(args.metrics / 'completion.json')['files']
    for name in ('arrays.npz', 'summary.json', 'metrics.csv', 'effects.csv', 'cross_dataset.csv'):
        stats['inputs'].append(identity(args.comparison / name, comparison_members[name]))
    metric_files = ['paired/arrays.npz', 'paired/summary.json']
    metric_files.extend(f'{mode}/primary/per_user_metrics.npz' for mode in CONDITIONS)
    for name in metric_files:
        stats['inputs'].append(identity(args.metrics / name, metric_members[name]))
    b_arrays = []
    with np.load(args.historical / 'arrays.npz', allow_pickle=False) as archived:
        check_axis(archived)
        assert archived['condition'].tolist() == list(CONDITIONS)
        a_array = archived['per_user_values']
    for mode in CONDITIONS:
        source = args.metrics / mode / 'primary/per_user_metrics.npz'
        with np.load(source, allow_pickle=False) as official:
            check_axis(official)
            b_arrays.append(official['values'])
    matrices = np.stack((a_array, np.stack(b_arrays)))
    assert matrices.shape == (2, len(CONDITIONS), USERS, len(METRICS))
    assert matrices.dtype == np.float64 and np.isfinite(matrices).all()
    draws, draw_hash = bootstrap(matrices)
    with np.load(args.comparison / 'arrays.npz', allow_pickle=False) as evidence:
        check_axis(evidence, metric_key='metric')
        assert evidence['model'].tolist() == ['A', 'B'] and evidence['condition'].tolist() == list(CONDITIONS)
        stats['checks']['formal_comparison_per_user_max_abs_error'] = check_error(matrices, evidence['per_user_values'])
        stats['checks']['formal_comparison_condition_draw_max_abs_error'] = check_error(draws, evidence['bootstrap_means'])
    verify_draw_parameters(read_json(args.comparison / 'summary.json')['bootstrap'])
    stats['checks']['within_model'] = {
        'A': check_within(args.historical, matrices[0], draws[:, 0]),
        'B': check_within(args.metrics / 'paired', matrices[1], draws[:, 1]),
    }
    tables = np.stack(tuple(points(model) for model in matrices))
    rows = [
        dict(model=model, condition=mode, **dict(zip(METRICS, table[k].tolist(), strict=True)))
        for model, table in zip(('A', 'B'), tables, strict=True) for k, mode in enumerate(CONDITIONS)
    ]
    stats['checks']['formal_comparison_metrics_max_abs_error'] = verify_table(
        rows, read_csv(args.comparison / 'metrics.csv'), ('model', 'condition'))
    effects = effect_rows(tables, draws)
    stats['checks']['formal_comparison_effects_max_abs_error'] = verify_table(
        effects, read_csv(args.comparison / 'effects.csv'), ('comparison', 'condition', 'metric'))
    beauty = read_csv(args.beauty)
    assert [(row['model'], row['condition']) for row in beauty] == [
        (model, condition) for model in ('A', 'A′', 'B') for condition in CONDITIONS]
    beauty_a, beauty_aprime, beauty_b = np.asarray(
        [[float(row[key]) for key in METRICS] for row in beauty]).reshape(3, len(CONDITIONS), len(METRICS))
    a, b = tables
    existing_cross = existing_cross_rows((
        ('Beauty A′/B', beauty_aprime, beauty_b), ('Instruments historical A/B', a, b)))
    stats['checks']['formal_cross_dataset_max_abs_error'] = verify_table(
        existing_cross, read_csv(args.comparison / 'cross_dataset.csv'), ('dataset_comparison', 'condition', 'metric'))
    contrasts = contrast_rows((
        ('Instruments', 'A', 'B', a, b), ('Beauty', 'A′', 'B', beauty_aprime, beauty_b),
        ('Beauty', 'A', 'A′', beauty_a, beauty_aprime), ('Beauty', 'A', 'B', beauty_a, beauty_b)))
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / 'instruments_metrics_verified.csv', rows)
    write_csv(args.output / 'paired_effects_verified.csv', effects)
    write_csv(args.output / 'cross_dataset_all_metrics.csv', contrasts)
    stats.update(
        result='PASS', user_axis_sha256=AXIS, users=USERS, numpy=np.__version__, python=sys.version,
        argv=sys.argv, tolerance=TOLERANCE, metrics_count=len(METRICS), conditions=CONDITIONS,
        bootstrap={'rng': 'NumPy PCG64', 'seed': SEED, 'replicates': DRAWS, 'replacement': True,
                   'draw_indices_sha256_little_endian': draw_hash, 'bounds': [2.5, 97.5],
                   'percentile_method': 'independently sorted and linearly interpolated',
                   'multiple_comparison_adjustment': False,
                   'scope': 'one fixed trained A/B pair and fixed V2 interventions; paired test-user sampling'},
        effects_rows=len(effects), cross_dataset_rows=len(contrasts), wall_seconds=time.monotonic() - started,
    )
    record = json.dumps(stats, ensure_ascii=False, indent=2)
    (args.output / 'statistical_verification.json').write_text(record + '\n')
    print(record)


if __name__ == '__main__':
    main()
