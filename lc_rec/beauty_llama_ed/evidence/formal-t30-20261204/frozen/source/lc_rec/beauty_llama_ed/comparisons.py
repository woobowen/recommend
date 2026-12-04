"""Compare the formal ED metrics with Beauty A, A′ and B using a common user bootstrap."""

import argparse
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from lc_rec.beauty_history_attention.aprime_results import (
    BOOTSTRAP_SEED, REPLICATES, checked_file, condition_bootstrap, historical_a, write_csv,
)
from lc_rec.beauty_history_attention.prediction_store import write_json
from lc_rec.shuffle_v2 import independent_beauty_review as ref
from .independent_metrics import ROOT


HISTORY = ROOT / 'shuffle/results/v2-a0-beauty-letter/final-r0/metrics.csv'
A_VALUES = Path('/data/bwwu/lc-rec/letter-shuffle-v2-beauty')
A_ARRAY_NAMES = ('da3fd116943e17635f9acd611684e8aa42b6295cba559521c9808d5e3afc1184',
                 '9cada8ee72ab22d0f419fb55744a6b0930219a7f0edca0893ff515aac1eb9e07',
                 '0cb31553fe9fe2b080ccd2a3f6b05260c1e99055999d24d3b0b7eee989646765',
                 '2f400812c724bd61d35a7e23c4034855a17d85182cc7a1dea0bbca148832c8e9',
                 'd140e15e67bc91d2f174a9bba44a4b17370d6f49fe57778b3e5d3c11390480f1')
APRIME_B = Path('/data/bwwu/lc-rec/beauty-history-attention-20261127/formal-a-prime-letter-beauty-20261129'
                '/attempt-r1/comparison')
APRIME_B_SHA = 'f2931c434b3e3aa1276f9bc690788d8062b0e2ab52b83ce4b27b7cb9a8c0ccb4'
LABELS = ('A', 'LETTER-Beauty-LLaMA-ED', 'A′', 'B')
MAIN = [f'{key}@{cutoff}' for key in ('ItemHit', 'ItemNDCG') for cutoff in (5, 10, 20)]


def order_keys(value):
    v = value.tolist()
    ref.require(len(v) == len(ref.METRICS) and set(v) == set(ref.METRICS), 'Frozen metric columns')
    return [v.index(k) for k in ref.METRICS]


def comparison_inputs(metrics, historical_path, historical_arrays, aprime_b):
    receipt = ref.read(metrics / 'completion.json')['files']
    for name in ('summary.json', 'arrays.npz'):
        checked_file(metrics / name, receipt[name])
    summary = ref.read(metrics / 'summary.json')
    ref.require(summary['status'] == 'PASS' and summary['scope'] == 'formal' and
                summary['users_per_condition'] == ref.USERS, 'Formal full-axis ED metric input required')
    with np.load(metrics / 'arrays.npz', allow_pickle=False) as z:
        ref.require(np.array_equal(z['row_idx'], np.arange(ref.USERS)) and
                    z['condition'].tolist() == list(ref.MODES), 'ED condition or row axis')
        ed = z['per_user_values'][:, :, order_keys(z['metric'])]
        joined = {key: z[key] for key in ('user_id', 'target_item_id', 'target_sid')}
    ref.require(ref.sha256(ref.compact(tuple(joined['user_id']))).hexdigest() == ref.FROZEN_AXIS, 'ED user axis')
    old_path = aprime_b / 'arrays.npz'
    fixed_old = ref.file_identity(old_path)
    ref.require(fixed_old['sha256'] == APRIME_B_SHA, 'Existing A′/B side-by-side array identity')
    with np.load(old_path, allow_pickle=False) as z:
        ref.require(str(z['user_axis_sha256']) == ref.FROZEN_AXIS and z['model'].tolist() == ['A′', 'B'] and
                    z['condition'].tolist() == list(ref.MODES) and
                    np.array_equal(z['row_idx'], np.arange(ref.USERS)), 'Old A′/B axes differ')
        ref.require(all(np.array_equal(z[k], joined[k]) for k in joined), 'ED/A′/B per-user target axis differs')
        order = order_keys(z['metric'])
        ap, b = z['per_user_values'][:, :, :, order]
        old_draws = z['bootstrap_means'][:, :, :, order]
    a_matrices, a_identities = [], []
    for condition, expected in zip(ref.MODES, A_ARRAY_NAMES, strict=True):
        path = historical_arrays / f'cpu-eval-{condition}-r0/primary/per_user_metrics.npz'
        identity = ref.file_identity(path)
        ref.require(identity['sha256'] == expected, ('A historical per-user input identity', condition))
        a_identities.append(identity)
        with np.load(path, allow_pickle=False) as z:
            ref.require(str(z['user_axis_sha256']) == ref.FROZEN_AXIS and
                        np.array_equal(z['row_idx'], np.arange(ref.USERS)), ('A historical axis', condition))
            a_matrices.append(z['values'][:, order_keys(z['keys'])])
    published, historical = historical_a(historical_path)
    a = np.stack(a_matrices)
    ref.require(ref.difference([ref.point_estimates(x) for x in a], published) <= ref.TOLERANCE,
                'Historical A per-user arrays disagree with the published table')
    values = np.stack((a, ed, ap, b))
    ref.require(values.shape == (4, len(ref.MODES), ref.USERS, len(ref.METRICS)) and np.isfinite(values).all(),
                'Formal metric matrix axes or finiteness')
    return values, joined, old_draws, {'A_table': historical, 'A_arrays': a_identities,
                                     'A_prime_B_arrays': fixed_old, 'ED_metric_completion': ref.file_identity(metrics / 'completion.json')}


def effects(tables, draws):
    def contrast(comparison, condition, left, right, difference, both_changes=False):
        bounds = np.percentile(difference, [2.5, 97.5], axis=0, method='linear')
        for j, metric in enumerate(ref.METRICS):
            l, r = float(left[j]), float(right[j])
            ratio = r / l if l and not both_changes else None
            yield dict(comparison=comparison, condition=condition, metric=metric, left=l, right=r,
                       absolute_change=r - l, percentage_point_change=100 * (r - l),
                       relative_change_percent=100 * (ratio - 1) if ratio is not None else None,
                       retention_percent=100 * ratio if ratio is not None else None,
                       ci95_low=float(bounds[0, j]), ci95_high=float(bounds[1, j]))

    ed = 1
    for i in (0, 2, 3):
        yield from contrast(f'{LABELS[ed]} − {LABELS[i]}', 'normal', tables[i, 0], tables[ed, 0],
                            draws[:, ed, 0] - draws[:, i, 0])
    for i, label in enumerate(LABELS):
        for j, mode in enumerate(ref.MODES[1:], 1):
            yield from contrast(f'{label}: Shuffle − Normal', mode, tables[i, 0], tables[i, j],
                                draws[:, i, j] - draws[:, i, 0])
    for j, mode in enumerate(ref.MODES[1:], 1):
        for i in (0, 2, 3):
            yield from contrast(f'{LABELS[ed]} − {LABELS[i]}', mode, tables[i, j], tables[ed, j],
                                draws[:, ed, j] - draws[:, i, j])
            yield from contrast(f'Difference in change: {LABELS[ed]} − {LABELS[i]}', mode,
                                tables[i, j] - tables[i, 0], tables[ed, j] - tables[ed, 0],
                                (draws[:, ed, j] - draws[:, ed, 0]) - (draws[:, i, j] - draws[:, i, 0]),
                                both_changes=True)
    for i, label in enumerate(LABELS):
        for left, right in ((1, 4), (2, 3), (2, 4), (3, 4)):
            yield from contrast(f'{label}: {ref.MODES[right]} − {ref.MODES[left]}', ref.MODES[right],
                                tables[i, left], tables[i, right], draws[:, i, right] - draws[:, i, left])


def compare(metrics, output, a_table, a_arrays, aprime_b):
    started = time.monotonic()
    matrices, axes, fixed_draws, inputs = comparison_inputs(metrics, a_table, a_arrays, aprime_b)
    tables = np.stack([np.stack(list(map(ref.point_estimates, m))) for m in matrices])
    draws, digest = condition_bootstrap(matrices)
    drift = ref.difference(draws[:, 2:], fixed_draws)
    ref.require(drift <= ref.TOLERANCE, ('Shared draws do not reproduce frozen Beauty comparison', drift))
    rows = [dict(model=model, condition=condition, **dict(zip(ref.METRICS, tables[i, j], strict=True)))
            for j, condition in enumerate(ref.MODES) for i, model in enumerate(LABELS)]
    output.parent.mkdir(parents=True, exist_ok=True)
    ref.require(not output.exists() and not output.is_symlink(), ('Output already exists', output))
    stage = Path(tempfile.mkdtemp(prefix=f'.{output.name}.', dir=output.parent))
    write_csv(stage / 'metrics.csv', rows)
    write_csv(stage / 'main_item_table.csv', [{k: row[k] for k in ('model', 'condition', *MAIN)} for row in rows])
    write_csv(stage / 'effects.csv', list(effects(tables, draws)))
    np.savez_compressed(stage / 'draws.npz', model=LABELS, condition=ref.MODES, metric=ref.METRICS,
                        bootstrap_means=draws, row_idx=np.arange(ref.USERS), **axes)
    summary = dict(status='PASS', data=inputs, users=ref.USERS, user_axis_sha256=ref.FROZEN_AXIS,
                   primary_metrics={'ItemHit': 'CCE item Recall', 'ItemNDCG': 'CCE item NDCG'},
                   bootstrap=dict(seed=BOOTSTRAP_SEED, rng='NumPy PCG64', repetitions=REPLICATES,
                                  replacement=True, percentile_method='linear', bounds=[2.5, 97.5],
                                  multiplicity_adjustment=False, sampled_axis='paired test users',
                                  interpretation='Each trained model and realized perturbation are fixed. Intervals quantify user-sample uncertainty.',
                                  indices_sha256_little_endian=digest, archived_A_prime_B_draw_max_abs_error=drift),
                   differences=dict(absolute='right minus left', relative='100 × (right/left − 1)',
                                    retention='100 × right/left', undefined='empty CSV field for zero denominator',
                                    intervals='absolute metric units'),
                   interpretation='ED also changes capacity, optimization and the history compute path. This comparison has no parameter- or compute-matched control.',
                   elapsed_seconds=time.monotonic() - started)
    write_json(stage / 'summary.json', summary)
    write_json(stage / 'completion.json', {'files': {p.name: ref.file_identity(p) | {'path': p.name}
                                                    for p in stage.iterdir()}})
    ref.require(not output.exists() and not output.is_symlink(), ('Output already exists', output))
    stage.rename(output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metrics', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--a-table', type=Path, default=HISTORY)
    parser.add_argument('--a-arrays', type=Path, default=A_VALUES)
    parser.add_argument('--aprime-b-comparison', type=Path, default=APRIME_B)
    args = parser.parse_args()
    print(json.dumps(compare(args.metrics, args.output, args.a_table, args.a_arrays, args.aprime_b_comparison), ensure_ascii=False))


if __name__ == '__main__':
    main()
