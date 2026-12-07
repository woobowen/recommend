"""Independent review of the candidate and publication claims without project helpers."""
import csv
import gzip
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np


BASE = Path(__file__).resolve().parents[1]
CAPTURE = BASE / 'metrics/capture'
COMPARISON = BASE / 'comparison'
PUBLICATION = BASE / 'integration' if (BASE / 'integration/RESULTS.md').is_file() else BASE
MODES = ['normal', 'shuffle2', 'shuffle3a', 'shuffle3b', 'shuffle4']
ED_LABEL = 'LETTER-Beauty-LLaMA-ED'
LABELS = ['A', ED_LABEL, 'A′', 'B']
MAIN = ['ItemHit@5', 'ItemHit@10', 'ItemHit@20', 'ItemNDCG@5', 'ItemNDCG@10', 'ItemNDCG@20']
USERS = 22363


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def recompute_ed():
    catalog = json.loads((CAPTURE / 'frozen/Beauty.index.json').read_text())
    symbols = sorted({symbol for tokens in catalog.values() for symbol in tokens})
    token_to_symbol = dict(enumerate(symbols, start=32000))
    catalog_size = Counter(tuple(sid) for sid in catalog.values())
    ordered = np.empty((5, USERS, 20, 4), dtype=np.uint16)
    axes = [[], [], []]
    identity = [0] * 5
    ordinal = list(range(20))
    with gzip.open(CAPTURE / 'candidates.jsonl.gz', 'rt') as candidates, gzip.open(CAPTURE / 'frozen/inputs.jsonl.gz', 'rt') as inputs:
        for i, (rowline, inputline) in enumerate(zip(candidates, inputs, strict=True)):
            row, user, item, target, _source, conditions = json.loads(rowline)
            frozen = json.loads(inputline)
            assert row == i == frozen['row_idx'] and user == frozen['user_id']
            assert target == ''.join(catalog[item]) == frozen['target']
            for key, value in zip(axes, (user, item, target), strict=True):
                key.append(value)
            for j, mode in enumerate(MODES):
                _perms, beams, order, _timing, overrides = conditions[j]
                assert len(beams) == 20 and len(order) == 20
                assert order == sorted(ordinal, key=lambda k: beams[k][4], reverse=True)
                if j and not frozen['conditions'][mode]['input_changed']:
                    assert (beams, order, overrides) == (conditions[0][1], conditions[0][2], conditions[0][4])
                    identity[j] += 1
                ordered[j, i] = [beams[k][:4] for k in order]
    assert identity == [0, 640, 6, 6, 0] and len(set(axes[0])) == USERS
    for pos in range(4):
        valid_symbols = {sid[pos] for sid in catalog.values()}
        allowed = [index for index, symbol in token_to_symbol.items() if symbol in valid_symbols]
        assert np.isin(ordered[..., pos], allowed).all()
    sid_codes, inverse = np.unique(ordered.reshape(-1, 4), axis=0, return_inverse=True)
    code_map = {tuple(token_to_symbol[int(x)] for x in code): i for i, code in enumerate(sid_codes)}
    widths = np.ones(len(code_map), dtype=np.int64)
    for sid, i in code_map.items():
        widths[i] = catalog_size.get(sid, 1)
    wanted = np.array([code_map.get(tuple(catalog[item]), -1) for item in axes[1]], dtype=np.int64)
    ranked = inverse.reshape(5, USERS, 20)
    sorted_codes = np.sort(ranked, axis=-1)
    assert not (sorted_codes[..., 1:] == sorted_codes[..., :-1]).any()
    hit = ranked == wanted[None, :, None]
    found = hit.any(axis=-1)
    sid_rank = np.where(found, hit.argmax(axis=-1) + 1, 0)
    first_expanded = np.where(found, np.sum(widths[ranked] * (np.arange(1, 21) < sid_rank[..., None]), axis=-1) + 1, 0)
    target_widths = np.array([catalog_size[tuple(catalog[item])] for item in axes[1]])
    item_credits = []
    discounts = []
    for cut in (5, 10, 20):
        item_credit = np.zeros((5, USERS))
        discount = item_credit.copy()
        for offset in range(int(target_widths.max())):
            rank = first_expanded + offset
            good = (rank <= cut) & found & (offset < target_widths)
            item_credit += good
            discount[good] += 1 / np.log2(rank[good] + 1)
        item_credits.append(item_credit / target_widths)
        discounts.append(discount / target_widths)
    sid_discounts, sid_mrr = [], []
    for cut in (5, 10, 20):
        good = (sid_rank > 0) & (sid_rank <= cut)
        discount = np.zeros_like(sid_rank, dtype=float)
        reciprocal = discount.copy()
        discount[good] = 1 / np.log2(sid_rank[good] + 1)
        reciprocal[good] = 1 / sid_rank[good]
        sid_discounts.append(discount)
        sid_mrr.append(reciprocal)
    values = np.stack([*((sid_rank > 0) & (sid_rank <= cut) for cut in (1, 5, 10, 20)),
                       *sid_discounts, *sid_mrr, *item_credits, *discounts], axis=-1)
    with np.load(CAPTURE / 'official/arrays.npz', allow_pickle=False) as official:
        assert all(np.array_equal(official[key], expected) for key, expected in zip(
            ('user_id', 'target_item_id', 'target_sid'), axes, strict=True))
        assert np.array_equal(official['first_target_rank'], sid_rank)
        delta = float(np.max(np.abs(values - official['per_user_values'])))
        assert delta <= 1e-13
        keys = list(official['metric'])
    return values, axes, identity, keys, delta


def derive_effect_story(values, axes, keys):
    h = COMPARISON / 'historical'
    old = np.load(h / 'arrays.npz', allow_pickle=False)
    for key, expected in zip(('user_id', 'target_item_id', 'target_sid'), axes, strict=True):
        assert np.array_equal(old[key], expected)
    a = []
    for mode in MODES:
        path = h / f'cpu-eval-{mode}-r0/primary/per_user_metrics.npz'
        with np.load(path, allow_pickle=False) as z:
            assert np.array_equal(z['row_idx'], list(range(USERS)))
            a.append(z['values'][:, [list(z['keys']).index(key) for key in keys]])
    ap, b = old['per_user_values'][..., [list(old['metric']).index(key) for key in keys]]
    matrices = np.stack((a, values, ap, b))
    means = matrices.mean(axis=2)
    main_indexes = [keys.index(key) for key in MAIN]
    main = means[..., main_indexes]
    official = {(row['model'], row['condition']): row for row in csv_rows(COMPARISON / 'official/main_item_table.csv')}
    assert max(abs(float(official[label, mode][key]) - main[i, j, k])
               for (i, label), (j, mode), (k, key) in itertools.product(
                   enumerate(LABELS), enumerate(MODES), enumerate(MAIN))) < 1e-13
    assert np.all(main[1, 0] < main[[0, 2, 3], 0])
    delta = main[:, 1:] - main[:, :1]
    relative = delta / main[:, :1] * 100
    assert (round(float(relative[1].min()), 2), round(float(relative[1].max()), 2)) == (-2.41, 1.34)
    assert np.all(delta[1] > delta[[0, 2]])
    assert np.all(main[1] < main[3])
    assert np.all(main[1, [2, 4]] > main[[[0], [2]], [2, 4]])
    assert np.all(main[1, 1] < main[[0, 2], 1])
    shuffle3b_improved = {LABELS[i]: [key for k, key in enumerate(MAIN) if main[1, 3, k] > main[i, 3, k]]
                          for i in (0, 2)}
    assert shuffle3b_improved == {'A': ['ItemHit@20', 'ItemNDCG@20'], 'A′': ['ItemHit@20']}
    assert np.all(delta[1, :, 1] > 0)
    table = {(r['comparison'], r['condition'], r['metric']): r for r in csv_rows(COMPARISON / 'official/effects.csv')}
    above = {label: [sum(float(table[f'Difference in change: {ED_LABEL} − {label}', mode, key]['ci95_low']) > 0
                         for key in MAIN) for mode in MODES[1:]] for label in ('A', 'A′', 'B')}
    assert above == {'A': [5, 6, 6, 6], 'A′': [6, 6, 6, 6], 'B': [2, 5, 4, 6]}
    assert all(float(table[f'{ED_LABEL}: Shuffle − Normal', mode, key]['ci95_low']) <= 0 <=
               float(table[f'{ED_LABEL}: Shuffle − Normal', mode, key]['ci95_high'])
               for mode, key in itertools.product(MODES[1:], MAIN))
    # Use 5,000 directly indexed samples of six user-level @20 contrasts;
    # no count-weighting, matrix multiplication, or saved-draw computation.
    by_user = np.column_stack([
        matrices[1, 4, :, keys.index('ItemHit@20')] - matrices[1, 0, :, keys.index('ItemHit@20')]
        - (matrices[i, 4, :, keys.index('ItemHit@20')] - matrices[i, 0, :, keys.index('ItemHit@20')]) for i in (0, 2, 3)] + [
        matrices[1, 4, :, keys.index('ItemNDCG@20')] - matrices[1, 0, :, keys.index('ItemNDCG@20')]
        - (matrices[i, 4, :, keys.index('ItemNDCG@20')] - matrices[i, 0, :, keys.index('ItemNDCG@20')]) for i in (0, 2, 3)])
    generator = np.random.Generator(np.random.PCG64(20261113))
    draws = np.empty((5000, 6))
    index_sha = hashlib.sha256()
    for sample in range(5000):
        indices = generator.integers(0, USERS, USERS, dtype=np.int64)
        index_sha.update(indices.astype('<i8', copy=False).tobytes())
        draws[sample] = by_user[indices].mean(axis=0)
    summary = json.loads((COMPARISON / 'official/summary.json').read_text())
    assert index_sha.hexdigest() == summary['bootstrap']['indices_sha256_little_endian']
    actual_bounds = np.percentile(draws, [2.5, 97.5], axis=0)
    contrasts = [(c, m) for m in ('ItemHit@20', 'ItemNDCG@20') for c in ('A', 'A′', 'B')]
    review = {}
    for i, (label, key) in enumerate(contrasts):
        row = table[f'Difference in change: {ED_LABEL} − {label}', 'shuffle4', key]
        assert np.isclose(by_user[:, i].mean(), float(row['absolute_change']), rtol=0, atol=1e-13)
        assert np.allclose(actual_bounds[:, i], [float(row['ci95_low']), float(row['ci95_high'])], rtol=0, atol=1e-13)
        review[f'{label}/{key}'] = dict(point_pp=float(by_user[:, i].mean() * 100), interval_pp=(actual_bounds[:, i] * 100).tolist())
    return dict(normal_ed_vs_controls_pp={label: ((main[1,0] - main[i,0])*100).tolist() for i, label in enumerate(LABELS) if i != 1},
                shuffle3b_improved=shuffle3b_improved, relative_ed_bounds_percent=[float(relative[1].min()), float(relative[1].max())],
                above_zero_did_by_control_and_perturbation=above, bootstrap_index_sha256=index_sha.hexdigest(),
                shuffle4_independent_effects=review,
                sha256={path.name: sha(path) for path in (PUBLICATION / 'RESULTS.md', PUBLICATION / 'PRIMARY_TABLES.md',
                        CAPTURE / 'candidates.jsonl.gz', COMPARISON / 'official/effects.csv')})


def main():
    ed, axes, identity, keys, delta = recompute_ed()
    result = derive_effect_story(ed, axes, keys)
    print(json.dumps(dict(status='PASS', verified_ed_metrics=int(ed.size), exact_ed_first_target_rank=True,
                          numeric_delta_max=delta, identity_predictions=dict(zip(MODES, identity)), **result), indent=2))


if __name__ == '__main__':
    main()
