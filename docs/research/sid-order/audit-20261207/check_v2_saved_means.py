"""Verify published V2 point estimates using the frozen per-user matrices."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def check(matrix_path, table_path):
    with np.load(matrix_path, allow_pickle=False) as matrix:
        keys = matrix['keys' if 'keys' in matrix else 'metric']
        conditions = matrix['condition' if 'condition' in matrix else 'conditions']
        users = matrix['row_idx']
        values = matrix['per_user_values']
        assert np.array_equal(users, np.arange(len(users)))
        assert len(set(keys)) == len(keys) == 16
        assert set(conditions) == {'normal', 'shuffle2', 'shuffle3a', 'shuffle3b', 'shuffle4'}
        assert values.shape == (5, len(users), 16) and np.isfinite(values).all()
        means = values.mean(axis=1, dtype=np.float64)
        comparisons = list(matrix['comparison'])
        by_condition_values = dict(zip(conditions, values, strict=True))
        differences = []
        for comparison in comparisons:
            treatment, baseline = comparison.split('-', 1)
            differences.append(by_condition_values[treatment] - by_condition_values[baseline])
        assert matrix['per_user_differences'].shape == (len(comparisons), len(users), len(keys))
        difference_error = float(np.max(np.abs(differences - matrix['per_user_differences'])))
        assert difference_error <= 1e-13
    with table_path.open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    if 'condition' in rows[0]:
        by_condition = {row['condition']: row for row in rows}
        assert len(rows) == len(conditions) == len(by_condition)
        expected = [[float(by_condition[c][k]) for k in keys] for c in conditions]
    else:
        by_metric = {row['metric']: row for row in rows}
        assert len(rows) == len(keys) == len(by_metric)
        expected = [[float(by_metric[k][c]) for k in keys] for c in conditions]
    point_error = float(np.max(np.abs(means - expected)))
    assert point_error <= 1e-13
    return {
        'users': len(users), 'metrics': list(keys), 'conditions': list(conditions),
        'per_user_cells': int(values.size), 'checked_means': int(means.size), 'paired_comparisons': comparisons,
        'max_absolute_point_error': point_error,
        'max_absolute_paired_difference_error': difference_error,
        'matrix': str(matrix_path), 'table': str(table_path),
        'scope': 'Mean and declared paired comparisons from existing arrays. No bootstrap sampling, candidate scoring or model computation.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('matrix', type=Path)
    parser.add_argument('table', type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.matrix, args.table), ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
