"""Materialize LETTER seqrec inputs directly from the frozen GRID item axis."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import torch
from tfrecord.reader import example_loader

from common import ROOT, sha, write

SID_PATH = ROOT / 'experiments/toys_rkmeans_qwen_20261010_093036/semantic_ids.pt'
SID_HASH = 'c6d516be6b65708137e8eea078736b24f88fd50b45c132ac376947dd71c132ed'
DATA = ROOT / 'original_assets/data/amazon_data/toys'
SPLITS = ('training', 'evaluation', 'testing')


def read_split(split):
    sequences = {}
    sources = {}
    for path in sorted((DATA / split).glob('*.tfrecord.gz')):
        sources[str(path.relative_to(DATA))] = sha(path)
        for row in example_loader(str(path), None, {'user_id': 'int', 'sequence_data': 'int'},
                                  compression_type='gzip'):
            user = int(row['user_id'][0])
            if user in sequences:
                raise ValueError(f'Duplicate GRID user {user} in {split}')
            sequences[user] = [int(item) for item in row['sequence_data']]
    if len(sources) != 152 or len(sequences) != 19412:
        raise ValueError(f'Unexpected GRID {split} file or user count')
    return sequences, sources


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data', type=Path)
    args = parser.parse_args()
    data = args.data / 'Toys'
    if sha(SID_PATH) != SID_HASH:
        raise ValueError('GRID Toys SID digest changed')
    sid = torch.load(SID_PATH, map_location='cpu', weights_only=True)
    if sid.shape != (4, 11924) or sid.dtype != torch.int64 or not ((sid >= 0) & (sid <= 255)).all():
        raise ValueError('Unexpected GRID Toys SID tensor')
    if torch.unique(sid.T, dim=0).shape[0] != sid.shape[1]:
        raise ValueError('Toys SID identity requires unique full codes')
    with ThreadPoolExecutor(max_workers=3) as pool:
        (train, tr_files), (valid, va_files), (test, te_files) = pool.map(read_split, SPLITS)
    if train.keys() != valid.keys() or valid.keys() != test.keys():
        raise ValueError('Toys split user axes disagree')
    interactions = {}
    for user in sorted(test):
        if valid[user][:-1] != train[user][-20:] or test[user][:-1] != (train[user] + valid[user][-1:])[-20:]:
            raise ValueError(f'GRID history prefix disagreement for user {user}')
        events = train[user] + [valid[user][-1], test[user][-1]]
        if any(not 0 <= item < sid.shape[1] for item in events):
            raise ValueError(f'GRID item out of range for user {user}')
        interactions[str(user)] = events
    codes = {str(item): [f'<{layer}_{value}>' for layer, value in zip('abcd', values)]
             for item, values in enumerate(sid.T.tolist())}
    index_file = data / 'Toys.index.json'
    interaction_file = data / 'Toys.inter.json'
    write(index_file, codes)
    write(interaction_file, interactions)
    receipt = {
        'sid_source': str(SID_PATH), 'sid_sha256': SID_HASH, 'source_splits': tr_files | va_files | te_files,
        'users': len(test), 'items': len(codes), 'train_samples': sum(len(s) - 1 for s in train.values()),
        'user_axis': 'ascending original GRID user_id', 'history': 20,
        'files': {p.name: sha(p) for p in (index_file, interaction_file)},
    }
    write(data / 'provenance.json', receipt)
    print(json.dumps({key: val for key, val in receipt.items() if key != 'source_splits'}))


if __name__ == '__main__':
    main()
