"""Recompute formal window schedules on CPU with the route's existing Torch interpreter."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch


def identity(path):
    return json.loads(path.read_bytes())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('route_root', type=Path)
    args = cli.parse_args()
    identities = sorted(args.route_root.glob('train*/identity.json'))
    first = identity(identities[0])
    effective = identity(identities[0].parent/'effective.json')
    assert effective['mode'] == 'formal' and effective['seed'] == 42
    count = effective['updates'] * effective['batch']
    cpu_generator = torch.Generator(device='cpu').manual_seed(effective['seed'])
    indices = torch.randperm(first['train_rows'], generator=cpu_generator, device='cpu')[:count].tolist()
    assert all(identity(path)['schedule'] == indices for path in identities)
    assert len(indices) == len(set(indices))
    print(json.dumps({
        'route': effective['route'], 'torch': torch.__version__, 'python': sys.executable,
        'seed': effective['seed'],'generator_device': str(cpu_generator.device),
        'train_population': first['train_rows'], 'budget_windows':count, 'identity_files': [str(p) for p in identities],
        'sha256':hashlib.sha256(json.dumps(indices,separators=(',', ':')).encode()).hexdigest(),
    }))


if __name__ == '__main__':
    main()
