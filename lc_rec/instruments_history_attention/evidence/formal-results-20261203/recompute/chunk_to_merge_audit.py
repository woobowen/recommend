#!/usr/bin/env python3
"""Verify every committed prediction payload is the exact corresponding final byte segment."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic


MODES = ('normal', 'shuffle2', 'shuffle3a', 'shuffle3b', 'shuffle4')
EXPECTED_USERS = 24772


def checked(ok, reason):
    if not ok:
        raise ValueError(reason)


def main():
    started = monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('generation', type=Path)
    args = parser.parse_args()
    root = args.generation
    spec_bytes = (root / 'generation-spec.json').read_bytes()
    spec = json.loads(spec_bytes)
    spec_sha = sha256(spec_bytes).hexdigest()
    completion = json.loads((root / 'final/completion.json').read_bytes())
    checked(completion['spec_sha256'] == spec_sha and spec['schema'] == completion['schema'] == 1, 'spec version or final binding')
    assignment = spec['assignment']
    checked(sorted(assignment) == list(range(EXPECTED_USERS)), 'complete assignment')
    chunk_users = spec['chunk_users']
    offsets = range(0, EXPECTED_USERS, chunk_users)
    paths = sorted((root / 'chunks').iterdir())
    checked(len(paths) == len(offsets), 'wrong number of chunks')
    merged_hashes = {mode: sha256() for mode in MODES}
    receipt_id_stream = sha256()
    size = dict.fromkeys(MODES, 0)
    with ExitStack() as stack:
        merged = {mode: stack.enter_context((root / 'final' / mode / 'predictions.rank0.jsonl').open('rb'))
                  for mode in MODES}
        for ordinal, (offset, path) in enumerate(zip(offsets, paths, strict=True)):
            receipt_bytes = (path / 'chunk.json').read_bytes()
            receipt_id_stream.update(sha256(receipt_bytes).digest())
            receipt = json.loads(receipt_bytes)
            expected = assignment[offset:offset + chunk_users]
            checked(path.is_dir() and not path.is_symlink() and path.name == f'{ordinal:06d}'
                    and receipt['ordinal'] == ordinal and receipt['schema'] == 1
                    and receipt['assignment'] == expected and receipt['spec_sha256'] == spec_sha
                    and set(receipt['files']) == set(MODES), ('chunk receipt', ordinal))
            for mode, reader in merged.items():
                chunk_file = path / f'{mode}.jsonl'
                checked(chunk_file.is_file() and not chunk_file.is_symlink(), ('chunk payload kind', ordinal, mode))
                raw = chunk_file.read_bytes()
                claim = receipt['files'][mode]
                checked(sha256(raw).hexdigest() == claim['sha256'] and len(raw) == claim['bytes']
                        and raw.endswith(b'\n') and raw.count(b'\n') == len(expected)
                        and reader.read(len(raw)) == raw, ('chunk payload or final segment', ordinal, mode))
                merged_hashes[mode].update(raw)
                size[mode] += len(raw)
        checked(not any(reader.read(1) for reader in merged.values()), 'trailing merged bytes')
    final = {mode: {'bytes': size[mode], 'sha256': merged_hashes[mode].hexdigest()} for mode in MODES}
    checked(all(claim == completion['files'][f'{mode}/predictions.rank0.jsonl'] for mode, claim in final.items()), 'final member pins')
    print(json.dumps(dict(status='PASS_EXACT_TRANSACTION_PAYLOADS_TO_FINAL_MERGE',
                          chunks=len(paths), chunk_users=chunk_users, users_per_condition=EXPECTED_USERS,
                          condition_files=len(MODES) * len(paths), checked_bytes_all_conditions=sum(size.values()),
                          generation_spec_sha256=spec_sha,
                          receipt_digest_concatenation_sha256=receipt_id_stream.hexdigest(),
                          receipt_concatenation_encoding='32-byte binary SHA-256 digest of each raw chunk.json in ordinal order',
                          final_by_condition=final, elapsed_seconds=monotonic() - started), indent=2))


if __name__ == '__main__':
    main()
