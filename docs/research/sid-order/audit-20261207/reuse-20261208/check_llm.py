"""Read fixed LETTER assets and optionally inspect the existing A0 candidate projection."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess


RELEASE = '47eb914f3e03cb727cb8d88a3a648faaa5eb7254'
A0 = '4c6a83d9ba42dc2fe737792759e410ef1874da76'
V2 = 'e2f54ebd2d7709821de1071693f91644f5ed9a30'
B = '6a80a381b867ccfc1faada494edb01af48bedbc2'
ED = '00693c7b793a5f2e6528159efe1617155bc36e50'
MAIN = '88289d653cef83fc9318f4de8f814a99a6a783fc'
LETTER = 'lc_rec/letter/vendor/LETTER'
NORMAL = 'lc_rec/letter/evidence/formal_det_20261112/jobs/letter-a0-20261112-normal-det-seed42-r0'
METRICS = 'lc_rec/shuffle/results/v2-a0-instruments/final-20261121'
CONDITIONS = ['normal', 'shuffle2', 'shuffle3a', 'shuffle3b', 'shuffle4']


def git_blob(repo, ref, path):
    return subprocess.check_output(['git', '-C', str(repo), 'show', f'{ref}:{path}'])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def assets(repo, refs, expected, added_tokens=None, axis=None):
    data = {}
    identities = {}
    for kind, identity in refs.items():
        content = git_blob(repo, *identity)
        actual = sha(content)
        assert actual == expected[kind], (kind, actual, expected[kind])
        data[kind] = json.loads(content)
        identities[kind] = {'ref': identity[0], 'path': identity[1], 'bytes': len(content), 'sha256': actual}
    catalog, interactions, metadata = data['index'], data['inter'], data['item']
    assert set(catalog) == set(metadata)
    assert all(len(sid) == 4 for sid in catalog.values())
    assert all(re.fullmatch(f'<{letter}_[0-9]+>', token)
               for sid in catalog.values() for letter, token in zip('abcd', sid, strict=True))
    assert all(len(sequence) >= 3 and all(str(item) in catalog for item in sequence)
               for sequence in interactions.values())
    tokens = sorted({token for sid in catalog.values() for token in sid})
    tok_result = None
    if added_tokens:
        tok_payload = git_blob(repo, *added_tokens)
        tok = json.loads(tok_payload)
        assert tok == dict(zip(tokens, range(32000, 32000 + len(tokens)), strict=True))
        tok_result = {'ref': added_tokens[0], 'path': added_tokens[1], 'sha256': sha(tok_payload),
                      'sid_token_ids': [min(tok.values()), max(tok.values())]}
    collisions = Counter(tuple(sid) for sid in catalog.values())
    axis_sha = sha(json.dumps(list(interactions), ensure_ascii=False, separators=(',', ':')).encode())
    assert axis is None or axis_sha == axis, axis_sha
    test_sid = [''.join(catalog[str(sequence[-1])]) for sequence in interactions.values()]
    result = {'files': identities, 'item_count': len(catalog), 'test_user_count': len(interactions),
              'raw_interaction_count': sum(map(len, interactions.values())),
              'train_prefix_target_pairs': sum(len(sequence) - 3 for sequence in interactions.values()),
              'validation_targets_before_prompt_expansion': len(interactions),
              'test_visible_history_groups_at_20': sum(min(len(sequence) - 1, 20) for sequence in interactions.values()),
              'per_position_vocabulary': [len({sid[i] for sid in catalog.values()}) for i in range(4)],
              'distinct_sids': len(collisions), 'sid_group_sizes': dict(sorted(Counter(collisions.values()).items())),
              'test_targets_in_colliding_sid_group': sum(collisions[tuple(catalog[str(sequence[-1])])] > 1
                                                        for sequence in interactions.values()),
              'added_token_count': len(tokens), 'added_token_check': tok_result, 'user_axis_sha256': axis_sha,
              'has_asin_field': any(any(key.lower() == 'asin' for key in row) for row in metadata.values())}
    return result, interactions, test_sid


def a0_projection(repo, path, interactions, test_sid):
    import numpy as np

    frozen = json.loads(git_blob(repo, RELEASE, f'{METRICS}/review-export-manifest.json'))
    manifest = json.loads((path / 'review_export_manifest.json').read_text())
    assert manifest == frozen
    assert manifest['conditions_axis'] == CONDITIONS
    files = ['sequence_scores.npy', 'sorted_generation_order.npy', 'beam_dictionary_indices.npy', 'ranked_relevance.npy']
    shapes = [5, len(interactions), 20]
    scores, order, candidate_ids, relevance = [np.load(path / filename, allow_pickle=False) for filename in files]
    for filename, value in zip(files, (scores, order, candidate_ids, relevance), strict=True):
        assert list(value.shape) == shapes
        assert sha((path / filename).read_bytes()) == manifest['array_files'][filename]['sha256']
    dictionary_path = path / 'beam_dictionary.json'
    assert sha(dictionary_path.read_bytes()) == manifest['beam_dictionary']['sha256']
    dictionary = np.array([row[0] for row in json.loads(dictionary_path.read_text())])
    assert scores.dtype == np.float64 and np.isfinite(scores).all()
    assert np.array_equal(np.argsort(-scores, axis=-1, kind='stable'), order)
    assert candidate_ids.max() < len(dictionary)
    ordered_ids = np.take_along_axis(candidate_ids, order, axis=-1)
    for mode in range(len(CONDITIONS)):
        assert np.array_equal(dictionary[ordered_ids[mode]] == np.array(test_sid)[:, None], relevance[mode])
    cpu_path = path / 'cpu-inputs.jsonl'
    assert sha(cpu_path.read_bytes()) == manifest['fixed_inputs']['cpu-inputs.jsonl']['sha256']
    with cpu_path.open() as stream:
        for row_idx, (uid, target) in enumerate(zip(interactions, test_sid, strict=True)):
            row = json.loads(next(stream))
            assert (row['row_idx'], row['user_id'], row['target']) == (row_idx, uid, target)
        assert not stream.readline()
    return {'archive_source': f'{RELEASE}:{METRICS}/review-export-manifest.json',
            'conditions': CONDITIONS, 'raw_candidates': int(scores.size), 'score_dtype': str(scores.dtype),
            'candidate_dictionary_entries': len(dictionary), 'verified_stable_sort_and_sid_relevance': True,
            'verified_canonical_user_and_target_rows': len(test_sid)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('--a0-projection', type=Path)
    args = parser.parse_args()
    repo = args.repo
    cfg_i = json.loads(git_blob(repo, RELEASE, 'lc_rec/shuffle_v2/a0_instruments.json'))
    cfg_b = json.loads(git_blob(repo, RELEASE, 'lc_rec/shuffle_v2/a0_beauty_letter.json'))
    cfg_g = json.loads(git_blob(repo, RELEASE, 'lc_rec/shuffle_v2/a0_beauty_g3.json'))
    kinds = ('index', 'inter', 'item')
    inst_ref = {kind: (A0, f'{LETTER}/data/Instruments/Instruments.{kind}.json') for kind in kinds}
    beau_ref = {kind: (MAIN, f'Baseline Results/Beauty LETTER Llama/vendor/LETTER/data/Beauty/Beauty.{kind}.json')
                for kind in kinds}
    expected_i = {kind: next(x['sha256'] for x in cfg_i['files'] if x['path'].endswith(f'Instruments.{kind}.json'))
                  for kind in kinds}
    expected_b = {kind: next(x['sha256'] for x in cfg_b['files'] if x['path'].endswith(f'Beauty.{kind}.json'))
                  for kind in kinds}
    inst, users, target = assets(repo, inst_ref, expected_i, (RELEASE, f'{NORMAL}/formal_training/added_tokens.json'),
                                 cfg_i['user_axis_sha256'])
    beauty, _, _ = assets(repo, beau_ref, expected_b,
                          (MAIN, 'Baseline Results/Beauty LETTER Llama/checkpoint/added_tokens.json'))
    g3_ref = {**beau_ref, 'index': (RELEASE, 'lc_rec/a0_beauty/grid_sid_preparation/g3_conversion/Beauty.g3.index.json')}
    g3, _, _ = assets(repo, g3_ref, cfg_g['assets'])
    code = [
        (A0, f'{LETTER}/LETTER-LC-Rec/data.py'),
        (A0, f'{LETTER}/LETTER-LC-Rec/collator.py'),
        (A0, 'lc_rec/letter/scripts/formal_evaluate.py'),
        (A0, 'lc_rec/letter/scripts/formal_train.py'),
        (V2, 'lc_rec/shuffle_v2/core.py'),
        (V2, 'lc_rec/shuffle_v2/evaluate.py'),
        (B, 'lc_rec/beauty_history_attention/attention.py'),
        (B, 'lc_rec/instruments_history_attention/train.py'),
        (ED, 'lc_rec/beauty_llama_ed/model.py'),
        (ED, 'lc_rec/beauty_llama_ed/generate.py'),
    ]
    for rev, name in code:
        ast.parse(git_blob(repo, rev, name), filename=name)
    result = {'letter_instruments': inst, 'letter_beauty': beauty, 'grid_g3_on_letter_beauty': g3,
              'ast_parsed': [f'{rev}:{name}' for rev, name in code]}
    if args.a0_projection:
        result['A0_saved_candidate_projection'] = a0_projection(repo, args.a0_projection, users, target)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
