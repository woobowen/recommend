"""Audit every candidate row and independently replay the frozen Beauty metrics."""

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from lc_rec.beauty_history_attention.aprime_results import load_inputs, write_csv
from lc_rec.beauty_history_attention.prediction_store import PREDICTIONS, SPEC, verify_final, write_json
from lc_rec.shuffle_v2 import core, independent_beauty_review as reference


ROOT = Path(__file__).resolve().parents[1]
DATA = Path('/home/bwwu/grid-audits/sid-extensions-p0/transfers/letter-a0-beauty-author-8d0154e28de3')
REPLAY = Path('/data/bwwu/lc-rec/letter-shuffle-v2-beauty/cpu-replay-r3')
OFFICIAL = ROOT / 'letter/review/final_audit_20261113/external/official_cce.py'
FROZEN_EVALUATOR = Path('/data/bwwu/lc-rec/a0-beauty-20261115/production-closure-20261115/releases'
                        '/6e1b211d9c37f358c43b1540b40b17f6703150d2/lc_rec/a0_beauty/offline_metrics.py')
FROZEN_EVALUATOR_SHA = 'bac195ad9df3459a22aa97a34b58c5e5f0b062dfccbe3d48f747fed9e995321d'
OFFICIAL_SHA = '173c257a8711a885e8f6d5abcdb0ad2510ad4fab01c1700631b5ec261f50cd2d'


def load_source(path, expected, label):
    reference.require(reference.file_identity(path)['sha256'] == expected, f'{label} identity')
    spec = spec_from_file_location(label, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_input(row, row_idx, condition, record, replay):
    user, item, target = record
    ref = {'input_sha256': replay['original_sha256'], 'input_changed': False, 'permutation_ids': []}
    if condition != 'normal':
        ref = replay['conditions'][condition]
    ids = row['input_token_ids']
    trace = row['shuffle']
    where = (condition, row_idx)
    reference.require((row['row_idx'], row['user_id'], str(row['target_item_id']), row['target'], row['prompt_id'])
                      == (row_idx, user, item, target, 0), (where, 'Frozen Prompt0 and target'))
    reference.require(len(ids) == replay['encoded_length'] == row['input_nonpadding_tokens'] and
                      core.canonical_sha256(ids) == ref['input_sha256'] == trace['shuffled_sha256'],
                      (where, 'Effective source tokens differ from frozen replay'))
    reference.require(trace['mode'] == condition and trace['original_sha256'] == replay['original_sha256'] and
                      trace['input_changed'] is ref['input_changed'] and
                      trace['permutation_ids'] == ref['permutation_ids'], (where, 'Frozen permutation'))


def decode_candidates(row, allowed):
    candidates = row['candidates']
    reference.require(len(candidates) == reference.BEAMS, ('Beam count', row['row_idx']))
    sids, scores = [], []
    for ordinal, candidate in enumerate(candidates):
        ids = candidate['generated_token_ids']
        where = (row['row_idx'], row['shuffle']['mode'], ordinal)
        reference.require(candidate['generation_order'] == ordinal and len(ids) >= 5 and
                          candidate['eos_position'] == 4 and ids[4] == 2 and
                          all(token in (0, 2) for token in ids[5:]), (where, 'SID/EOS boundary'))
        reference.require(all(token in slot for token, slot in zip(ids[:4], allowed, strict=True)),
                          (where, 'Candidate violates frozen position vocabulary'))
        sid = ''.join(slot[token] for token, slot in zip(ids[:4], allowed, strict=True))
        decoded = candidate['raw_decoded'].rpartition('Response:')[-1].strip().replace(' ', '')
        reference.require(candidate['sid'] == sid == decoded and type(candidate['sequence_score']) in (int, float),
                          (where, 'Token/SID or score mismatch'))
        sids.append(sid)
        scores.append(candidate['sequence_score'])
    order, ranked = reference.rank_beams(sids, scores)
    reference.require(order == row['sorted_generation_order'] and
                      row['relevance'] == [int(sid == row['target']) for sid in ranked],
                      ('Stable score ranking/relevance', row['row_idx']))
    return ranked


def evaluate(predictions, output, data_root, replay_root, assignment_path=None, evaluator_path=FROZEN_EVALUATOR):
    started = time.monotonic()
    generation = verify_final(predictions)
    storage_verified = time.monotonic()
    spec = reference.read(predictions / SPEC)
    assignment = spec['assignment']
    records, multiplicities, allowed, assets, replay, _, replay_files, _ = load_inputs(data_root / 'Beauty', replay_root)
    reference.require(assignment and all(type(i) is int and 0 <= i < len(records) for i in assignment) and
                      len(assignment) == len(set(assignment)), 'Invalid assignment')
    reference.require(assignment_path is None or reference.read(assignment_path) == assignment,
                      'Prediction population differs from independently selected users')
    if len(assignment) != len(records):
        reference.require(assignment_path is not None, 'Bounded evaluation requires frozen assignment input')
    else:
        reference.require(assignment == list(range(len(records))), 'Formal evaluation user axis is not canonical')
    check_cce = load_source(OFFICIAL, OFFICIAL_SHA, 'letter_official_cce').compute_cce_metrics
    evaluator = load_source(evaluator_path, FROZEN_EVALUATOR_SHA, 'beauty_frozen_evaluator')
    fixed_assets_loaded = time.monotonic()
    comparisons = {mode: Counter() for mode in reference.MODES}
    matrices = np.empty((len(reference.MODES), len(assignment), len(reference.METRICS)), dtype=np.float64)
    first_ranks = np.zeros(matrices.shape[:2], dtype=np.int64)
    per_user = []
    maximum = 0.0
    with ExitStack() as stack:
        streams = [stack.enter_context((predictions / 'final' / mode / PREDICTIONS).open())
                   for mode in reference.MODES]
        for ordinal, (row_idx, lines) in enumerate(zip(assignment, zip(*streams, strict=True), strict=True)):
            normal = None
            for mi, (mode, line) in enumerate(zip(reference.MODES, lines, strict=True)):
                row = json.loads(line)
                record = records[row_idx]
                validate_input(row, row_idx, mode, record, replay[row_idx])
                ranked = decode_candidates(row, allowed)
                target = record[2]
                values, first = reference.row_metrics(ranked, target, multiplicities)
                frozen, frozen_first = evaluator.ranking(ranked, target)
                frozen.update(evaluator.cce(ranked, target, multiplicities))
                official = check_cce(ranked, target, multiplicities, list(reference.ITEM_CUTOFFS))
                official_max = max(abs(frozen[key] - score) for key, score in official.items())
                delta = reference.difference(values, [frozen[name] for name in reference.METRICS])
                maximum = max(maximum, delta, official_max)
                reference.require(first == frozen_first and maximum <= reference.TOLERANCE,
                                  ('Independent/project/author metric disagreement', mode, row_idx, maximum))
                candidates = row['candidates'], row['sorted_generation_order']
                if mode == 'normal':
                    normal = candidates
                elif not row['shuffle']['input_changed']:
                    reference.require(candidates == normal, ('Natural identity changed predictions', mode, row_idx))
                    comparisons[mode]['identity_with_equal_predictions'] += 1
                comparisons[mode]['catalog_collision_targets'] += multiplicities[target] > 1
                comparisons[mode]['catalog_collision_candidates'] += sum(multiplicities[sid] > 1 for sid in ranked)
                comparisons[mode]['outside_catalog_candidates'] += sum(sid not in multiplicities for sid in ranked)
                comparisons[mode]['duplicate_sid_candidates'] += len(ranked) - len(set(ranked))
                comparisons[mode]['nonidentity_rows'] += row['shuffle']['input_changed']
                matrices[mi, ordinal] = values
                first_ranks[mi, ordinal] = first
                per_user.append(dict(condition=mode, row_idx=row_idx, user_id=record[0],
                                     target_item_id=record[1], target_sid=target, first_target_rank=first,
                                     **dict(zip(reference.METRICS, values, strict=True))))
    scoring_finished = time.monotonic()
    output.parent.mkdir(parents=True, exist_ok=True)
    reference.require(not output.exists() and not output.is_symlink(), ('Output already exists', output))
    stage = Path(tempfile.mkdtemp(prefix=f'.{output.name}.', dir=output.parent))
    with (stage / 'per_user.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_user[0]))
        writer.writeheader()
        writer.writerows(per_user)
    axis = [records[i] for i in assignment]
    np.savez_compressed(stage / 'arrays.npz', condition=reference.MODES, metric=reference.METRICS,
                        row_idx=assignment, user_id=[row[0] for row in axis],
                        target_item_id=[row[1] for row in axis], target_sid=[row[2] for row in axis],
                        per_user_values=matrices, first_target_rank=first_ranks)
    write_csv(stage / 'metrics.csv', [dict(condition=mode, **dict(zip(reference.METRICS,
              reference.point_estimates(matrices[i]).tolist(), strict=True))) for i, mode in enumerate(reference.MODES)])
    result = dict(status='PASS', scope='formal' if len(assignment) == len(records) else 'bounded protocol only',
                  users_per_condition=len(assignment), conditions=list(reference.MODES), beams=reference.BEAMS,
                  candidates=len(assignment) * len(reference.MODES) * reference.BEAMS,
                  target_metrics=['SID Hit/NDCG/MRR', 'CCE item Recall/NDCG'], metric_count=len(reference.METRICS),
                  max_absolute_difference=maximum, comparison_tolerance=reference.TOLERANCE,
                  condition_diagnostics=comparisons, prediction_binding=generation['prediction_binding'],
                  inputs={'assets': assets, 'replay': replay_files, 'assignment': assignment_path and
                          reference.file_identity(assignment_path), 'author_cce': reference.file_identity(OFFICIAL),
                          'generation_completion': reference.file_identity(predictions / 'final' / 'completion.json'),
                          'metric_reference': reference.file_identity(Path(reference.__file__)),
                          'frozen_evaluator': reference.file_identity(evaluator_path)},
                  timings=dict(storage_integrity_seconds=storage_verified-started,
                               frozen_asset_load_seconds=fixed_assets_loaded-storage_verified,
                               raw_candidate_audit_and_metric_compute_seconds=scoring_finished-fixed_assets_loaded,
                               csv_npz_write_seconds=time.monotonic()-scoring_finished),
                  elapsed_seconds=time.monotonic() - started)
    write_json(stage / 'summary.json', result)
    write_json(stage / 'completion.json', {'files': {p.name: reference.file_identity(p) | {'path': p.name}
                                                    for p in stage.iterdir()}})
    reference.require(not output.exists() and not output.is_symlink(), ('Output already exists', output))
    stage.rename(output)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--assignment', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, default=DATA)
    parser.add_argument('--replay-root', type=Path, default=REPLAY)
    parser.add_argument('--frozen-evaluator', type=Path, default=FROZEN_EVALUATOR)
    args = parser.parse_args()
    result = evaluate(args.predictions, args.output, args.data_root, args.replay_root, args.assignment, args.frozen_evaluator)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
