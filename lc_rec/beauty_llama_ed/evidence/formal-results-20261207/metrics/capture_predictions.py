#!/usr/bin/env python3
"""Verify formal ED originals and emit a semantically lossless candidate projection."""
import argparse
from collections import Counter
from contextlib import ExitStack
import csv
from functools import lru_cache
import gzip
import hashlib
from itertools import permutations
import json
import math
from pathlib import Path
import shutil

MODES = ('normal', 'shuffle2', 'shuffle3a', 'shuffle3b', 'shuffle4')
ACTIVE = ((), (2, 3), (0, 1, 2), (1, 2, 3), (0, 1, 2, 3))
PROTOCOL = 'GRID-LETTER-SHUFFLE-V2'
USERS = 22363
BEAMS = 20
COMMIT = '00693c7b793a5f2e6528159efe1617155bc36e50'
FROZEN_AXIS = '7430079e2b917dfa5e4bb8ead2702fb6c622fb48ffb684dd2889780f9480af7f'
FROZEN_DATA = {
    'Beauty.index.json': 'be3fb890e59b5443824cdebc560ef349191b97f20d3aecad4727de2d6b212c82',
    'Beauty.inter.json': '8809584b8b78fa6561771c88911ed65bd716fc9926fca1e581e6a1ab578ccfd5',
    'Beauty.item.json': '74aeddf911548aadfcd1dab326c16678ed4ac74457e874da300d63a94bdb2330',
}
FROZEN_REPLAY = {
    'audit.json': 'f5802e83be477126eccde54a1945ffacd900c9f4a9fa30999ac0e2543569a57a',
    'inputs.jsonl': '2e69ea72e47eb978e3d7375c47aa62cd3d3588fa633bdf7b6d1cf7000adc23b2',
    'single-shard.json': '00f4d70d297611a822191e7f3fa4aba45d4d657a2207e6a67824eba4b73cf2cd',
}


def require(test, *where):
    if not test:
        raise ValueError(where)


def compact(data):
    return json.dumps(data, ensure_ascii=True, sort_keys=True, separators=(',', ':'), allow_nan=False)


def hashed(data):
    return hashlib.sha256(compact(data).encode()).hexdigest()


def file_identity(path):
    require(path.is_file() and not path.is_symlink(), path)
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1048576), b''):
            digest.update(block)
    return dict(bytes=path.stat().st_size, sha256=digest.hexdigest())


def read(path):
    return json.loads(path.read_bytes())


@lru_cache(maxsize=3)
def choices(size):
    return tuple(permutations(range(size)))


@lru_cache(maxsize=100)
def prefill_shapes(size):
    return hashed([1] * size), hashed(list(range(size)))


def draw(size, row, occurrence):
    count = len(choices(size))
    boundary = (1 << 256) - (1 << 256) % count
    rejected = 0
    while True:
        value = int(hashed([PROTOCOL, 42, size, row, occurrence, rejected]), 16)
        if value < boundary:
            return value % count
        rejected += 1


def source_for(normal, slots, mode_idx, permutation_ids):
    source = normal.copy()
    active = ACTIVE[mode_idx]
    for offset, selector in enumerate(permutation_ids):
        ordering = choices(len(active))[selector]
        group = slots[4 * offset:4 * offset + 4]
        for dest, src in zip(active, ordering, strict=True):
            source[group[dest]] = normal[group[active[src]]]
    return source


def vocabulary(index):
    symbols = sorted({symbol for sid in index.values() for symbol in sid})
    by_token = dict(enumerate(symbols, start=32000))
    by_symbol = {symbol: token for token, symbol in by_token.items()}
    allowed = tuple({by_symbol[sid[j]] for sid in index.values()} for j in range(4))
    return by_token, by_symbol, allowed


def expanded_row(projected, mode_idx, positions, by_token):
    row, user, item, target, normal, conditions = projected
    permutation_ids, candidates, order, seconds, overrides = conditions[mode_idx]
    mode = MODES[mode_idx]
    source = source_for(normal, positions, mode_idx, permutation_ids)
    mask_sha, position_sha = prefill_shapes(len(source))
    sid_slots = set(positions)
    history_sha = hashed([slot in sid_slots for slot in range(len(source))])
    source_sha = hashed(source)
    shuffle = dict(mode=mode, row_idx=row, original_sha256=hashed(normal),
                   attention_mask_sha256=mask_sha, cpu_manifest_sha256=FROZEN_REPLAY['inputs.jsonl'],
                   history_group_count=len(positions) // 4, history_sid_mask_sha256=history_sha,
                   permutation_ids=permutation_ids, input_changed=source != normal,
                   shuffled_sha256=source_sha,
                   actual_prefill=dict(input_sha256=source_sha, attention_mask_sha256=mask_sha,
                                       history_sid_mask_sha256=history_sha, position_ids_sha256=position_sha,
                                       cache_length=0, beam_expansion=BEAMS))
    if mode_idx:
        shuffle.update(protocol=PROTOCOL, identity_policy='allow_identity', seed=42,
                       active_positions=list(ACTIVE[mode_idx]))
    beam = []
    for b, (a, c, d, e, score) in enumerate(candidates):
        tokens = [a, c, d, e]
        symbols = [by_token[token] for token in tokens]
        raw = overrides.get(str(b), ' '.join(symbols))
        beam.append(dict(generation_order=b, generated_token_ids=tokens + [2], eos_position=4,
                         raw_decoded=raw, sequence_score=score, sid=''.join(symbols)))
    return dict(row_idx=row, user_id=user, target_item_id=item, target=target, prompt_id=0,
                input_token_ids=source, input_nonpadding_tokens=len(source), candidates=beam,
                sorted_generation_order=order,
                relevance=[int(beam[b]['sid'] == target) for b in order],
                generation_seconds=seconds, original_callback_verified_all_tokens=True,
                shuffle=shuffle)


def run(root, data, replay, output):
    generation = root / 'generation'
    final = generation / 'final'
    metrics = root / 'metrics'
    facts = dict(official_root=str(root), datasets={}, replay={}, publication={}, chunks=[])
    for asset_dir, hashes, label in ((data, FROZEN_DATA, 'datasets'), (replay, FROZEN_REPLAY, 'replay')):
        for name, expected in hashes.items():
            identity = file_identity(asset_dir / name)
            require(identity['sha256'] == expected, name, 'frozen identity')
            facts[label][name] = dict(path=str(asset_dir / name), **identity)
    index = read(data / 'Beauty.index.json')
    histories = read(data / 'Beauty.inter.json')
    by_token, by_symbol, allowed = vocabulary(index)
    sizes = Counter(tuple(symbols) for symbols in index.values())
    require(len(index) == 12101 and len(sizes) == 12088 and
            Counter(n for n in sizes.values() if n > 1) == {2: 9, 3: 2}, 'catalog')
    require(len(histories) == USERS and hashed(list(histories)) == FROZEN_AXIS, 'user axis')
    replay_file = replay / 'inputs.jsonl'
    replay_summary = read(replay / 'audit.json')
    require(replay_summary['status'] == 'PASS_CPU_V2_FULL' and replay_summary['user_axis_sha256'] == FROZEN_AXIS
            and replay_summary['token_ids'] == by_symbol, 'replay status or tokenizer')
    spec_path = generation / 'generation-spec.json'
    spec = read(spec_path)
    report = read(final / 'generation.json')
    runtime_path = generation / 'generation-runtime.json'
    runtime = read(runtime_path)
    receipt = read(final / 'completion.json')
    main_receipt = read(root / 'complete.json')
    training_path = root / 'training' / 'complete.json'
    training = read(training_path)
    require(spec['binding'] == report['prediction_binding'] and spec['assignment'] == list(range(USERS)) and
            spec['binding']['commit'] == main_receipt['source_commit'] == COMMIT and
            spec['binding']['scope'] == 'formal' and spec['binding']['selection'] == training['selected_sha256'] and
            spec['binding']['training'] == training['binding'] and report['assigned_users'] == USERS and
            report['assignment_sha256'] == hashed(spec['assignment']), 'formal generation/checkpoint binding')
    require(receipt['spec_sha256'] == file_identity(spec_path)['sha256'] and
            receipt['runtime_sha256'] == file_identity(runtime_path)['sha256'] and
            report['runtime'] == runtime and runtime['num_beams'] == BEAMS and
            runtime['forced_eos_at'] == 4 and runtime['production_source_batch'] == 1 and
            runtime['keep_cross_once_per_source'] and not runtime['use_cache'] and
            not runtime['do_sample'] and not runtime['tf32'], 'runtime binding')
    for key, path in (('train', training_path), ('generation', final / 'completion.json'),
                      ('metrics', metrics / 'completion.json'), ('comparison', root / 'comparison' / 'completion.json')):
        identity = file_identity(path)
        require(identity['sha256'] == main_receipt[key], 'chain output receipt', key)
        facts['publication'][key] = dict(path=str(path), **identity)
    expected_files = {'generation.json', *(f'{mode}/{name}' for mode in MODES
                                           for name in ('predictions.rank0.jsonl', 'rank0.json'))}
    require(set(receipt['files']) == expected_files, 'publish member scope')
    for mode in MODES:
        require(read(final / mode / 'rank0.json') == report | {'condition': mode}, mode, 'common selection')
    for name in ['generation.json', *(f'{mode}/rank0.json' for mode in MODES)]:
        require(file_identity(final / name) == receipt['files'][name], name, 'report identity')
    met_receipt = read(metrics / 'completion.json')
    for name, claim in met_receipt['files'].items():
        require(file_identity(metrics / name) == {k: claim[k] for k in ('bytes', 'sha256')}, name, 'metric identity')
    require(read(metrics / 'summary.json')['prediction_binding'] == spec['binding'], 'metric generation binding')
    attempts = sorted((generation / 'attempts').iterdir())
    require(len(attempts) == 1 and {p.name for p in attempts[0].iterdir()} == {'attempt.json'}, 'attempt history')
    attempt = read(attempts[0] / 'attempt.json')
    require(attempt['resumed_after_chunks'] == 0 and attempt['runtime'] == runtime, 'attempt runtime history')
    facts['attempt'] = dict(name=attempts[0].name, identity=file_identity(attempts[0] / 'attempt.json'),
                            resumed_after_chunks=attempt['resumed_after_chunks'], committed=attempt['committed'],
                            load_and_run_seconds=attempt['load_and_run_seconds'], resource=attempt['resource'],
                            strict_trainable_tensors=len(attempt['strict_trainable_sha256']))
    chunks = generation / 'chunks'
    step = spec['chunk_users']
    spans = [list(range(start, min(start + step, USERS))) for start in range(0, USERS, step)]
    require(step == 32 and sorted(p.name for p in chunks.iterdir()) == [f'{i:06d}' for i in range(len(spans))]
            and attempt['committed'] == len(spans) == len(report['timings']), 'committed chunks')
    summary = {mode: Counter() for mode in MODES}
    final_hash = {mode: hashlib.sha256() for mode in MODES}
    final_bytes = Counter()
    output.mkdir()
    with ExitStack() as stack:
        joined = {mode: stack.enter_context((final / mode / 'predictions.rank0.jsonl').open('rb')) for mode in MODES}
        fixed = stack.enter_context(replay_file.open('rb'))
        out = stack.enter_context(gzip.open(output / 'candidates.jsonl.gz', mode='wt', encoding='utf-8',
                                            newline='\n', compresslevel=5))
        for ordinal, assignment in enumerate(spans):
            folder = chunks / f'{ordinal:06d}'
            chunk_meta = folder / 'chunk.json'
            meta = read(chunk_meta)
            require(meta['schema'] == 1 and meta['ordinal'] == ordinal and meta['assignment'] == assignment
                    and meta['spec_sha256'] == receipt['spec_sha256'] and
                    {p.name for p in folder.iterdir()} == {'chunk.json', *(f'{mode}.jsonl' for mode in MODES)},
                    ordinal, 'chunk assignment or members')
            with ExitStack() as chunk_stack:
                streams = {mode: chunk_stack.enter_context((folder / (mode + '.jsonl')).open('rb')) for mode in MODES}
                digest = {mode: hashlib.sha256() for mode in MODES}
                nbytes = Counter()
                diagnostic = {mode: dict(seconds=0., identical_to_normal_rows=0) for mode in MODES}
                for idx in assignment:
                    frozen = json.loads(fixed.readline())
                    raws = {}
                    for mode in MODES:
                        line = streams[mode].readline()
                        require(line.endswith(b'\n') and line == joined[mode].readline(), idx, mode, 'chunk/merged bytes')
                        digest[mode].update(line)
                        final_hash[mode].update(line)
                        nbytes[mode] += len(line)
                        final_bytes[mode] += len(line)
                        raws[mode] = json.loads(line)
                    norm = raws['normal']
                    user = norm['user_id']
                    history = histories[user]
                    target_item = str(history[-1])
                    sid = ''.join(index[target_item])
                    normal = norm['input_token_ids']
                    require((idx, user, sid) == (frozen['row_idx'], frozen['user_id'], frozen['target']) and
                            len(normal) == frozen['encoded_length'], idx, 'frozen replay row')
                    sid_positions = [p for p, token in enumerate(normal) if token in by_token]
                    groups = [by_symbol[s] for item in history[:-1][-20:] for s in index[str(item)]]
                    require([normal[p] for p in sid_positions] == groups and
                            len(groups) == 4 * frozen['visible_history_length'], idx, 'canonical history/SID order')
                    projected = [idx, user, target_item, sid, normal, []]
                    for mi, (mode, row) in enumerate(raws.items()):
                        condition = frozen['conditions'][mode] if mi else dict(
                            permutation_ids=[], input_changed=False, input_sha256=frozen['original_sha256'])
                        perms = [draw(len(ACTIVE[mi]), idx, k) for k in range(len(groups)//4)] if mi else []
                        require(perms == condition['permutation_ids'], idx, mode, 'independent permutation IDs')
                        candidates = row['candidates']
                        compact_beams, overrides = [], {}
                        require(len(candidates) == BEAMS, idx, mode, 'candidate count')
                        for b, candidate in enumerate(candidates):
                            token_ids = candidate['generated_token_ids']
                            score = candidate['sequence_score']
                            require(len(token_ids) == 5 and token_ids[4] == 2 and type(score) is float
                                    and math.isfinite(score) and score <= 0. and
                                    all(token in slot for token, slot in zip(token_ids[:4], allowed, strict=True)),
                                    idx, mode, b, 'beam constraint')
                            decoded = [by_token[t] for t in token_ids[:4]]
                            raw_decoded = candidate['raw_decoded']
                            require(raw_decoded.strip().replace(' ', '') == ''.join(decoded),
                                    idx, mode, b, 'raw/SID agreement')
                            if raw_decoded != ' '.join(decoded):
                                overrides[str(b)] = raw_decoded
                            compact_beams.append([*token_ids[:4], score])
                        order = sorted(range(BEAMS), key=lambda b: (-compact_beams[b][-1], b))
                        seconds = row['generation_seconds']
                        require(type(seconds) is float and math.isfinite(seconds) and seconds >= 0.,
                                idx, mode, 'generation seconds')
                        projected[-1].append([perms, compact_beams, order, seconds, overrides])
                        restored = expanded_row(projected, mi, sid_positions, by_token)
                        require(restored == row and compact(restored) == compact(row), idx, mode, 'projection round-trip')
                        sh = row['shuffle']
                        require(sh['input_changed'] is condition['input_changed'] and
                                sh['shuffled_sha256'] == condition['input_sha256'] and
                                sh['attention_mask_sha256'] == frozen['attention_mask_sha256'], idx, mode, 'input replay')
                        same = not sh['input_changed'] and mi > 0
                        if same:
                            require(candidates == norm['candidates'] and order == norm['sorted_generation_order'],
                                    idx, mode, 'natural identity')
                        diagnostic[mode]['seconds'] += seconds
                        diagnostic[mode]['identical_to_normal_rows'] += int(same)
                        summary[mode].update(rows=1, candidates=BEAMS, identity_predictions=int(same),
                                             outside_catalog=sum(tuple(by_token[t] for t in b[:4]) not in sizes
                                                                 for b in compact_beams),
                                             collision_target=int(sizes[tuple(index[target_item])] > 1),
                                             collision_candidate=sum(sizes[tuple(by_token[t] for t in b[:4])] > 1
                                                                     for b in compact_beams),
                                             duplicate_sids=BEAMS - len({tuple(b[:4]) for b in compact_beams}),
                                             exact_score_tie_pairs=sum(compact_beams[a][-1] == compact_beams[b][-1]
                                                                       for a, b in zip(order, order[1:])))
                    out.write(compact(projected) + '\n')
                require(diagnostic == meta['totals'] == report['timings'][ordinal], ordinal, 'chunk timing/identity')
                for mode, stream in streams.items():
                    require(not stream.read(1) and
                            {'bytes': nbytes[mode], 'sha256': digest[mode].hexdigest()} == meta['files'][mode],
                            ordinal, mode, 'chunk content receipt')
                facts['chunks'].append(dict(meta, chunk_json=file_identity(chunk_meta)))
        require(not fixed.read(1), 'replay extra rows')
        for mode, stream in joined.items():
            require(not stream.read(1) and
                    {'bytes': final_bytes[mode], 'sha256': final_hash[mode].hexdigest()} ==
                    receipt['files'][f'{mode}/predictions.rank0.jsonl'], mode, 'final content receipt')
    facts.update(conditions=summary, verified_user_condition_rows=USERS*len(MODES),
                 verified_candidates=USERS*len(MODES)*BEAMS, original_candidate_bytes=sum(final_bytes.values()),
                 projected_identical_json_objects=True, chunks_committed=len(spans),
                 chunk_last_size=len(spans[-1]), user_axis_sha256=FROZEN_AXIS,
                 candidate_projection=file_identity(output / 'candidates.jsonl.gz'))
    (output / 'capture-receipt.json').write_text(json.dumps(facts, indent=2) + '\n')
    (output / 'official').mkdir()
    for p in [*metrics.iterdir(), spec_path, runtime_path, final / 'generation.json']:
        shutil.copyfile(p, output / 'official' / p.name)
    shutil.copyfile(final / 'completion.json', output / 'official' / 'generation-completion.json')
    shutil.copyfile(root / 'complete.json', output / 'official' / 'chain-complete.json')
    (output / 'frozen').mkdir()
    shutil.copyfile(data / 'Beauty.index.json', output / 'frozen' / 'Beauty.index.json')
    for name in ('audit.json', 'single-shard.json'):
        shutil.copyfile(replay / name, output / 'frozen' / name)
    with replay_file.open('rb') as original, gzip.open(output / 'frozen' / 'inputs.jsonl.gz', 'wb', compresslevel=5) as dest:
        shutil.copyfileobj(original, dest)
    with (output / 'frozen' / 'visible-history.csv').open('x', newline='') as dest:
        writer = csv.writer(dest)
        writer.writerow(['user_id', 'target_item_id', 'visible_item_ids'])
        for user, sequence in histories.items():
            writer.writerow([user, str(sequence[-1]), compact(list(map(str, sequence[:-1][-20:])))])
    print(json.dumps({k: v for k, v in facts.items() if k != 'chunks'}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'data', 'replay', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.root, args.data, args.replay, args.output)


if __name__ == '__main__':
    main()
