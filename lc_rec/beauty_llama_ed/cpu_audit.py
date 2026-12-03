"""Replay all frozen Beauty rows and audit source/target packing on CPU."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import chain
import json
from pathlib import Path
import random
import re
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from accelerate.data_loader import BatchSamplerShard
from transformers import LlamaTokenizer

from lc_rec.beauty_history_attention import evaluate as old_eval
from lc_rec.beauty_history_attention.historical_replay import sampler_replay
from lc_rec.beauty_history_attention.identity import tokenizer_identity, verify_assets, verify_base_model
from lc_rec.beauty_history_attention.prediction_store import write_json
from lc_rec.shuffle_v2 import core, independent_beauty_review as reference
from .independent_metrics import DATA, REPLAY, ROOT


VENDOR = ROOT / 'letter/vendor/LETTER/LETTER-LC-Rec'
MODEL = Path('/data/bwwu/lc-rec/assets/llama-7b/4782ad278652c7c71b72204d462d6d01eaaf7549')
B_TRAINING = Path('/data/bwwu/lc-rec/beauty-history-attention-20261127'
                  '/formal-b-letter-beauty-final-20261127/training-r1')
CONFIG = ROOT / 'beauty_history_attention/config_causal.json'


def audited_user_assignment(replay, catalog_records, multiplicities, budget):
    selected = old_eval.preflight_rows(replay)
    collision = next(i for i, row in enumerate(catalog_records) if multiplicities[row[2]] > 1)
    selected = list(dict.fromkeys([*selected, collision]))
    reference.require(len(selected) <= budget <= old_eval.MAX_PREFLIGHT_USERS, 'Invalid preflight budget')
    needed = budget - len(selected)
    excluded = set(selected)
    other = sorted((i for i in range(len(replay)) if i not in excluded),
                   key=lambda i: (replay[i]['encoded_length'], i))
    return selected + [other[((2 * i + 1) * len(other)) // (2 * needed)] for i in range(needed)]


def render(rows, templates, template_bank, wrapper):
    result = []
    for row, template_idx in zip(rows, templates, strict=True):
        template = template_bank[template_idx]
        instruction = template['instruction'].format(inters=row['inters'])
        source = wrapper.format(instruction=instruction, response='')
        result.append({'input_ids': source, 'labels': source + row['item']})
    return result


def verify_source_target(raw_batch, sid_positions, pairs, item_parts, vocab, pack, tok, checksum, row_items):
    legacy_src = tok([pair['input_ids'] for pair in pairs], return_tensors='pt', padding='longest',
                     truncation=True, max_length=tok.model_max_length)
    packed = pack(raw_batch, sid_positions, bos=tok.bos_token_id, eos=tok.eos_token_id)
    mask = packed['source_mask'].bool()
    expected_targets = torch.tensor([[*(vocab[s] for s in item_parts[item]), tok.eos_token_id]
                                     for item in row_items], dtype=torch.long)
    expected_shift = torch.cat((torch.full_like(expected_targets[:, :1], tok.bos_token_id),
                                expected_targets[:, :-1]), dim=1)
    reference.require(torch.equal(packed['labels'], expected_targets) and
                      torch.equal(packed['decoder_ids'], expected_shift), 'Target response or shift drift')
    lengths = mask.sum(1)
    for i in range(len(pairs)):
        source = packed['source_ids'][i, mask[i]].tolist()
        leg_src = legacy_src['input_ids'][i, legacy_src['attention_mask'][i].bool()].tolist()
        valid_ids = raw_batch['input_ids'][i, raw_batch['attention_mask'][i].bool()].tolist()
        reference.require(source == leg_src and valid_ids == leg_src + expected_targets[i].tolist() and
                          len(source) < tok.model_max_length and source[0] == tok.bos_token_id,
                          ('Source/target boundary changed', i))
        checksum.update(reference.compact([source, expected_targets[i].tolist()]))
    return int(lengths.max())


def verify_legacy_batches(legacy, pairs, windows):
    for offset, event in windows:
        batch = legacy(pairs[offset:offset + 8])
        for word, field in (('label', 'labels'), ('input', 'input_ids')):
            digest = sha256(batch[field].numpy().tobytes()).hexdigest()
            reference.require(digest == event[f'{word}_sha256'] and list(batch[field].shape) == event['shape'],
                              ('Archived B batch tensor differs', event['epoch_index'], event['loader_yielded'], field))


def verify_full_training(data, seqs, catalog, templates, wrapper, legacy, tok, sid_positions, vocab, pack, b_training,
                         prior_checks):
    raw_rows = []
    ids = []
    for user, seq in seqs.items():
        for target_pos in range(1, len(seq) - 2):
            history = seq[max(0, target_pos - 20):target_pos]
            target = seq[target_pos]
            raw_rows.append({'inters': ', '.join(catalog[item] for item in history), 'item': catalog[target]})
            ids.append([user, target_pos, target, history])
    reference.require(raw_rows == data.train.inter_data, 'Training split, user order or prefix target differs from author')
    item_parts = {}
    for item, sid in catalog.items():
        item_parts[item] = re.findall(r'<[^<>]+>', sid)
        reference.require(len(item_parts[item]) == 4 and ''.join(item_parts[item]) == sid, 'Four-token catalog')
    count = len(raw_rows)
    generator = torch.Generator()
    prompt_rngs = [random.Random(42) for _ in range(2)]
    windows = {}
    log = b_training / 'events.rank0.jsonl'
    with log.open() as stream:
        for event in map(json.loads, stream):
            if event['event'] == 'batch':
                key = (event['epoch_index'] + 1, event['loader_yielded'] - 1)
                reference.require(key not in windows, ('Repeated epoch row in uninterrupted B', key))
                windows[key] = event
    reference.require(windows, 'Historical B comparison has no executed windows')
    checks = []
    optimizer_groups = sha256()
    pending = []
    updates = 0
    for epoch, current_batches in enumerate(data.replay(4), 1):
        prior = prior_checks.get(epoch)
        path = b_training / f'epoch{epoch}_rows.json'
        recorded, = reference.read(path)['ranks']
        ranks = sampler_replay(torch, BatchSamplerShard, count, generator, torch.utils.data)
        blocks = [iter(ranks[i]) for i in (0, 1)]
        rows = list(chain.from_iterable(chain.from_iterable(zip(
            zip(*[blocks[0]] * 8, strict=True), zip(*[blocks[1]] * 8, strict=True), strict=True))))
        reference.require(rows == recorded and len(set(rows)) == count and len(rows) % 16 == 0,
                          ('Serialized sampler drift', epoch))
        drawn = [prompt_rngs[(p // 8) % 2].randrange(len(templates)) for p in range(len(rows))]
        reference.require(rows == list(chain.from_iterable(batch for batch, _ in current_batches)) and
                          drawn == list(chain.from_iterable(templates for _, templates in current_batches)),
                          ('ED actual replay row order, repeat or template differs from B', epoch))
        identity = sha256()
        checksum = sha256()
        max_source = 0
        checked = []
        chunk = 128
        for start in range(0, len(rows), chunk):
            stop = min(len(rows), start + chunk)
            selected = rows[start:stop]
            selection = drawn[start:stop]
            actual_windows = [(p - start, windows[(epoch, p // 8)]) for p in range(start, stop, 8)
                              if (epoch, p // 8) in windows]
            if prior is None:
                pairs = render([raw_rows[i] for i in selected], selection, templates, wrapper)
                targets = [ids[i][2] for i in selected]
                max_source = max(max_source, verify_source_target(legacy(pairs), sid_positions, pairs, item_parts, vocab,
                                                                 pack, tok, checksum, targets))
                verify_legacy_batches(legacy, pairs, actual_windows)
                for offset, event in actual_windows:
                    sl = slice(offset, offset + 8)
                    reference.require(data.samples(selected[sl], selection[sl]) == pairs[sl],
                                      ('Actual train rendering differs from audited prompts', epoch, event['loader_yielded']))
                    expected = pack(legacy(pairs[sl]), sid_positions)
                    observed = data.train_batch(selected[sl], selection[sl])
                    reference.require(expected.keys() == observed.keys() and
                                      all(torch.equal(expected[key], observed[key]) for key in expected),
                                      ('Actual train collation differs', epoch, event['loader_yielded']))
            checked.extend(event['loader_yielded'] for _, event in actual_windows)
            for p, (i, template) in enumerate(zip(selected, selection, strict=True), start):
                payload = [i, template, (p // 8) % 2, *ids[i]]
                identity.update(reference.compact(payload))
                pending.append(payload)
                if len(pending) == 64:
                    optimizer_groups.update(reference.compact(pending))
                    pending = []
                    updates += 1
        reference.require(len(checked) == sum(k[0] == epoch for k in windows), ('B logged coverage', epoch))
        check = dict(epoch=epoch, archived_row_file=reference.file_identity(path), rows=len(rows),
                     repeats={str(i): n - 1 for i, n in Counter(rows).items() if n > 1},
                     presentations_sha256=identity.hexdigest(), tokenized_views_sha256=checksum.hexdigest(),
                     templates=dict(sorted(Counter(drawn).items())), archived_collation_batches=checked,
                     max_source_tokens=max_source, cumulative_updates=updates, pending_rows=len(pending))
        if prior is not None:
            for key in ('tokenized_views_sha256', 'max_source_tokens'):
                check[key] = prior[key]
            reference.require(json.loads(reference.compact(check)) == prior,
                              ('Prior completed epoch identity differs', epoch))
            check['tokenization_evidence'] = 'completed under the prior runner; order and identity recomputed here'
        checks.append(check)
        print(json.dumps({'stage': 'training_replay', **check}), flush=True)
    reference.require(not pending, 'Final optimizer group is incomplete')
    return raw_rows, item_parts, checks, optimizer_groups.hexdigest(), reference.file_identity(log)


def verify_full_validation(valid, seqs, catalog, item_parts, templates, wrapper, legacy, tok, sid_positions,
                           vocab, pack, prior):
    rows, template_ids, target_ids = [], [], []
    generator = np.random.RandomState(42)
    for seq in seqs.values():
        target, history = seq[-2], seq[max(0, len(seq) - 22):-2]
        for prompt in generator.choice(len(templates), 2, replace=False):
            rows.append({'item': catalog[target], 'inters': ', '.join(catalog[item] for item in history)})
            template_ids.append(int(prompt))
            target_ids.append(target)
    pairs = render(rows, template_ids, templates, wrapper)
    reference.require(pairs == valid.valid_text_data, 'Validation split, target or sampled templates differ from author')
    checksum = sha256()
    max_source = 0
    if prior is None:
        for begin in range(0, len(pairs), 128):
            piece = pairs[begin:begin + 128]
            max_source = max(max_source, verify_source_target(legacy(piece), sid_positions, piece, item_parts, vocab,
                               pack, tok, checksum, target_ids[begin:begin + 128]))
    remainder = len(pairs) % 8
    final_rows = list(range(len(pairs) // 8 * 8, len(pairs))) + list(range((8 - remainder) % 8))
    check = {'rows': len(pairs), 'validations_in_full_plan': 4, 'batch_size': 8, 'batches': (len(pairs) + 7) // 8,
             'templates': dict(sorted(Counter(template_ids).items())), 'tokenized_views_sha256': checksum.hexdigest(),
             'max_source_tokens': max_source, 'last_loss_rows': final_rows[-8:],
             'last_batch_gather_weight': remainder or 8, 'denominator': len(pairs), 'target_tokens_per_presented_row': 5}
    if prior is not None:
        for key in ('tokenized_views_sha256', 'max_source_tokens'):
            check[key] = prior[key]
        reference.require(json.loads(reference.compact(check)) == prior, 'Prior completed validation identity differs')
        check['tokenization_evidence'] = 'completed under the prior runner; order and weights recomputed here'
    return check


def verify_test(test, seqs, catalog, parts, vocab, tok, replay, records, config):
    totals = {mode: Counter() for mode in reference.MODES}
    trace_hash = {mode: sha256() for mode in reference.MODES}
    sid_vocab = set(vocab.values())
    lengths = Counter()
    for start in range(0, len(test), 128):
        pairs = [test[i] for i in range(start, min(len(test), start + 128))]
        encoded = tok([pair['input_ids'] for pair in pairs], padding=False, truncation=True,
                      max_length=tok.model_max_length)
        for row_idx, (pair, ids, mask) in enumerate(zip(pairs, encoded['input_ids'], encoded['attention_mask'], strict=True), start):
            user, target, sid = records[row_idx]
            seq = seqs[user]
            hist = seq[max(0, len(seq) - 21):-1]
            reference.require(test.inter_data[row_idx] == {'inters': ', '.join(catalog[item] for item in hist),
                                                           'item': catalog[seq[-1]]} and
                              target == seq[-1] and pair['labels'] == sid and replay[row_idx]['user_id'] == user,
                              ('Prompt0 interaction boundary', row_idx))
            groups = [[vocab[p] for p in parts[item]] for item in hist]
            _, conditions = old_eval.paired_inputs(ids, mask, groups, sid_vocab, replay[row_idx])
            reference.require(replay[row_idx]['conditions']['shuffle3a']['permutation_ids'] ==
                              replay[row_idx]['conditions']['shuffle3b']['permutation_ids'], ('Shuffle3 pairing', row_idx))
            for mode, (view, evidence) in conditions.items():
                totals[mode]['changed'] += evidence['input_changed']
                totals[mode]['identity'] += not evidence['input_changed']
                trace_hash[mode].update(reference.compact([row_idx, view, evidence['permutation_ids']]))
            lengths[len(ids)] += 1
    return {'users': len(test), 'source_length': dict(sorted(lengths.items())), 'replay_counts': totals,
            'source_and_permutation_sha256': {mode: trace_hash[mode].hexdigest() for mode in reference.MODES},
            'prompt': config['test_prompt']}


def read_prior(log_path, source_file):
    if log_path is None:
        return {}, None, None
    request = reference.read(log_path.parent / 'request.json')
    terminal = reference.read(log_path.parent / 'status.json')
    cleanup_observation = None
    if terminal['status'] == 'CLEANUP_UNCONFIRMED':
        from lc_rec.beauty_history_attention.formal import check_runner, runner
        check_runner()
        cleanup_observation = runner('query', log_path.parent)
        observation = cleanup_observation['workgroup_observation']
        reference.require(cleanup_observation['job_id'] == terminal['job_id'] and
                          cleanup_observation['status'] == terminal['status'] and
                          not any(cleanup_observation[key] for key in ('worker_alive', 'supervisor_alive',
                                                                       'workgroup_live')) and
                          observation['scan_complete'] and observation['verified_empty'] and
                          not observation['zombies'] and not observation['scan_errors'],
                          'Prior CPU audit still has unconfirmed process state')
    else:
        reference.require(terminal['status'] in ('TIMED_OUT', 'FAILED', 'SUCCEEDED') and
                          terminal['cleanup']['verified'] is True and terminal['worker_may_be_live'] is False,
                          'Prior CPU audit is not cleanly terminal')
    manifest = {Path(v['path']).name: v for v in request['inputs']}
    for name in ('data.py', 'cpu_audit.py'):
        recorded = manifest[name]
        reference.require(reference.file_identity(Path(recorded['path']))['sha256'] == recorded['sha256'],
                          f'Prior {name} identity changed')
        if name == 'data.py':
            reference.require(reference.file_identity(source_file)['sha256'] == recorded['sha256'],
                              'Current dataset execution differs from prior tokenization audit')
    checks = {}
    validation = None
    with log_path.open() as stream:
        for line in stream:
            if line.startswith('{"stage": "training_replay",'):
                record = json.loads(line)
                del record['stage']
                epoch = record['epoch']
                reference.require(epoch == len(checks) + 1 and len(record['tokenized_views_sha256']) == 64,
                                  'Prior CPU audit does not provide consecutive completed epochs')
                checks[epoch] = record
            elif line.startswith('{"stage": "validation_replay",'):
                reference.require(len(checks) == 4 and validation is None, 'Prior CPU validation is out of order')
                validation = json.loads(line)
                del validation['stage']
    reference.require(checks, 'Prior CPU audit has no completed training epochs')
    return checks, validation, {'prior_log': reference.file_identity(log_path), 'prior_source': manifest['cpu_audit.py'],
                                'prior_train_data_source': manifest['data.py'], 'complete_prior_epochs': list(checks),
                                'complete_prior_validation': validation is not None,
                                'post_terminal_runner_query': cleanup_observation}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, default=DATA)
    parser.add_argument('--source-root', type=Path, default=VENDOR)
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--replay-root', type=Path, default=REPLAY)
    parser.add_argument('--b-training', type=Path, default=B_TRAINING)
    parser.add_argument('--preflight-users', type=int, default=12)
    parser.add_argument('--completed-prior-log', type=Path)
    args = parser.parse_args()
    from .data import Data, pack
    sys.path.insert(0, str(args.source_root.resolve()))
    from collator import Collator
    from prompt import sft_prompt, all_prompt
    from utils import load_datasets, set_seed

    started = time.monotonic()
    prior_checks, prior_validation, prior_proof = read_prior(args.completed_prior_log, Path(__file__).with_name('data.py'))
    if torch.cuda.is_available():
        raise RuntimeError('CPU audit requires CUDA_VISIBLE_DEVICES empty')
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'argv.json', [sys.executable, *sys.argv])
    config = reference.read(CONFIG)
    cfg = SimpleNamespace(**config, data_path=str(args.data_root))
    ed_data = Data(dict(recipe=config, vendor=str(args.source_root.resolve()), model=str(args.model), data_root=str(args.data_root)))
    assets = verify_assets(args.data_root)
    model = verify_base_model(args.model)
    records, multiplicities, allowed, _ = reference.catalog(args.data_root / 'Beauty')
    token_sets = [set(slot) for slot in allowed]
    inter = reference.read(args.data_root / 'Beauty/Beauty.inter.json')
    seqs = {user: [str(item) for item in seq] for user, seq in inter.items()}
    catalog = {item: ''.join(sid) for item, sid in reference.read(args.data_root / 'Beauty/Beauty.index.json').items()}
    set_seed(cfg.seed)
    train, valid = load_datasets(cfg)
    train = train.datasets[0]
    tok = LlamaTokenizer.from_pretrained(args.model, model_max_length=cfg.model_max_length, padding_side='right', local_files_only=True)
    tok.pad_token_id = 0
    sid_tokens = train.get_new_tokens()
    tok.add_tokens(sid_tokens)
    asset_tokenizer = tokenizer_identity(tok, sid_tokens)
    old_tokenizer = LlamaTokenizer.from_pretrained(args.b_training, model_max_length=cfg.model_max_length,
                                                  padding_side='right', local_files_only=True)
    reference.require(tok.get_vocab() == old_tokenizer.get_vocab() and tok.bos_token_id == old_tokenizer.bos_token_id == 1 and
                      tok.eos_token_id == old_tokenizer.eos_token_id == 2 and old_tokenizer.pad_token_id == 0,
                      'Effective B tokenizer mismatch')
    vocab = tok.get_added_vocab()
    reference.require(vocab == {text: token for slot in allowed for token, text in slot.items()}, 'Independent frozen position vocab mismatch')
    legacy = Collator(cfg, tok)
    templates = all_prompt['seqrec']
    reference.require(len(templates) == 17 and all(t['response'] == '{item}' and t['instruction'].count('{inters}') == 1
                                                   and '{item}' not in t['instruction'] for t in templates),
                      'Author template count or target field leaks into history template')
    eval_config = reference.read(old_eval.beauty.CONFIG)
    _, replay, _ = old_eval.read_replay(args.replay_root, eval_config)
    selection = audited_user_assignment(replay, records, multiplicities, args.preflight_users)
    write_json(args.output / 'preflight_users.json', selection)
    write_json(args.output / 'preflight_user_identity.json', [
        dict(row_idx=i, source_length=replay[i]['encoded_length'], history_length=replay[i]['visible_history_length'],
             collision_group=multiplicities[records[i][2]],
             identity={mode: not row['input_changed'] for mode, row in replay[i]['conditions'].items()})
        for i in selection])
    print(json.dumps({'stage': 'preflight_users', 'assignment': selection}), flush=True)
    raw_rows, parts, checks, update_hash, archived_log = verify_full_training(
        ed_data, seqs, catalog, templates, sft_prompt, legacy, tok, token_sets, vocab, pack, args.b_training, prior_checks)
    validation = verify_full_validation(valid, seqs, catalog, parts, templates, sft_prompt, legacy, tok,
                                        token_sets, vocab, pack, prior_validation)
    print(json.dumps({'stage': 'validation_replay', **validation}), flush=True)
    reference.require(ed_data.valid.valid_text_data == valid.valid_text_data, "Actual ED validation data drift")
    testing = verify_test(ed_data.test, seqs, catalog, parts, vocab, tok, replay, records, config)
    write_json(args.output / 'summary.json', dict(status='PASS', asset_hashes=assets, model=model, tokenizer=asset_tokenizer,
               frozen_replay=old_eval.REPLAY_SHA, source_templates=len(templates), users=len(seqs),
               catalogs=len(catalog), unique_sids=len(multiplicities),
               collision_groups=dict(Counter(n for n in multiplicities.values() if n > 1)),
               training_rows=len(raw_rows), training=checks, optimizer_groups_sha256=update_hash,
               archived_B_training_log=archived_log, validation=validation, testing=testing,
               preflight_selection=reference.file_identity(args.output / 'preflight_users.json'), prior_proof=prior_proof,
               elapsed_seconds=time.monotonic() - started))
    print(json.dumps({'status': 'PASS', 'output': str(args.output)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
