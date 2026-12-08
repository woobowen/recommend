"""Generate and score Normal plus four frozen Shuffle V2 conditions."""
import argparse
import collections
import importlib.util
import json
import math
from pathlib import Path
import time

from common import AUTHOR, MODEL, event, runtime, seed_all, sha, write
from shuffle_v1_core import transform as verify_original
from shuffle_v2_core import MODES, PROTOCOL, SEED, transform

CONDITIONS = ('normal', *MODES)
METRICS = tuple(f'{metric}@{cutoff}' for metric in ('hit', 'ndcg') for cutoff in (5, 10, 20))


def load_metric_module():
    spec = importlib.util.spec_from_file_location('letter_metrics', AUTHOR / 'LETTER-LC-Rec/evaluate.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_test_model(torch, tokenizer, checkpoint, sid_ids, mode):
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import LlamaForCausalLM
    from attention import attach_history_attention

    base = LlamaForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16, device_map='balanced', max_memory={0: '8GiB', 1: '8GiB'},
        attn_implementation='eager', local_files_only=True,
    )
    if set(str(value) for value in base.hf_device_map.values()) != {'0', '1'}:
        raise RuntimeError(f'Expected both GPUs: {base.hf_device_map}')
    base.resize_token_embeddings(len(tokenizer))
    attach_history_attention(base, sid_ids, mode)
    model = PeftModel.from_pretrained(base, checkpoint, is_trainable=False)
    from peft import get_peft_model_state_dict

    saved = load_file(checkpoint / 'adapter_model.safetensors')
    restored = get_peft_model_state_dict(model)
    if saved.keys() != restored.keys():
        raise ValueError(f'Adapter key mismatch: {saved.keys() ^ restored.keys()}')
    for key, tensor in saved.items():
        actual = restored[key].detach().cpu()
        if actual.shape != tensor.shape or not torch.equal(actual, tensor.to(actual.dtype)):
            raise ValueError(f'Adapter reload mismatch: {key}')
    return model.eval(), base.get_input_embeddings().weight.device, len(saved)


def evaluate_condition(torch, model, device, tokenizer, dataset, users, sid_ids, mode,
                       args, trained, asset_files, metric_module):
    folder = args.out / mode
    folder.mkdir(parents=True, exist_ok=True)
    identity = {'mode': mode, 'attention_mode': args.mode, 'data': asset_files,
                'protocol': PROTOCOL, 'seed': SEED, 'beam': 20, 'prompt': 0,
                'test_users': len(users), 'preflight': args.preflight,
                'adapter_sha256': trained['best_adapter_sha256']}
    manifest = folder / 'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError(f'Existing results have a different identity: {manifest}')
    write(manifest, identity)
    all_codes = dataset.get_all_items()
    allowed = dataset.get_prefix_allowed_tokens_fn(tokenizer)
    totals = collections.Counter()
    done = 0

    def accumulate(record):
        nonlocal done
        if record['row'] != done or record['user_id'] != users[done]:
            raise ValueError(f'Unexpected stored result row {done}')
        totals.update(record['metrics'])
        totals['catalog_candidates'] += record['catalog_candidates']
        done += 1

    parts = sorted(folder.glob('part-*.json'))
    for part in parts:
        for record in json.loads(part.read_text()):
            accumulate(record)

    start = time.monotonic()
    resumed_at = done
    chunk = []
    part_number = len(parts)
    event(args.out, 'mode_started', condition=mode, done=done, users=len(users))
    for row in range(done, len(users)):
        uid = users[row]
        sample = dataset[row]
        original = tokenizer.encode(sample['input_ids'])
        groups = [tokenizer.convert_tokens_to_ids(dataset.indices[str(item)])
                  for item in dataset.inters[uid][:-1][-20:]]
        validity = [1] * len(original)
        if mode == 'normal':
            ids, audit = verify_original(original, validity, groups, sid_ids, 0, row)
        else:
            ids, audit = transform(original, validity, groups, sid_ids, mode, row)
        prompt = torch.tensor([ids], device=device)
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
            output = model.generate(
                input_ids=prompt, attention_mask=torch.ones_like(prompt), use_cache=True,
                prefix_allowed_tokens_fn=allowed, do_sample=False, num_beams=20,
                num_return_sequences=20, early_stopping=True, max_new_tokens=10,
                pad_token_id=0, eos_token_id=tokenizer.eos_token_id,
                output_scores=True, return_dict_in_generate=True,
            )
        scores = output.sequences_scores.float().cpu().tolist()
        decoded = tokenizer.batch_decode(output.sequences, skip_special_tokens=True)
        suffixes = output.sequences[:, len(ids):].cpu().tolist()
        if len(scores) != 20 or not all(math.isfinite(value) for value in scores):
            raise RuntimeError(f'Invalid Beam20 scores at user {uid}')
        slot_ids = [{tokenizer.convert_tokens_to_ids(code[i]) for code in dataset.indices.values()}
                    for i in range(4)] if row == resumed_at else slot_ids
        if any(len(suffix) < 5 or any(suffix[i] not in slot_ids[i] for i in range(4))
               or suffix[4] != tokenizer.eos_token_id for suffix in suffixes):
            raise RuntimeError(f'Invalid four-token generation at user {uid}')
        candidates = tokenizer.batch_decode(suffixes, skip_special_tokens=True)
        candidates = [s.strip().replace(' ', '') for s in candidates]
        hits = metric_module.get_topk_results(decoded, scores, [sample['labels']], 20, all_items=None)
        metrics = metric_module.get_metrics_results(hits, METRICS)
        record = {'row': row, 'user_id': uid, 'target': sample['labels'], 'metrics': metrics,
                  'candidates': candidates, 'candidate_token_ids': suffixes, 'scores': scores,
                  'catalog_candidates': sum(item in all_codes for item in candidates),
                  'original_input_sha256': audit['original_sha256'],
                  'input_sha256': audit['shuffled_sha256'],
                  'permutations': [group['permutation'] for group in audit['groups']]}
        chunk.append(record)
        accumulate(record)
        if len(chunk) == 100 or done == len(users):
            write(folder / f'part-{part_number:05d}.json', chunk)
            part_number += 1
            chunk = []
            event(args.out, 'test_progress', condition=mode, done=done, users=len(users),
                  seconds_per_user=(time.monotonic() - start) / max(1, done - resumed_at))
    result = {**identity, 'complete': done == len(users),
              'metrics': {key: totals[key] / done for key in METRICS},
              'catalog_candidate_fraction': totals['catalog_candidates'] / (20 * done)}
    write(folder / 'result.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['causal', 'bidirectional'], required=True)
    for name in ('data', 'training', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch = runtime()
    from data import SeqRecDataset
    from transformers import LlamaTokenizer

    seed_all()
    receipt = json.loads((args.data / 'Toys/provenance.json').read_text())
    for name, digest in receipt['files'].items():
        if sha(args.data / 'Toys' / name) != digest:
            raise ValueError(f'Toys changed: {name}')
    if args.preflight:
        trained = json.loads((args.training / 'capacity_result.json').read_text())['trainer_integration']
    else:
        trained = json.loads((args.training / 'training_result.json').read_text())
    if not trained['complete'] or trained['attention_mode'] != args.mode:
        raise ValueError('Training status or attention mode disagreement')
    checkpoint = Path(trained['best_checkpoint'])
    if sha(checkpoint / 'adapter_model.safetensors') != trained['best_adapter_sha256']:
        raise ValueError('Adapter digest changed')
    tokenizer = LlamaTokenizer.from_pretrained(checkpoint, local_files_only=True, padding_side='left')
    tokenizer.pad_token_id = 0
    cfg = argparse.Namespace(dataset='Toys', data_path=str(args.data), max_his_len=20,
                             his_sep=', ', index_file='.index.json', add_prefix=False,
                             only_train_response=True, sample_valid=False, valid_prompt_id=0)
    dataset = SeqRecDataset(cfg, mode='test', prompt_id=0)
    users = list(dataset.inters)
    if len(users) != receipt['users'] or len(dataset) != receipt['users']:
        raise ValueError('Evaluation user axis changed')
    if args.preflight:
        users = users[:4]
    sid_ids = set(tokenizer.convert_tokens_to_ids(dataset.get_new_tokens()))
    model, device, tensors = load_test_model(torch, tokenizer, checkpoint, sid_ids, args.mode)
    event(args.out, 'evaluation_started', users=len(users), reloaded_tensors=tensors)
    module = load_metric_module()
    results = {mode: evaluate_condition(torch, model, device, tokenizer, dataset, users, sid_ids,
                                        mode, args, trained, receipt['files'], module)
               for mode in CONDITIONS}
    result = {'complete': True, 'users_per_condition': len(users), 'attention_mode': args.mode,
              'results': results, 'peak_allocated_mib': [torch.cuda.max_memory_allocated(i)/2**20
                                                       for i in range(2)]}
    write(args.out / 'evaluation_result.json', result)
    event(args.out, 'evaluation_complete', users=len(users), peak_mib=result['peak_allocated_mib'])


if __name__ == '__main__':
    main()
