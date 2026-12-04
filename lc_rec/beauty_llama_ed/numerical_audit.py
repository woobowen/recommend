"""Fixed-prefix probability and native beam audit of the final inference path."""
import argparse
import json
from pathlib import Path
import time

import torch

from lc_rec.beauty_history_attention.evaluate import paired_inputs, read_replay
from lc_rec.beauty_history_attention.formal import REPLAY
from lc_rec.beauty_history_attention.identity import require, sha
from lc_rec.beauty_history_attention.prediction_store import atomically_write_json, read_json
from .data import Data
from .inference import StableInference
from .state import build, load_exact
from .train_config import CONFIG, config_at
from .tools.reference_native_fp32 import reference_full_fp32

POLICY = read_json(Path(__file__).with_name('numerical_policy.json'))

def errors(a, b):
    delta = (a.double()-b.double()).abs()
    return dict(max_abs=float(delta.max()), rms=float(delta.square().mean().sqrt()),
                relative_l2=float(delta.norm()/a.double().norm().clamp_min(1e-30)))

@torch.no_grad()
def compare_prefix(model, ids, mask, targets, *, reference=False):
    memory = model.encode(ids, mask)
    lanes = targets.shape[0]
    mem = memory.expand(lanes, -1, -1)
    masks = mask.expand(lanes, -1)
    decoder = torch.cat((torch.ones_like(targets[:, :1]), targets[:, :4]), 1)
    projected = {k: tuple(t.expand(lanes, -1, -1, -1).contiguous() for t in kv)
                 for k, kv in model.project_memory(memory).items()}
    full, _ = model.decode(decoder, mem, masks, projected=projected)
    repeat, _ = model.decode(decoder, mem, masks, projected=projected)
    require(torch.equal(full, repeat), 'same-shape repeated inference differs')
    past, parts = None, []
    for step in range(5):
        logits, past = model.decode(decoder[:, step:step+1], mem, masks, past=past,
                                    projected=projected, cache=True)
        require(all(k.shape[2] == step+1 and v.shape[2] == step+1 for k, v in past), 'cache length')
        parts.append(logits)
    cached = torch.cat(parts, 1)
    candidates = dict(cached=cached)
    pointers = {n: (p.data_ptr(), p.dtype) for n, p in model.base.named_parameters()}
    if reference:
        candidates['native_hf_fp32'] = reference_full_fp32(model.base, decoder, mem, masks)
        require(pointers == {n: (p.data_ptr(), p.dtype) for n, p in model.base.named_parameters()},
                'native reference did not restore original parameter storage')
    logp = full.double().log_softmax(-1)
    output = {}
    for name, other in candidates.items():
        otherp = other.double().log_softmax(-1)
        stats = dict(logits=errors(full, other), logprob=errors(logp, otherp),
                     chosen_logprob=errors(logp.gather(-1, targets[..., None]),
                                          otherp.gather(-1, targets[..., None])),
                     normalized_score=errors(logp.gather(-1, targets[..., None]).sum(1)/5,
                                             otherp.gather(-1, targets[..., None]).sum(1)/5))
        require(stats['logprob']['max_abs'] <= POLICY['absolute_logprob_budget'],
                f'fixed-prefix probability error exceeds frozen budget: {name} {stats}')
        output[name] = stats
    return dict(status='PASS', comparison=output, source_length=int(mask.sum()),
                decoder_ids=decoder.cpu().tolist(), target_ids=targets.cpu().tolist(),
                per_token_full_logprob=logp.gather(-1, targets[..., None]).squeeze(-1).cpu().tolist(),
                per_token_cached_logprob=cached.double().log_softmax(-1).gather(-1, targets[..., None]).squeeze(-1).cpu().tolist())

@torch.no_grad()
def audit(model, data, output, cohort='heldout'):
    from .generate import beam, padded, visibility_probe
    from .tools.beam_same_logits import audit_beam
    output.mkdir(parents=True)
    _, rows, _ = read_replay(REPLAY, read_json(Path(data._evaluation_config)))
    users = POLICY[cohort+'_users']
    results = []
    tick = time.monotonic()
    for ordinal, idx in enumerate(users):
        frozen = rows[idx]
        user = frozen['user_id']
        history = data.test.inters[user]
        raw = data.tokenizer(data.test[idx]['input_ids'])['input_ids']
        groups = [[data.sid_ids[s] for s in data.index[str(item)]] for item in history[:-1][-20:]]
        _, inputs = paired_inputs(raw, [1]*len(raw), groups, set(data.sid_ids.values()), frozen)
        for mode, (source, _) in inputs.items():
            ids, mask = padded([source])
            # Fixed targets are catalog position-legal and independent of test hit metrics.
            targets = ids.new_tensor([[slot[(lane*17+step) % len(slot)] for step, slot in enumerate(data.positions)]+[2]
                                     for lane in range(20)])
            comparison = compare_prefix(model, ids, mask, targets, reference=True)
            if ordinal < 2:
                a, _ = beam(model, ids, mask, data.positions)
                b, _ = beam(model, ids, mask, data.positions, use_cache=False)
                require([[x[0] for x in group] for group in a] == [[x[0] for x in group] for group in b],
                        'free beam identities differ; pruning boundary analysis is required')
                score_error = max(abs(x[1]-y[1]) for x, y in zip(a[0], b[0], strict=True))
                require(score_error <= POLICY['absolute_logprob_budget'], 'free beam score error')
                comparison['free_beam'] = dict(all_ids_and_order_equal=True, max_score_error=score_error,
                                                cached=a, full_prefix=b)
                native = audit_beam(model, ids, mask, data.positions, output/f'native-{idx}-{mode}')
                comparison['native_beam'] = dict(status=native['status'], max_score_error=native['max_score_error'])
            comparison.update(user=idx, condition=mode)
            results.append(comparison)
            atomically_write_json(output/'partial.json', results)
    # Same batch size/mask/position negative controls remain separate from shape checks.
    sources = [data.tokenizer(data.test[i]['input_ids'])['input_ids'] for i in users[:2]]
    visibility = visibility_probe(model, sources, data)
    right_ids, right_mask = padded(sources)
    left_ids, left_mask = padded(sources, left=True)
    right, left = model.encode(right_ids, right_mask), model.encode(left_ids, left_mask)
    for i in range(2):
        require(torch.equal(right[i, right_mask[i]], left[i, left_mask[i]]), 'padding changes valid memory')
        one = model.encode(*padded([sources[i]]))
        require(torch.equal(one[0], right[i, right_mask[i]]), 'batch shape changes canonical memory')
    # Decoder shape checks keep prefix and memory values fixed. Left/right
    # memory padding changes only placement of masked columns, not valid data.
    targets = right_ids.new_tensor([[slot[(lane*17+step) % len(slot)] for step, slot in enumerate(data.positions)]
                                   for lane in range(20)])
    decoder = torch.cat((torch.ones_like(targets[:, :1]), targets), 1)
    def decode_memory(mem, valid):
        return model.decode(decoder, mem.expand(20,-1,-1), valid.expand(20,-1))[0]
    single_logits = [decode_memory(model.encode(*padded([sources[i]])), padded([sources[i]])[1]) for i in range(2)]
    mixed_mem = right.repeat_interleave(20,0)
    mixed_mask = right_mask.repeat_interleave(20,0)
    mixed_logits = model.decode(decoder.repeat(2,1),mixed_mem,mixed_mask)[0]
    shape_checks = []
    for i in range(2):
        basep = single_logits[i].double().log_softmax(-1)
        for kind, logits in (("mixed", mixed_logits[i*20:(i+1)*20]),
                             ("left",decode_memory(left[i:i+1],left_mask[i:i+1])),
                             ("right",decode_memory(right[i:i+1],right_mask[i:i+1]))):
            diff = errors(basep,logits.double().log_softmax(-1))
            require(diff['max_abs'] <= POLICY['absolute_logprob_budget'], 'decoder batch/padding probability error')
            shape_checks.append(dict(user=users[i], variant=kind, logprob=diff))
    summary = dict(status='PASS', cohort=cohort, users=users, conditions=POLICY['conditions'],
                   policy=POLICY, visibility=visibility, decoder_shapes=shape_checks, results=results, elapsed=time.monotonic()-tick,
                   peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
    atomically_write_json(output/'summary.json', summary)
    print(json.dumps({k:v for k,v in summary.items() if k != 'results'}), flush=True)
    return summary

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', type=Path, default=CONFIG)
    ap.add_argument('--training', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--cohort', choices=('calibration','heldout'), required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    config = config_at(args.config)
    data = Data(config)
    data._evaluation_config = config['evaluation_config']
    receipt = read_json(args.training/'complete.json')
    selected = args.training/receipt['selected_file']
    require(sha(selected) == receipt['selected_sha256'], 'numerical audit selection changed')
    base, _ = build(config, data.tokenizer, quantized=False)
    payload = torch.load(selected, map_location='cpu', weights_only=True)
    load_exact(base, payload['trainable'])
    del payload
    base.eval()
    audit(StableInference(base), data, args.output, args.cohort)

if __name__ == '__main__':
    main()
