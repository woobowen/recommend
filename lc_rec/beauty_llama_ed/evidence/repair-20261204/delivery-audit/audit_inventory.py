"""Independent CPU parameter inventory from saved actual 7B model metadata.

No model is loaded. The inspected JSON is the prior real preflight receipt;
the final frozen implementation must be checked for continued correspondence.
"""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path('/home/addaswsw/recommend-worktrees/shuffle-v2')
STAGE = Path('/home/addaswsw/recommend-support/beauty-llama-ed-20261203/review_staging')
INPUT = STAGE/'evidence/raw/runs/preflight-r3/training/attempt-2/effective.json'


def identity(path):
    return dict(path=str(path), bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


effective = json.loads(INPUT.read_text())
parameters = effective['model']['parameters']
count = lambda record: math.prod(record['shape'])
groups = {'cross': {}, 'lora': {}, 'embedding_head': {}, 'frozen_base': {}}
for name, record in parameters.items():
    if name.startswith('cross.'):
        group = 'cross'
    elif '.lora_' in name:
        group = 'lora'
    elif name in ('backbone.model.embed_tokens.weight', 'backbone.lm_head.weight'):
        group = 'embedding_head'
    else:
        group = 'frozen_base'
    groups[group][name] = count(record)

totals = {key: sum(values.values()) for key, values in groups.items()}
trainable = sum(count(p) for p in parameters.values() if p['trainable'])
total = sum(count(p) for p in parameters.values())
vocab = effective['binding']['tokenizer']['vocab_size']
assert vocab == 32965
assert totals['embedding_head'] == 2*vocab*4096
assert totals['lora'] == 32*8*(4*(4096+4096)+3*(4096+11008))
assert totals['cross'] == 4*(4*4096*512 + 4096) == 33570816
assert total == 6799880192 and trainable == 323608576
assert trainable == totals['cross'] + totals['lora'] + totals['embedding_head']
state_source = (ROOT/'lc_rec/beauty_llama_ed/state.py').read_text()
baseline_source = (ROOT/'lc_rec/beauty_history_attention/train.py').read_text()
baseline_config = json.loads((ROOT/'lc_rec/beauty_history_attention/config_causal.json').read_text())
assert "modules_to_save=['embed_tokens','lm_head']" in baseline_source
assert "('lora_' in n or 'modules_to_save.default' in n)" in baseline_source
assert baseline_config['lora_modules_to_save'] == 'embed_tokens,lm_head'
assert '"model.embed_tokens.weight", "lm_head.weight"' in state_source

report = dict(
    status='PASS_FOR_SAVED_7B_INVENTORY_AND_READ_SOURCE',
    historical_run_source_commit=effective['binding']['source_commit'],
    input=identity(INPUT),
    source=[identity(ROOT/p) for p in ('lc_rec/beauty_llama_ed/state.py',
                                      'lc_rec/beauty_history_attention/train.py',
                                      'lc_rec/beauty_history_attention/config_causal.json')],
    vocab=vocab, scalars=totals, total=total, trainable=trainable,
    tensors={key:len(values) for key,values in groups.items()},
    new_cross_by_layer={str(layer):sum(n for k,n in groups['cross'].items() if k.startswith(f'cross.{layer}.'))
                        for layer in (7,15,23,31)},
    beauty_comparison=dict(
        original_llama_vocab_32000_total=total-totals['lora']-totals['cross']-2*(vocab-32000)*4096,
        resized_base_total=total-totals['lora']-totals['cross'],
        baseline_active_logical_total=total-totals['cross'],
        baseline_trainable=trainable-totals['cross'],
        baseline_peft_python_physical_total_with_unused_original_embedding_head=total-totals['cross']+totals['embedding_head'],
        note='A-prime/B train entire active modules_to_save embedding and lm_head matrices; PEFT also retains frozen unused original_module copies. ED directly owns the active matrices and removes these unused physical copies. Count active logical capacity and physical allocation separately.'),
    bytes=dict(fp32_trainable=4*trainable, fp32_gradients=4*trainable,
               adamw_moments=8*trainable, fp32_trainable_gradients_and_moments=16*trainable),
    limitations=['No current model load or pointer alias inspection performed in this script.',
                 'AdamW step scalars, allocator reserves, bnb metadata, activation/workspace memory excluded from formula.',
                 'Final run timing and peak memory must come from final path, not these historical records.'])
print(json.dumps(report, indent=2, ensure_ascii=False))
