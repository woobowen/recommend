"""Verify the immutable terminal run, all four row streams and all archived matched training batches."""
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from math import ceil, cos, isclose, isfinite, pi
from pathlib import Path
import sys

base = Path(sys.argv[1])
tree = base / 'data/bwwu/lc-rec'
root = tree / 'instruments-history-attention-20261201'
output = root / 'formal-b-letter-instruments-20261201'
training = output / 'training-r1'
historical = tree / 'a0-normal-20261111/formal_seed42/training'
job_name = 'letter-instruments-history-b-formal-20261201-r1'
job = base / 'home/bwwu/grid-audits/sid-extensions-p0/jobs' / job_name
gen = output / 'generation'
metrics = output / 'attempt-r1/metrics'
comparison = output / 'comparison'
conditions = ('normal', 'shuffle2', 'shuffle3a', 'shuffle3b', 'shuffle4')
commit = '6a80a381b867ccfc1faada494edb01af48bedbc2'
plan_sha = 'aa730d107b9c273d133cc06977f953ef3fb52950eb9b0e6477c66cbb8c2601ea'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        import hashlib
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical(value, *, sort=False):
    return sha256(json.dumps(value, separators=(',', ':'), ensure_ascii=False, sort_keys=sort).encode()).hexdigest()


def lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


request = read(job / 'request.json')
accepted = read(job / 'accepted.json')
status = read(job / 'status.json')
cleanup = read(job / 'cleanup.json')
complete = read(output / 'complete.json')
assert request['job_id'] == complete['job_id'] == status['job_id'] == job_name
assert canonical(request, sort=True) == accepted['request_sha256']
assert status['status'] == complete['status'] == 'SUCCEEDED' and status['exit_code'] == 0
assert cleanup['verified'] and cleanup['last_observation']['verified_empty']
assert request['capture_version'] == complete['run_commit'] == commit
plan_file = root / f'inputs/plan-{commit}.json'
plan = read(plan_file)
assert sha(plan_file) == complete['plan_sha256'] == plan_sha
for key, file in (('training_result_sha256', output / 'training-result.json'),
                  ('generation_completion_sha256', gen / 'final/completion.json'),
                  ('metrics_completion_sha256', metrics / 'completion.json'),
                  ('comparison_completion_sha256', comparison / 'completion.json')):
    assert sha(file) == complete[key], file
for folder in (gen / 'final', metrics, comparison):
    entries = read(folder / 'completion.json')['files']
    for name, identity in entries.items():
        artifact = folder / name
        assert artifact.stat().st_size == identity['bytes'] and sha(artifact) == identity['sha256'], artifact

rank = read(training / 'rank0.json')
state = read(training / 'trainer_state.json')
selection = read(training / 'best_selection.json')
train_result = read(output / 'training-result.json')
assert rank['status'] == 'TRAINING_COMPLETE' and rank['scope'] == 'FORMAL'
assert (rank['global_step'], rank['epoch'], rank['initial_global_step']) == (8240, 4, 0)
assert rank['run_commit'] == commit and rank['config_sha256'] == plan['config_sha256']
assert rank['formal_authorization']['plan_sha256'] == plan_sha
assert rank['mode'] == 'bidirectional' and rank['attention']['cuda_backend'] == 'EFFICIENT_ATTENTION only'
assert rank['initialization']['checkpoint_resume'] is None and not rank['initialization']['starts_from_old_adapter']
assert rank['initialization']['base_revision'] == plan['model_revision'] and rank['initialization']['seed'] == 42
assert rank['optimizer_membership_exact'] and len(rank['optimizer_parameter_names']) == 450
assert rank['optimizer_parameter_count'] == 289652736
assert rank['data']['train_rows'] == 131837 and rank['data']['valid_rows'] == rank['data']['author_valid_rows'] == 49544
assert not rank['data']['validation_subset_preflight_only']
assert {k: v['sha256'] for k, v in rank['data_identity'].items()} == plan['data_sha256']
events = lines(training / 'events.rank0.jsonl')
assert {e['attempt_job_id'] for e in events} == {job_name}
assert [e['step'] for e in events if e['event'] == 'epoch_end'] == plan['epoch_steps']
assert [e['step'] for e in events if e['event'] == 'checkpoint_complete'] == plan['epoch_steps']
opt = [e for e in events if e['event'] == 'optimizer_step']
assert [e['step'] for e in opt] == list(range(10, 8241, 10))
for e in opt:
    s = e['step']
    lr = .0002 * s / 83 if s < 83 else .0001 * (1 + cos(pi * (s - 83) / (8240 - 83)))
    assert isfinite(e['grad_norm']) and all(isclose(x, lr, rel_tol=1e-12, abs_tol=1e-16) for x in e['lr'])
assert all(isfinite(e['values']['loss']) for e in events if e['event'] == 'log' and 'loss' in e['values'])

eval_events = [e for e in events if e['event'] == 'log' and 'eval_loss' in e['values']]
validation = []
for event, logged, pair in zip(eval_events, [e for e in state['log_history'] if 'eval_loss' in e], train_result['validation_losses'], strict=True):
    step, value = pair
    assert (event['step'], event['values']['eval_loss']) == (logged['step'], logged['eval_loss']) == (step, value)
    receipt = read(training / 'checkpoint_receipts' / f'step-{step}-{job_name}.json')
    assert receipt['global_step'] == step and receipt['eval_loss'] == value and receipt['run_commit'] == commit
    assert receipt['manifest_sha256'] == sha256(receipt['manifest_json'].encode()).hexdigest()
    assert json.loads(receipt['manifest_json']) == receipt['manifest']
    if step >= 6180:
        assert sha(training / f'checkpoint-{step}/complete.json') == receipt['manifest_sha256']
    # Transformers 4.31 rounds runtime to four decimals and rates to three.
    stats = event['values']
    runtime = stats['eval_runtime']
    sample_rate, step_rate = stats['eval_samples_per_second'], stats['eval_steps_per_second']
    candidates = range(49535, 49553)
    possible = [n for n in candidates if
                abs(n / runtime - sample_rate) <= .0005 + .00005 * n / runtime**2 and
                abs(ceil(n / 8) / runtime - step_rate) <= .0005 + .00005 * ceil(n / 8) / runtime**2]
    assert 49544 in possible
    validation.append({'step': step, 'loss': value, 'runtime_s': runtime, 'runtime_x_samples_per_second': runtime * sample_rate,
                       'runtime_x_steps_per_second': runtime * step_rate, 'rate_compatible_counts': possible,
                       'actual_eval_dataset_records': rank['data']['valid_rows'],
                       'receipt_validation_records_metadata': receipt['validation_records']})
assert set.intersection(*(set(x['rate_compatible_counts']) for x in validation)) == {49544}
best = min(train_result['validation_losses'], key=lambda x: (x[1], x[0]))
assert best[0] == selection['loaded_best_checkpoint_step'] == 6180
assert best[1] == selection['value'] == rank['best_metric'] == state['best_metric']
assert selection['export_matches_selected_checkpoint_tensors']
assert selection['adapter_sha256'] == train_result['adapter_sha256']
assert [e['global_step'] for e in events if e['event'] == 'strict_ds_restored'] == [6180]
assert [e for e in events if e['event'] == 'selected_adapter_saved']

prior = read(root / 'preflight-cpu-audit-r0/audit-result/audit.json')['training']
overlap = []
epoch_proofs = []
indexed = {}
for epoch, review_epoch in enumerate(prior['epochs'], 1):
    doc = read(training / f'epoch{epoch}_rows.json')
    rows, = doc['ranks']
    counts = Counter(rows)
    assert len(rows) == 131840 and set(counts) == set(range(131837))
    assert sum(c - 1 for c in counts.values()) == 3
    batches = [rows[i:i + 8] for i in range(0, len(rows), 8)]
    hashes = [canonical([x for batch in batches[rank::2] for x in batch]) for rank in (0, 1)]
    assert hashes == review_epoch['rank_order_sha256']
    assert canonical(rows) == review_epoch['global_row_order_sha256'] == doc['audit']['global_row_order_sha256']
    assert canonical([rows[i:i + 64] for i in range(0, len(rows), 64)]) == review_epoch['global64_groups_sha256']
    epoch_proofs.append({'epoch': epoch, 'actual_rows': len(rows), 'distinct_rows': len(counts),
                         'repeated_tail_rows': 3, 'global_sha256': canonical(rows), 'rank_sha256': hashes})
for rank_id in (0, 1):
    history = lines(historical / f'events.rank{rank_id}.jsonl')
    for event in history:
        if event['event'] == 'batch':
            key = (event['step'] // 2060, rank_id, event['loader_yielded'])
            assert key not in indexed
            indexed[key] = event
for event in events:
    if event['event'] == 'batch':
        serial_index = event['loader_yielded'] - 1
        key = (event['epoch_index'], serial_index % 2, serial_index // 2 + 1)
        a = indexed.pop(key)
        assert event['step'] == a['step']
        assert all(event[name] == a[name] for name in ('input_sha256', 'label_sha256', 'shape'))
        assert len(event['history_tokens_per_row']) == 8 and all(n % 4 == 0 and 0 <= n <= 80 for n in event['history_tokens_per_row'])
        overlap.append({'epoch': key[0] + 1, 'rank': key[1], 'rank_batch': key[2],
                        'serial_batch': event['loader_yielded'], 'optimizer_step_before': event['step'],
                        'input_sha256': event['input_sha256'], 'label_sha256': event['label_sha256'],
                        'history_sid_mask_sha256_B': event['history_sid_mask_sha256']})
assert len(overlap) == 312 and not indexed

generation = read(gen / 'final/generation.json')
chunk_paths = sorted((gen / 'chunks').glob('*/chunk.json'))
assert len(chunk_paths) == generation['committed_chunks'] == 775
assert generation['backend'] == 'eager' and generation['assigned_users'] == 24772
assert generation['reused_chunks'] == 0 and generation['reused_users'] == 0
assert generation['strict_adapter_reload']['keys'] == 450 and generation['strict_adapter_reload']['elements'] == 289652736
assert generation['strict_adapter_reload']['no_missing_keys_tolerated']
assert generation['generation']['num_beams'] == generation['generation']['num_return_sequences'] == 20
assert generation['checkpoint_manifest_sha256'] == train_result['adapter_manifest_sha256']
assert generation["history_attention"]["checkpoint_source"]["complete_sha256"] == train_result["checkpoint_manifest_sha256"]
assert generation["adapter_files"]["adapter_model.bin"]["sha256"] == train_result["adapter_sha256"]
counts = {}
assigned = []
for ordinal, path in enumerate(chunk_paths):
    chunk = read(path)
    assert chunk['ordinal'] == ordinal and chunk['spec_sha256'] == read(gen / 'final/completion.json')['spec_sha256']
    assigned.extend(chunk['assignment'])
assert sorted(assigned) == list(range(24772))
for condition in conditions:
    final = read(gen / f'final/{condition}/rank0.json')
    assert final['completed_users'] == 24772 and final['backend'] == 'eager'
    assert final['checkpoint_manifest_sha256'] == train_result['adapter_manifest_sha256']
    assert final['adapter_files'] == generation['adapter_files']
    counts[condition] = {'users': final['completed_users'], 'identity_to_normal_rows': final['identical_to_normal_rows']}
start = datetime.fromisoformat(status['started_at'])
end = datetime.fromisoformat(status['ended_at'])
generation_start = datetime.fromisoformat(generation['utc_start'])
generation_end = datetime.fromisoformat(generation['finished_utc'])
data = {'job_id': job_name, 'request_sha256': accepted['request_sha256'], 'run_commit': commit, 'plan_sha256': plan_sha,
        'started_utc': start.isoformat(), 'ended_utc': end.isoformat(), 'runner_wall_s': (end-start).total_seconds(),
        'training_wall_s': rank['elapsed_seconds'], 'generation_wall_s': (generation_end-generation_start).total_seconds(),
        'checkpoint_save_s': [e['elapsed_seconds_checkpoint'] for e in events if e['event'] == 'checkpoint_complete'],
        'validation_receipt_discrepancy': 'Frozen shared Beauty receipt helper asserts and writes 44726, while actual Instruments evaluation used 49544 rows. The four runtime and rate rounding intervals jointly permit 49544 only. Original receipts preserved.',
        'validation': validation, 'best': selection, 'checkpoint_adapter': train_result['adapter_sha256'],
        'training_row_epochs': epoch_proofs, 'sample_presentations': sum(x['actual_rows'] for x in epoch_proofs),
        'all_archived_windows_matched': len(overlap), 'archived_window_details': overlap,
        'generation_counts': counts, 'chunks': len(chunk_paths),
        'training_peak_reserved_bytes': rank['peak_reserved_bytes'], 'generation_peak_reserved_bytes': generation['gpu_peak_reserved_bytes']}
print(json.dumps(data, indent=2, ensure_ascii=False))
