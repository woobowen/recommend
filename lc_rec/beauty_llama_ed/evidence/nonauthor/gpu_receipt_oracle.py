"""Read actual bounded preflight receipts without loading models or claiming a formal run."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def load(path):
    return json.loads(path.read_bytes())


def events(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.startswith('{"event":')]


def reported(records, event):
    return [value for value in records if value['event'] == event]


def singleton(records, name):
    record, = reported(records, name)
    return record


def model_inventory(effective):
    named = effective['model']['parameters']
    trained = {n for n, p in named.items() if p['trainable']}
    groups = [n for group in effective['optimizer']['groups'] for n in group]
    assert len(set(groups)) == len(groups) and set(groups) == trained
    return {
        'unique_total_parameters': sum(math.prod(p['shape']) for p in named.values()),
        'trainable_parameters': sum(math.prod(named[n]['shape']) for n in trained),
        'trainable_tensors': len(trained),
        'cross_parameters': sum(math.prod(p['shape']) for n, p in named.items() if n.startswith('cross.')),
        'frozen_parameter_tensors': len(named) - len(trained),
    }


def snapshot_checks(request, effective, scope):
    cwd = Path(request['cwd'])
    by_path = {entry['path']: entry['sha256'] for entry in request['inputs']}
    hashed = {}
    for name in ('config.json', 'data.py', 'model.py', 'state.py', scope + '.py'):
        path = cwd / 'lc_rec/beauty_llama_ed' / name
        hashed[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        assert hashed[name] == by_path[str(path)], str(path)
    if effective:
        assert request['capture_version'] == effective['binding']['source_commit'] == cwd.name
        assert effective['binding']['config_sha'] == hashed['config.json']
        assert effective['dataset_rows'] == {'train': 131413, 'valid': 44726, 'test': 22363}
        assert effective['model']['quantized'] is True
    return hashed


def terminal(status, allowed):
    assert status['status'] in allowed and status['exit_code'] == 0
    assert status['cleanup']['verified'] is True and status['worker_may_be_live'] is False


def verify_first(root, job):
    request = load(job / 'request.json')
    effective = load(root / 'attempt-1/effective.json')
    probes = load(root / 'attempt-1/training-probes.json')
    measured = events(job / 'work.log')
    state = load(job / 'status.json')
    terminal(state, {'SUCCEEDED', 'WORKERS_TERMINATED'})
    hashed = snapshot_checks(request, effective, 'train')
    assert [r['step'] for r in reported(measured, 'update')] == [1, 2, 3]
    for row in reported(measured, 'update'):
        assert math.isfinite(row['grad_norm']) and row['grad_norm'] > 0
        assert all(math.isfinite(v) for v in row['critical_grad_norms'].values())
    first, _, third = reported(measured, 'update')
    assert first['learning_rate'] == 0 and third['learning_rate'] > 0
    assert all(v > 0 for v in third['critical_grad_norms'].values())
    cross = {name: value for name, value in first['critical_grad_norms'].items() if name.startswith('cross.')}
    assert all((norm > 0) == name.endswith('.output.weight') for name, norm in cross.items())
    assert all(probes['frozen_before'][n] == probes['frozen_after'][n] for n in probes['frozen_before'])
    assert set(probes['frozen_before']) == set(probes['frozen_after'])
    changed = {n for n, value in probes['trainable_before'].items() if value != probes['trainable_after'][n]}
    assert changed.issuperset(third['critical_grad_norms']), sorted(set(third['critical_grad_norms']) - changed)
    parity = probes['checkpoint_parity']
    assert abs(parity['loss_without'] - parity['loss_with']) <= 1e-6
    loss = singleton(measured, 'loss_audit')
    assert abs(loss['loss'] - loss['independent_loss']) < 4e-6
    for feed, target in zip(loss['decoder_ids'], loss['labels'], strict=True):
        assert feed == [1, *target[:-1]] and target[-1] == 2
    boundary = singleton(measured, 'intentional_stop_after_reference')
    assert (boundary['actual_cursor'], boundary['saved_cursor']) == (24, 20)
    cp = singleton(measured, 'checkpoint')
    assert cp['cursor'] == 20 and cp['pending'] == 4
    accumulator = [row['seconds'] for row in reported(measured, 'microbatch')]
    validation = singleton(measured, 'selection')['validation']
    assert (validation['valid_rows'], validation['batches'], validation['last_true_rows']) == (32, 4, 8)
    print(json.dumps(dict(stage='train1', status=state['status'], cleanup_verified=True,
                          source_commit=request['capture_version'], actual_files=hashed,
                          physical_device=request['env']['CUDA_VISIBLE_DEVICES'],
                          learning_rate_steps=[v['learning_rate'] for v in reported(measured, 'update')],
                          inventory=model_inventory(effective), changed_trainable_tensors=len(changed),
                          all_critical_trainables_updated=True,
                          first_cross_gradient_route=cross, third_gradients=third['critical_grad_norms'],
                          independent_loss_absolute_error=abs(loss['loss'] - loss['independent_loss']),
                          max_checkpoint_gradient_delta=max(v['max_abs'] for v in parity['gradients'].values()),
                          checkpoint_loss=parity['loss_with'], checkpoint_bytes=cp['bytes'],
                          saved_cursor=cp['cursor'], pending=cp['pending'],
                          continued_control_cursor=boundary['actual_cursor'],
                          train_seconds_per_microbatch_mean=sum(accumulator) / len(accumulator),
                          validation=validation, memory=cp['memory']), allow_nan=False))
    return request, effective


def verify_resume(root, job, old, old_effective):
    request = load(job / 'request.json')
    effective = load(root / 'attempt-2/effective.json')
    hashed = snapshot_checks(request, effective, 'train')
    assert old['capture_version'] == request['capture_version']
    assert old_effective['binding'] == effective['binding']
    assert old_effective['optimizer'] == effective['optimizer']
    state = load(job / 'status.json')
    terminal(state, {'SUCCEEDED'})
    logs = events(job / 'work.log')
    restored = singleton(logs, 'restored')
    assert (restored['cursor'], restored['pending_microbatches'], restored['pending_tensors']) == (20, 4, 470)
    verdicts = reported(logs, 'resume_reference_verified')
    verdict = verdicts[0] if verdicts else singleton(logs, 'resume_reference_exact')
    assert verdict['records'] == 4
    prefix = [{k: v for k, v in row.items() if k not in ('event', 'utc', 'seconds')}
              for row in reported(logs, 'microbatch')[:4]]
    records = load(root / 'resume-reference.json')
    for previous, resumed in zip(records, prefix, strict=True):
        assert all(previous[k] == resumed[k] for k in ('cursor', 'loss', 'rows', 'templates'))
        left, right = previous['parameters_or_pending'], resumed['parameters_or_pending']
        assert left.keys() == right.keys()
        unequal = {n for n in left if left[n] != right[n]}
        residuals = {name.split(':', 1)[1]: value
                     for name, value in verdict.get('max_abs_tensor_residuals', {}).items()
                     if name.split(':', 1)[0] == str(previous['cursor'])}
        assert unequal == residuals.keys()
        assert all(n.startswith('cross.') and n.endswith(('.query.weight', '.norm.weight'))
                   for n in unequal)
        assert all(math.isfinite(value) for value in residuals.values())
    assert [row['step'] for row in reported(logs, 'update')] == [3, 4, 5]
    complete = load(root / 'complete.json')
    assert complete['binding'] == effective['binding'] and complete['scope'] == 'preflight'
    assert complete['updates'] == 5 and len(complete['evaluations']) == 2
    assert complete['best'] == min(complete['evaluations'], key=lambda r: (r['loss'], r['epoch']))
    assert [(v['cursor'], v['updates'], v['pending'], v['valid_rows'], v['batches'])
            for v in complete['evaluations']] == [(20, 2, 4, 32, 4), (40, 5, 0, 32, 4)]
    print(json.dumps(dict(stage='train2', status=state['status'], cleanup_verified=True,
                          source_commit=request['capture_version'], actual_files=hashed,
                          restore=restored, reference_microbatches=len(prefix), resume_verdict=verdict,
                          validation_losses=[v['loss'] for v in complete['evaluations']],
                          selected_file=complete['selected_file'], selected_sha256=complete['selected_sha256'],
                          completed_steps=complete['updates'], resource=complete['memory']), allow_nan=False))


def verify_resume_mismatch(root, job, old, old_effective):
    request = load(job / 'request.json')
    effective = load(root / 'attempt-2/effective.json')
    hashed = snapshot_checks(request, effective, 'train')
    assert old['capture_version'] == request['capture_version']
    assert effective['binding'] == old_effective['binding']
    assert effective['optimizer'] == old_effective['optimizer']
    status = load(job / 'status.json')
    assert status['status'] == 'FAILED' and status['exit_code'] == 1
    assert status['cleanup']['verified'] is True and status['worker_may_be_live'] is False
    logs = events(job / 'work.log')
    restored = singleton(logs, 'restored')
    assert (restored['cursor'], restored['pending_microbatches'], restored['pending_tensors']) == (20, 4, 470)
    expected = load(root / 'resume-reference.json')
    actual = reported(logs, 'microbatch')
    differences = []
    for left, right in zip(expected, actual, strict=True):
        assert (left['cursor'], left['rows'], left['templates']) == (right['cursor'], right['rows'], right['templates'])
        assert left['loss'] == right['loss']
        names = [n for n, before in left['parameters_or_pending'].items() if before != right['parameters_or_pending'][n]]
        assert names and all(n.startswith('cross.') and n.endswith(('.norm.weight', '.query.weight')) for n in names)
        differences.append(dict(cursor=left['cursor'], loss=left['loss'], same_input=True, unequal_hashes=names))
    assert len(differences) == 4 and 'ValueError: resume diverged from continuous control' in (job / 'work.log').read_text()
    old_job = job.with_name(job.name.replace('train2', 'train1'))
    left, right = [next(r for r in reported(events(p / 'work.log'), 'update') if r['step'] == 3)
                   for p in (old_job, job)]
    assert left['grad_norm'] == right['grad_norm']
    differing_norms = {n: [v, right['critical_grad_norms'][n]] for n, v in left['critical_grad_norms'].items()
                       if v != right['critical_grad_norms'][n]}
    print(json.dumps(dict(stage='train2_failed_exact_trajectory', status=status['status'], cleanup_verified=True,
                          source_commit=request['capture_version'], actual_files=hashed, restore=restored,
                          same_total_gradient_norm=left['grad_norm'], differing_critical_norms=differing_norms,
                          differences=differences, issue='Hash difference has no numerical magnitude by itself'),
                     allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('job1', type=Path)
    parser.add_argument('job2', type=Path, nargs='?')
    parser.add_argument('--expect-resume-mismatch', action='store_true')
    args = parser.parse_args()
    package = args.output / 'training'
    request, effective = verify_first(package, args.job1)
    if args.job2:
        review = verify_resume_mismatch if args.expect_resume_mismatch else verify_resume
        review(package, args.job2, request, effective)


if __name__ == '__main__':
    main()
