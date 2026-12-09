"""Recompute Experiment E capture progress and cross-check the saved training states."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
from zoneinfo import ZoneInfo

ET = ZoneInfo('America/New_York')
COUNTS = ('groups', 'hit', 'any', 'mixed', 'zero', 'one', 'invalid', 'duplicates')
LOSS = ('total_loss', 'actor', 'kl', 'gold', 'gradient_norm_preclip', 'max_abs_ratio_delta')
CONDS = ('Normal', 'S2', 'S3a', 'S3b', 'S4')
TEST_USERS = 24772
ERROR = re.compile(
    r'^\s*Traceback \(most recent call last\):|out of memory|CUDA error|FloatingPointError|'
    r'RuntimeError:|ValueError:|nonfinite|non-finite|Killed|Segmentation fault', re.I)


def record(path):
    return json.loads(path.read_bytes())


def records(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def time_et(stamp):
    return datetime.fromtimestamp(stamp, ET).isoformat(timespec='seconds')


def digest(obj):
    return hashlib.sha256(json.dumps(obj, separators=(',', ':')).encode()).hexdigest()


def distribution(interval):
    values = sorted(interval)
    return {'min': values[0], 'p10': values[math.ceil(len(values)*.1)-1],
            'median': statistics.median(values), 'p90': values[math.ceil(len(values)*.9)-1],
            'max': values[-1]}


def reward_summary(chunk):
    out = {key: sum(row[key] for row in chunk) for key in COUNTS}
    candidates = sum(row['groups']*row['candidates_per_group'] for row in chunk)
    groups = out['groups']
    out.update({'candidates': candidates, 'mixed_fraction': out['mixed']/groups,
                'all_zero_fraction': out['zero']/groups, 'hit_candidate_fraction': out['hit']/candidates,
                'invalid_candidate_fraction': out['invalid']/candidates,
                'duplicate_candidate_fraction': out['duplicates']/candidates})
    return out


def stage_windows(events, cutoff):
    stages = {}
    for e in events:
        kind = e['event']
        if kind == 'stage_started':
            assert e['label'] not in stages
            stages[e['label']] = {'start': e['unix'], 'end': None, 'code': None}
        if kind == 'stage_exited':
            item = stages[e['label']]
            item.update(end=e['unix'], code=e['code'])
    for item in stages.values():
        item['seconds_observed'] = (item['end'] or cutoff) - item['start']
    return stages


def inspect_training(capture, route, status, checkpoint_meta, cutoff):
    route_root = capture/'raw/output'/route
    updates = []
    stages = []
    schedule = None
    config = None
    diagnostics = 0
    live_pids = set()
    for file in sorted(route_root.glob('train*/updates.jsonl')):
        group = records(file)
        identity = record(file.parent/'identity.json')
        effective = record(file.parent/'effective.json')
        cfg = effective
        if schedule is None:
            schedule = identity['schedule']
            config = effective
        assert schedule == identity['schedule']
        assert effective == config
        assert len(schedule) == cfg['updates'] * cfg['batch'] == len(set(schedule))
        assert all(0 <= ix < identity['train_rows'] for ix in schedule)
        start = record(file.parent/'training_started.json')
        assert group[0]['step'] == start['completed']+1 and group[-1]['step'] <= start['end']
        assert all(row['pid'] == start['pid'] for row in group)
        assert start['schedule_sha256'] == digest(schedule)
        live_pids.update(row['pid'] for row in group)
        assert len(identity['trainable']) == (127 if route == 'grid' else 450)
        for row in group:
            step = row['step']
            assert row['training_row_indices'] == schedule[(step-1)*cfg['batch']:step*cfg['batch']]
            assert row['groups'] == cfg['batch'] and row['candidates_per_group'] == cfg['group']
            assert row['parameter_tensors_with_grad'] == len(identity['trainable'])
            assert row['optimizer_state_B'] == (105025020 if route == 'grid' else 2317223688)
            assert row['any'] + row['zero'] == row['groups'] and row['mixed'] + row['one'] == row['any']
            assert cfg['group']*row['one']+row['mixed'] <= row['hit'] <= (
                cfg['group']*row['one'] + (cfg['group']-1)*row['mixed'])
            assert all(math.isfinite(row[key]) for key in LOSS)
            assert row['learning_rate'] == cfg['lr'] * min(1., step/cfg['warmup'])
            assert math.isclose(row['total_loss'], row['actor']+cfg['beta']*row['kl']+
                                cfg['lambda_ntp']*row['gold'], abs_tol=1e-14, rel_tol=1e-12)
        source = file.parent/'candidates.jsonl'
        if source.exists():
            for row in records(source):
                if row['step'] > group[-1]['step']:
                    continue
                assert row['step'] >= group[0]['step']
                assert row['row'] == schedule[(row['step']-1)*cfg['batch']+row['slot']]
                assert len(row['candidates']) == cfg['group'] == len(row['reward']) == len(row['advantages'])
                hits = [int(candidate == row['target'] and valid)
                        for candidate,valid in zip(row['candidates'],row['valid'],strict=True)]
                assert hits == row['reward']
                assert all(math.isfinite(x) for x in row['advantages'])
                diagnostics += 1
        segment = {'stage': file.parent.name, 'pid': start['pid'], 'first': group[0]['step'],
                   'last': group[-1]['step'], 'target': start['end'], 'training_started': start,
                   'last_end_unix': group[-1]['end_unix'], 'per_update_seconds': distribution(
                       row['wall_sec'] for row in group), **reward_summary(group)}
        receipt_file = file.parent/'resumed.json'
        if receipt_file.is_file():
            receipt = record(receipt_file)
            boundary = segment['first'] - 1
            selection = record(route_root/f'selection-{boundary:06d}.json')
            prior = checkpoint_meta[boundary]
            assert prior['optimizer_state_entries'] == prior['parameter_tensors'] == 450
            assert prior['adam_steps'] == [boundary]
            assert prior['config_matches_effective'] and prior['asset_identity_matches_training']
            assert receipt['source'] == prior['path'] == selection['last']['checkpoint']
            assert receipt['consumed'] == prior['continuation']
            assert receipt['consumed']['schedule_sha256'] == digest(schedule)
            assert receipt['consumed']['windows_consumed'] == boundary*cfg['batch']
            assert receipt['completed'] == boundary
            assert selection['previous_best'] == prior['best'] and receipt['best'] == selection['best']
            assert receipt['next_row_indices'] == group[0]['training_row_indices']
            assert [receipt['optimizer_lr']] == prior['optimizer_lrs'] == [group[0]['learning_rate']]
            segment['resume'] = dict(receipt, source_committed_sha256=selection['last']['sha256'],
                                     observed_first_batch=group[0]['training_row_indices'],
                                     checkpoint_state_readback=prior)
        stages.append(segment)
        updates.extend(group)
    assert [row['step'] for row in updates] == list(range(1,len(updates)+1))
    assert all(a['end_unix'] < b['end_unix'] for a,b in zip(updates,updates[1:]))
    runtime_status = stages[-1]
    if status['phase'] == 'train':
        assert runtime_status['pid'] == status['pid']
        assert runtime_status['stage'] == Path(status['stage_path']).name
        assert 0 <= cutoff-runtime_status['last_end_unix'] < 2*runtime_status['per_update_seconds']['p90']
    bins = [updates[i:i+cfg['validate_every']] for i in range(0,len(updates),cfg['validate_every'])]
    return config, updates, {'trainable_tensors':len(identity['trainable']), 'pid_list': sorted(live_pids),
            'diagnostic_candidate_groups_checked': diagnostics, 'completed_steps':len(updates),
            'budget_steps':cfg['updates'], 'budget_windows':cfg['updates']*cfg['batch'],
            'schedule_sha256':digest(schedule), 'last':updates[-1], 'last_step_ET':time_et(updates[-1]['end_unix']),
            'per_update_seconds':distribution(r['wall_sec'] for r in updates),
            'sum_update_seconds':math.fsum(u['wall_sec'] for u in updates),
            'loss_ranges': {key:distribution(row[key] for row in updates) for key in LOSS},
            'torch_peak_allocated_B':max(row['cuda_peak_allocated_B'] for row in updates),
            'torch_peak_reserved_B':max(row['cuda_peak_reserved_B'] for row in updates),
            'batches': [{'first':block[0]['step'],'last':block[-1]['step'],**reward_summary(block)}
                        for block in bins], 'segments':stages, **reward_summary(updates)}


def validation_summaries(capture, route, config, status):
    root = capture/'raw/output'/route
    axis = config['validation_axis']
    validate = []
    paths = sorted(root.glob('train/validation-*/metrics.json' if route == 'grid'
                             else 'validation-*/summary.json'))
    for path in paths:
        step = int(path.parent.name.split('-')[-1])
        normal = record(path)['Normal']
        assert normal['users'] == config['validation_rows']
        outcome = {'step':step, 'metrics':normal}
        if route == 'llama':
            evaluation = record(path.parent/'effective.json')
            verify = record(path.parent/'effective_eval.json')
            assert evaluation['checkpoint'] == record(root/f'selection-{step:06d}.json')['last']['checkpoint']
            assert evaluation['step'] == step and evaluation['conditions'] == ['Normal']
            assert evaluation['validation_axis_sha256'] == config['validation_axis_sha256']
            assert evaluation['split'] == 'validation' and evaluation['limit'] == len(axis)
            assert verify['dtype'] == 'bfloat16' and not verify['quantized']
            assert verify['num_beams'] == verify['num_return_sequences'] == 20
            predictions = records(capture/f'validation-projection/{step:06d}.jsonl')
            hits = 0
            for row, expected in zip(predictions,axis,strict=True):
                assert {key:row[key] for key in expected} == expected
                assert len(row['candidates']) == 20
                assert all(math.isfinite(c['sequence_score']) for c in row['candidates'])
                order = sorted(range(20),key=lambda i:row['candidates'][i]['sequence_score'],reverse=True)
                assert row['sorted_generation_order'] == order
                relevance = [int(row['candidates'][i]['sid'] == row['target']) for i in order]
                assert relevance == row['relevance']
                hits += int(any(relevance[:5]))
            assert hits/len(axis) == normal['hit@5']
            outcome.update(recomputed_hit5_numerator=hits, target_rows=len(axis),
                           model_load_seconds=verify['load_seconds'])
        validate.append(outcome)
    assert [r['step'] for r in validate] == list(range(config['validate_every'],
               len(validate)*config['validate_every']+1,config['validate_every']))
    best = max(validate,key=lambda result:result['metrics'][config['select_metric']])
    assert status['best']['step'] == best['step']
    assert status['best']['score'] == best['metrics'][config['select_metric']]
    return validate


def resource_envelope(capture, results, statuses):
    spans = defaultdict(list)
    gpu_path = capture/'raw/output/gpu.jsonl'
    first = None
    last = None
    with gpu_path.open('rb') as f:
        for line in f:
            sample = json.loads(line)
            first = sample['unix'] if first is None else first
            last = sample['unix']
            devices = {dev['uuid']:dev for dev in sample['devices']}
            for key, pid in sample['running'].items():
                uuid = statuses[key]['device']
                device = devices[uuid]
                observed = [int(a['used_memory']) for a in sample['apps']
                            if a['gpu_uuid'] == uuid and int(a['pid']) == pid]
                if not observed:
                    continue
                assert len(observed) == 1
                for stage, span in results[key]['stage_windows'].items():
                    if span['start'] <= sample['unix'] < (span['end'] or float('inf')):
                        spans[(key,stage)].append((observed[0], int(device['memory.used']),
                                                   int(device['memory.free']), int(device['utilization.gpu'])))
                        break
    for (route,label), counters in spans.items():
        app, used, free, utilization = zip(*counters,strict=True)
        results[route]['stage_windows'][label]['nvml'] = {
            'first_log_sample_ET':time_et(first),'last_log_sample_ET':time_et(last), 'samples':len(counters),
            'pid_MiB_peak':max(app),'device_MiB_used_peak':max(used),'device_MiB_free_min':min(free),
            'utilization_percent_median':statistics.median(utilization)}
    return {'first':time_et(first),'last':time_et(last)}


def pilot_spans(root):
    receipts = {}
    for path in sorted(root.glob('*.json')):
        pilot = record(path)
        assert tuple(pilot) == CONDS
        assert all(metrics['users'] == 4 and metrics['seconds'] > 0 for metrics in pilot.values())
        secs = {k:v['seconds'] for k,v in pilot.items()}
        receipts[path.stem] = dict(seconds_by_condition=secs, users_per_condition=4,
                                   seconds_per_user=math.fsum(secs.values())/20)
    assert len(receipts) == 3
    return receipts


def estimate(results, cutoff, pilot_root):
    run = results['llama']
    tr = run['training']
    sample = tr['segments'][-1]['per_update_seconds']
    steps = tr['budget_steps']-tr['completed_steps']
    stages = run['stage_windows']
    train = [w for label,w in stages.items() if label.startswith('train-') and w['end']]
    segs = tr['segments']
    load = statistics.median(seg['training_started']['unix']-w['start']
                         for seg,w in zip(segs,train))
    save = statistics.median(w['end']-seg['last_end_unix'] for seg,w in zip(segs,train))
    pending_loads = math.ceil(steps/64)-1
    # The current partial step already accrued time since the last completed step.
    elapsed_step = cutoff-tr['last']['end_unix']
    overhead = load*pending_loads + save*(pending_loads+1)
    opt = [max(0,steps*sample[key]-elapsed_step)+overhead for key in ('p10','median','p90')]
    val = [w['seconds_observed'] for label,w in stages.items() if label.startswith('validation-') and w['end']]
    count = 6-len(val)
    remaining_val = [count*x for x in (min(val),statistics.median(val),max(val))]
    valid_proxy_s = statistics.median(v['metrics']['seconds']/v['metrics']['users'] for v in run['validation'])
    bf16_load = statistics.median(v['model_load_seconds'] for v in run['validation'])
    pilots = pilot_spans(pilot_root)
    per_user = [r['seconds_per_user'] for r in pilots.values()]
    rates = [valid_proxy_s, statistics.median(per_user), max(per_user)]
    test = [TEST_USERS*5*rate+bf16_load for rate in rates]
    handoff = 10*(count+pending_loads+1)
    ready = [cutoff+o+v+handoff for o,v in zip(opt,remaining_val)]
    total = [t+e for t,e in zip(ready,test)]
    return {'remaining_updates':steps, 'step_seconds_recent_p10_p50_p90':
            [sample[key] for key in ('p10','median','p90')], 'active_step_age_seconds':elapsed_step,
            'model_load_seconds_median':load,'save_and_exit_seconds_median':save,
            'int8_remaining_seconds_p10_p50_p90':opt,'validation_remaining_count':count,
            'validation_remaining_seconds_min_median_max':remaining_val,
            'validation_normal_proxy_seconds_per_user':valid_proxy_s,
            'bf16_test_pretest_seconds_per_user_estimates':per_user, 'test_pilot_receipts':pilots,
            'estimated_handoff_seconds':handoff, 'last_validation_and_train_done_ET':[time_et(t) for t in ready],
            'full_test_expected_users_per_condition':TEST_USERS,'bf16_load_seconds_median':bf16_load,
            'test_remaining_seconds_formal_normal_proxy_probe_ranges':test,
            'entire_llama_done_ET_scenarios':[time_et(t) for t in total],
            'notes':['P10/P50/P90 are timing scenarios using measured current-segment steps, not a confidence interval.',
                     'Current update time already elapsed was subtracted. Remaining workers include two fresh loads.',
                     'Test has not started. The optimistic proxy is the full-size formal Normal validation per-user throughput. '
                     'Central/slow use earlier five-condition four-users-per-condition probes, not formal test throughput.']}


def main(capture):
    manifest = record(capture/'capture-manifest.json')
    cutoff = manifest['cutoff']
    for member, entry in manifest['files'].items():
        raw = (capture/member).read_bytes()
        assert len(raw) == entry['sizes'] and hashlib.sha256(raw).hexdigest() == entry['sha256'],member
    raw = capture/'raw'
    states = record(raw/'status-at-cutoff.json')
    checkpoints = {c['step']:c for c in record(capture/'checkpoint-metadata.json')}
    results = {}
    for route in ('grid','llama'):
        status = states[route]
        config, updates, training = inspect_training(capture,route,status,checkpoints,cutoff)
        val = validation_summaries(capture,route,config,status)
        events = records(raw/f'output/{route}/events.jsonl')
        windows = stage_windows(events,cutoff)
        assert all(event['event'] not in {'route_failed','route_timed_out'} for event in events)
        assert not [k for k,w in windows.items() if w['code'] not in {0,None}]
        log_errors = [(str(path.relative_to(raw)),n,line) for path in (raw/f'output/{route}').glob('*.log')
                      for n,line in enumerate(path.read_text(errors='replace').splitlines(),1) if ERROR.search(line)]
        assert not log_errors,log_errors
        results[route] = {'status':status, 'training':training,'validation':val,
                          'stage_windows':windows,'log_errors':log_errors,'eval_results':{}}
        if route == 'grid':
            assert status['exit_code'] == 0 and len(val) == 6
            assert len(updates) == config['updates'] == 600
            r = record(raw/f'output/{route}/evaluation/effective.json')
            assert r['step'] == status['best']['step'] and r['checkpoint'] == status['best']['checkpoint']
            assert r['split'] == 'test' and r['limit'] is None and tuple(r['conditions']) == CONDS
            source = record(raw/f'output/{route}/evaluation/summary.json')
            assert tuple(source) == CONDS and {m['users'] for m in source.values()} == {22363}
            results[route]['eval_results'] = source
            update_by_step = {u['step']:u for u in updates}
            durations = [manifest['files'][f'raw/output/grid/train/validation-{v["step"]:06d}/metrics.json']
                         ['modification_unix']-update_by_step[v['step']]['end_unix'] for v in val]
            assert all(0<interval<20 for interval in durations)
            results[route]['validation_wall_seconds_est_from_mtime'] = durations
            results[route]['remaining_seconds'] = 0
        else:
            assert not (raw/f'output/{route}/evaluation/effective.json').exists()
            assert len(checkpoints) == len(val) == 3
            assert len({c['candidate_rng_sha256'] for c in checkpoints.values()}) == len(checkpoints)
            assert len({c['cuda_rng_sha256'] for c in checkpoints.values()}) == len(checkpoints)
            assert len({c['torch_cpu_rng_sha256'] for c in checkpoints.values()}) == 1
    gpu_log_range = resource_envelope(capture,results,states)
    output = {'query_ET':manifest['cutoff_ET'],'runner':states['runner']['status'],
              'resources':record(capture/'resources.json'),'gpu_log_range':gpu_log_range,
              'routes':results,'llama_remaining':estimate(results,cutoff,capture.parent/'test-throughput')}
    print(json.dumps(output,indent=2,ensure_ascii=False,allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    main(parser.parse_args().capture)
