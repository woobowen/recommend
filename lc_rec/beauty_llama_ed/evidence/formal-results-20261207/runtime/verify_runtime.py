"""Validate the captured training, selection, terminal handoff and budget evidence."""
import hashlib
import json
import math
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parent / 'raw'
OUTPUT = ROOT / 'output'
CHECKS = ROOT / 'checks'
STAGES = ('train', 'evaluation')
MODES = ('normal', 'shuffle2', 'shuffle3a', 'shuffle3b', 'shuffle4')
NY = ZoneInfo('America/New_York')


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def events(path):
    result = defaultdict(list)
    for line in path.read_text().splitlines():
        if line.startswith('{'):
            record = json.loads(line)
            result[record.get('event')].append(record)
    return result


def partition(name):
    if name.startswith('cross.'):
        return 'cross_attention'
    if '.lora_' in name:
        return 'shared_lora'
    if name == 'backbone.model.embed_tokens.weight':
        return 'full_embedding'
    if name == 'backbone.lm_head.weight':
        return 'full_lm_head'
    return 'base_frozen'


def stage_info(query, stage, plan):
    folder = ROOT / 'runner' / stage
    observed = query['observed_runners'][stage]
    assert observed == query['stages'][stage]['runner']
    assert observed['status'] == 'SUCCEEDED' and observed['exit_code'] == 0
    assert observed['cleanup_verified'] and not any(observed[k] for k in ('supervisor_alive', 'worker_alive', 'workgroup_live'))
    status, cleanup = (read(folder / name) for name in ('status.json', 'cleanup.json'))
    assert not status['worker_may_be_live'] and cleanup['verified'] and cleanup['reason'] == 'NORMAL_EXIT_CHECK'
    assert cleanup['initial_observation']['verified_empty'] and cleanup['last_observation']['verified_empty']
    job_id = observed['job_id']
    request = read(folder / 'request.json')
    assert request == read(OUTPUT / (job_id + '.json'))
    request_sha = hashlib.sha256(json.dumps(request, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()
    assert {request_sha, observed['request_sha256'], read(folder / 'accepted.json')['request_sha256'],
            read(folder / 'attempt.json')['request_sha256']} == {request_sha}
    assert all(observed[k] == status[k] for k in ('status', 'exit_code', 'received_at', 'started_at', 'ended_at', 'job_id'))
    assert request['capture_version'] == plan['commit']
    assert {'path': str(Path(request['cwd']) / 'SOURCE.sha256'),
            'sha256': plan['source_manifest_sha256']} in request['inputs']
    assert request['env']['CUDA_VISIBLE_DEVICES'] == plan['gpu'] and '--resume' not in request['argv']
    assert query['stages'][stage]['attempt'] == 1
    clock = {key: datetime.fromisoformat(observed[key]) for key in ('received_at', 'started_at', 'ended_at')}
    duration = (clock['ended_at'] - clock['started_at']).total_seconds()
    budget = json.loads(request['argv'][request['argv'].index('--budget') + 1])
    assert budget['timeout_seconds'] == request['timeout_seconds'] and duration < request['timeout_seconds']
    return dict(job_id=job_id, request_sha256=request_sha, wall_seconds=duration, request_budget=budget,
                **{key: instant.astimezone(NY).isoformat() for key, instant in clock.items()})


def main():
    query = read(CHECKS / 'query.json')
    plan = read(OUTPUT / 'chain/plan.json')
    limits = read(ROOT / 'frozen/formal_limits.json')
    effective = read(OUTPUT / 'training/attempt-1/effective.json')
    train = read(OUTPUT / 'training/complete.json')
    generation = read(CHECKS / 'generation-attempt-projection.json')
    attempt = generation['record']
    completion = read(OUTPUT / 'complete.json')
    checkpoint = read(CHECKS / 'checkpoint-and-completion.json')
    replay_log = (CHECKS / 'replay.stdout').read_text()
    replay = json.loads(replay_log[replay_log.index('\n{') + 1:])
    assert query['status'] == 'SUCCEEDED' and query['controller_exit_code'] == 0
    assert not query['controller_active'] and not query['stop_requested'] and query['active_stage'] is None
    assert checkpoint['source_check_stdout'].count(': OK\n') == 331
    assert sha(ROOT / 'frozen/SOURCE.sha256') == plan['source_manifest_sha256']
    assert sha(ROOT / 'frozen/config.json') == train['binding']['config_sha']
    assert train['binding'] == effective['binding']
    runners = {stage: stage_info(query, stage, plan) for stage in STAGES}
    assert not runners['train']['request_budget']['prior_attempts']
    previous, = runners['evaluation']['request_budget']['prior_attempts']
    assert previous['stage'] == 'train' and previous['attempt'] == 1 and previous['status'] == 'SUCCEEDED'
    assert previous['request_sha256'] == runners['train']['request_sha256']
    assert math.isclose(previous['wall_seconds'], runners['train']['wall_seconds'], rel_tol=1e-10)
    assert '--resume' not in effective['argv'] and '--bounded-interrupt' not in effective['argv']
    assert effective['effective_config']['recipe']['seed'] == 42
    assert effective['effective_config']['cross_seed'] == 314159
    assert effective['effective_config']['cross_width'] == 512
    assert effective['effective_config']['cross_layers'] == [7, 15, 23, 31]
    assert effective['dataset_rows'] == replay['dataset_rows'] == dict(train=131413, valid=44726, test=22363)
    assert replay['plan_sha256'] == train['binding']['plan_sha'] and replay['total_presentations'] == 525696
    assert replay['assets_match'] and replay['tokenizer_match']
    assert effective['model']['base'] == attempt['model']['base']
    assert effective['model']['quantized'] and not attempt['model']['quantized']
    assert effective['model']['parameters'].keys() == attempt['model']['parameters'].keys()
    groups = defaultdict(lambda: dict(tensors=0, parameters=0))
    parameter_map = effective['model']['parameters']
    for name, record in parameter_map.items():
        kind = partition(name)
        evaluation = attempt['model']['parameters'][name]
        assert record['shape'] == evaluation['shape'] and record['trainable'] == evaluation['trainable']
        assert record['trainable'] == (kind != 'base_frozen')
        assert not record['trainable'] or record['dtype'] == evaluation['dtype'] == 'torch.float32'
        groups[kind]['tensors'] += 1
        groups[kind]['parameters'] += math.prod(record['shape'])
    trainable = {name for name, p in parameter_map.items() if p['trainable']}
    optim = effective['optimizer']['groups']
    assert set(optim[0]).isdisjoint(optim[1]) and set(optim[0] + optim[1]) == trainable
    assert len(optim[0]) == 466 and len(optim[1]) == 4
    assert len(trainable) == len(attempt['strict_trainable_sha256']) == checkpoint['checkpoint']['strict_trainable_count'] == 470
    assert checkpoint['checkpoint']['strict_trainable_sha256_match'] and checkpoint['checkpoint']['sha256'] == train['selected_sha256']
    assert read(OUTPUT / 'generation/generation-runtime.json') == attempt['runtime']
    assert attempt['runtime']['num_beams'] == 20 and not attempt['runtime']['use_cache']
    assert attempt['runtime']['keep_cross_once_per_source'] and not attempt['runtime']['tf32']
    assert generation['timing_rows_per_condition'] == dict.fromkeys(MODES, 22363)
    eval_events = events(ROOT / 'runner/evaluation/work.log')
    assert [record['committed'] for record in eval_events['chunk']] == list(range(1, 700))
    assert all(record['prior'] == 0 for record in eval_events['chunk'])
    train_events = events(ROOT / 'runner/train/work.log')
    updates, batches = train_events['update'], train_events['microbatch']
    assert len(updates) == len(batches) == train['updates'] == 8214
    warmup = effective['scheduler']['warmup']
    for step, (update, batch) in enumerate(zip(updates, batches, strict=True), start=1):
        assert update['step'] == step and batch['cursor'] == 8 * step
        assert all(math.isfinite(value) for value in (update['grad_norm'], update['learning_rate'], batch['loss']))
        completed = step - 1
        rate = 0.0002 * (completed / warmup if completed < warmup else
                         0.5 * (1 + math.cos(math.pi * ((completed - warmup) / (8214 - warmup)))))
        assert update['learning_rate'] == rate
    assert batches[-1]['cursor'] * 8 == replay['total_presentations']
    assert not train_events['restored']
    selection, saves = train_events['selection'], train_events['checkpoint']
    assert len(selection) == len(saves) == len(train['evaluations']) == 4
    for epoch, (validation, selected, saved) in enumerate(zip(train['evaluations'], selection, saves, strict=True), 1):
        cursor = epoch * 16428
        assert validation == selected['validation'] and saved['cursor'] == cursor == validation['cursor']
        assert validation['epoch'] == epoch and validation['updates'] == cursor // 8
        assert validation['pending'] == saved['pending'] == cursor % 8
        assert validation['valid_rows'] == validation['raw_rows'] == 44726 and validation['batches'] == 5591
        assert validation['last_true_rows'] == 6 and validation['padded_rows'] == 2
        assert math.isfinite(validation['loss']) and validation['loss'] == validation['token_mean_times_genuine_rows'] / 44726
    best = min(train['evaluations'], key=lambda record: (record['loss'], record['epoch']))
    assert best == train['best'] and train['selected_file'] == f"selection-epoch-{best['epoch']}.pt"
    files = dict(train='training/complete.json', generation='generation/final/completion.json',
                 metrics='metrics/completion.json', comparison='comparison/completion.json')
    assert completion['job_id'] == runners['evaluation']['job_id'] and completion['status'] == 'COMPLETE'
    assert all(completion[k] == sha(OUTPUT / v) == checkpoint['receipt_sha256'][k] for k, v in files.items())
    phase_keys = dict(train='train_seconds', generate='generation_seconds',
                      independent_metrics='metrics_seconds', comparisons='comparison_seconds')
    phases = {}
    for phase, key in phase_keys.items():
        stage = 'train' if phase == 'train' else 'evaluation'
        record = read(OUTPUT / f'pipeline-{stage}-attempt-1/{phase}.json')
        assert record['job_id'] == runners[stage]['job_id'] and record['exit_code'] == 0
        assert record['limit'] == limits[key] and record['elapsed'] < record['limit']
        phases[phase] = dict(elapsed_seconds=record['elapsed'], limit_seconds=record['limit'],
                             unused_secs_before_rounding=record['limit'] - record['elapsed'])
    started, train_end, eval_start, eval_end = (datetime.fromisoformat(runners[stage][key]) for stage, key in (
        ('train', 'started_at'), ('train', 'ended_at'), ('evaluation', 'started_at'), ('evaluation', 'ended_at')))
    first_accepted = datetime.fromisoformat(runners['train']['received_at'])
    controller_end = datetime.fromisoformat(query['updated_at'])
    active = sum(record['wall_seconds'] for record in runners.values())
    chain_wall = (controller_end - first_accepted).total_seconds()
    assert active < limits['chain_seconds']
    loaded, = train_events['loaded']
    result = dict(verdict='PASS', runners=runners, phases=phases, active_runner_seconds=active,
                  chain_wall_seconds_train_received_to_controller_end=chain_wall,
                  chain_wall_seconds_train_started_to_controller_end=(controller_end - started).total_seconds(),
                  between_runners_seconds=(eval_start - train_end).total_seconds(),
                  terminal_validation_and_poll_seconds=(controller_end - eval_end).total_seconds(),
                  chain_completed_at_ny=controller_end.astimezone(NY).isoformat(),
                  chain_unused_seconds_before_rounding=limits['chain_seconds'] - active,
                  below_estimate_hours=75.7713 - chain_wall / 3600,
                  below_estimate_percent=(1 - chain_wall / 3600 / 75.7713) * 100,
                  parameter_groups=groups, unique_active_parameters=sum(p['parameters'] for p in groups.values()),
                  trainable_parameters=sum(math.prod(parameter_map[n]['shape']) for n in trainable),
                  load_seconds=loaded['seconds'],
                  total_validation_seconds=math.fsum(v['seconds'] for v in train['evaluations']),
                  save_selection_seconds=math.fsum(v['seconds'] for v in selection),
                  save_recovery_seconds=math.fsum(v['seconds'] for v in saves),
                  training_internal_seconds=train['seconds'],
                  final_update=updates[-1], final_boundary_microbatch=batches[-1], validations=train['evaluations'],
                  checkpoint=checkpoint['checkpoint'], train_allocator=train['memory'], generation_allocator=attempt['resource'])
    json.dump(result, sys.stdout, indent=2, allow_nan=False)
    print()


if __name__ == '__main__':
    main()
