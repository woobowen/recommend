import argparse
import base64
import hashlib
import json
import math
import statistics
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


NY = ZoneInfo('America/New_York')
GPU = 'GPU-59cac3bd-3645-668b-79c8-839e0d878893'
JOB = 'letter-beauty-v2-ed-formal-20261204-formal-train-r1'
EXECUTION = '00693c7b793a5f2e6528159efe1617155bc36e50'


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def decode(item):
    raw = base64.b64decode(item['bytes_b64'], validate=True)
    require(len(raw) == item['size'] and hashlib.sha256(raw).hexdigest() == item['sha256'], item['path'])
    return raw


def events(raw):
    return [json.loads(line) for line in raw.splitlines() if line.startswith(b'{"event": ')]


def stats(values):
    return dict(n=len(values), mean=statistics.mean(values), median=statistics.median(values),
                minimum=min(values), maximum=max(values))


def summarize(args):
    matches = json.loads((args.source / 't0.capture.json').read_bytes())
    effective = json.loads(decode(matches['snapshots']['effective.json']))
    recipe = effective['effective_config']['recipe']
    accumulation = effective['accumulation']
    scheduler = effective['scheduler']
    per_epoch = effective['binding']['per_epoch']
    require(effective['binding']['scope'] == 'formal' and effective['binding']['source_commit'] == EXECUTION
            and '--resume' not in effective['argv'] and effective['cuda'] == GPU,
            'initialization is not formal, frozen, clean r1')
    require(effective['dataset_rows'] == {'train': 131413, 'valid': 44726, 'test': 22363} and
            effective['update_boundaries'] == [2053, 4107, 6160, 8214] and per_epoch == 16428 and
            scheduler == {'name': 'cosine', 'warmup': 83, 'total_steps': 8214} and accumulation == 8 and
            recipe['seed'] == 42 and effective['effective_config']['cross_seed'] == 314159,
            'effective execution plan drift')
    model = effective['model']
    parameters = model['parameters']
    groups = effective['optimizer']['groups']
    trainable = {name for name, value in parameters.items() if value['trainable']}
    require(model['quantized'] and recipe['bf16'] and not recipe['fp16'] and
            effective['optimizer']['name'] == 'AdamW' and [len(group) for group in groups] == [466, 4]
            and set(groups[0] + groups[1]) == trainable and len(trainable) == 470
            and all(parameters[name]['dtype'] == 'torch.float32' for name in trainable)
            and all(parameters[name]['shape'] == [32965, 4096] and name in trainable for name in
                    ('backbone.model.embed_tokens.weight', 'backbone.lm_head.weight')),
            'formal int8/BF16/FP32 and optimizer trainable registration mismatch')
    keep = {}
    earlier_logs = []
    points = []
    identities = None
    output = args.output
    output.mkdir(exist_ok=True, parents=True)
    objects = output / 'objects'
    objects.mkdir(exist_ok=True)
    raw_log_name = 'work-through-' + args.labels[-1] + '.log'
    for label in args.labels:
        capture = json.loads((args.source / f'{label}.capture.json').read_bytes())
        require(capture['label'] == label, 'wrong observation label')
        metadata = capture['snapshots']
        log = decode(metadata['work.log'])
        require(not earlier_logs or log.startswith(earlier_logs[-1]), 'work.log prefix drift')
        earlier_logs.append(log)
        for name, item in metadata.items():
            if item.get('missing'):
                continue
            raw = decode(item)
            del item['bytes_b64']
            if name == 'work.log':
                item['verified_prefix_of'] = raw_log_name
                continue
            digest = item['sha256']
            if digest not in keep:
                target = objects / name
                if target.exists() and target.read_bytes() != raw:
                    target = objects / (label + '-' + name)
                target.write_bytes(raw)
                keep[digest] = str(target.relative_to(output))
            item['local_member'] = keep[digest]
        query = json.loads(capture['query_stdout'])
        train = query['observed_runners']['train']
        require(query['controller_active'] and not query['stop_requested'] and query['status'] == 'RUNNING'
                and query['stages']['train']['attempt'] == 1 and train['job_id'] == JOB
                and query['stages']['evaluation']['status'] == 'WAITING'
                and all(train[key] for key in ('worker_alive', 'supervisor_alive', 'workgroup_live')),
                'unexpected controller/runner state')
        runner_request = json.loads((output / metadata['runner-request.json']['local_member']).read_bytes())
        controller_request = json.loads((output / metadata['controller-request.json']['local_member']).read_bytes())
        canonical = json.dumps(runner_request, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()
        require(runner_request == controller_request and train['request_sha256'] == hashlib.sha256(canonical).hexdigest(),
                'canonical runner request hash mismatch')
        accepted = json.loads((output / metadata['accepted.json']['local_member']).read_bytes())
        plan = json.loads((output / metadata['plan.json']['local_member']).read_bytes())
        require(accepted['request_sha256'] == train['request_sha256'] and
                plan['commit'] == EXECUTION and plan['gpu'] == GPU, 'plan or acceptance binding mismatch')
        process_identity = []
        for process in capture['processes']:
            require(not process.get('missing') and process['fds']['0'] == '/dev/null', 'process is not detached')
            fields = process['proc_stat'].rsplit(') ', 1)[1].split()
            require(fields[4] == '0', 'a formal process has a controlling terminal')
            process_identity.append((process['pid'], fields[3], fields[19]))
        require(len(process_identity) == 4 and len({entry[1] for entry in process_identity}) == 3,
                'controller, supervisor and worker group not independently identified')
        point_identity = (capture['boot_id'], process_identity, train['request_sha256'], metadata['work.log']['inode'])
        if identities is None:
            identities = point_identity
        else:
            require(point_identity == identities, 'job/process/log identity changed')
        update = [event for event in events(log) if event['event'] == 'update']
        micro = [event for event in events(log) if event['event'] == 'microbatch']
        require(update and len(update) == len(micro), 'missing matched train scalar at capture cutoff')
        for number, (step, row) in enumerate(zip(update, micro), start=1):
            require(step['step'] == number and row['cursor'] == number * accumulation, 'optimizer/cursor gap')
            before = number - 1
            if before < scheduler['warmup']:
                factor = before / scheduler['warmup']
            else:
                factor = (1 + math.cos(math.pi * (before - scheduler['warmup']) /
                                       (scheduler['total_steps'] - scheduler['warmup']))) / 2
            require(math.isclose(step['learning_rate'], recipe['learning_rate'] * factor, abs_tol=1e-13)
                    and math.isfinite(step['grad_norm']) and math.isfinite(row['loss']),
                    f'bad LR or nonfinite scalar at update {number}')
        last = update[-1]
        last_micro = micro[-1]
        device = next(line.strip().split(', ') for line in capture['gpu_csv'].splitlines() if GPU in line)
        running_gpu = [line for line in capture['bound_apps_csv'].splitlines() if line.startswith(GPU)]
        trainer = next(proc for proc in capture['processes'] if 'lc_rec.beauty_llama_ed.train' in proc['argv'])
        require(len(running_gpu) == 1 and running_gpu[0].split(', ')[1] == str(trainer['pid'])
                and trainer['environment']['CUDA_VISIBLE_DEVICES'] == GPU, 'bound GPU process mapping differs')
        disk = int(capture['disk_stdout'].splitlines()[1].split()[3])
        require(disk > 8589934592, 'output volume below runtime reserve')
        points.append(dict(label=label, cutoff_utc=capture['cutoff_started_at'],
                           updated_ny=datetime.fromtimestamp(last['utc'], NY).isoformat(),
                           step=last['step'], epoch=1 + (last_micro['cursor'] - 1) // per_epoch,
                           observed_cursor=last_micro['cursor'], sample_presentations_at_cursor=last_micro['cursor'] * 8,
                           loss=last_micro['loss'], grad_norm=last['grad_norm'], lr=last['learning_rate'],
                           gpu_index=int(device[0]), vram_used_mib=int(device[4].split()[0]),
                           vram_total_mib=int(device[5].split()[0]), utilization_percent=int(device[6].split()[0]),
                           output_disk_free_bytes=disk))
        dump(output / f'{label}.observation.json', capture)
    (output / raw_log_name).write_bytes(earlier_logs[-1])
    source_log = events(earlier_logs[-1])
    first_utc = update[0]['utc']
    last_utc = update[-1]['utc']
    contiguous_seconds = last_utc - first_utc
    if args.labels[-1] == 't30':
        require(contiguous_seconds >= 1800 and len(points) >= 3, 'less than 30 minutes of evidenced updates')
    gaps = [right['utc'] - left['utc'] for left, right in zip(update, update[1:])]
    if gaps:
        require(min(gaps) > 0, 'non-monotonic optimizer timestamps')
    stable = [event for event in update if event['utc'] - first_utc >= 300]
    rate = (stable[-1]['utc'] - stable[0]['utc']) / (len(stable) - 1) if len(stable) >= 2 else None
    recent_losses = [record['loss'] for record in micro]
    summary = dict(job=JOB, first_update_ny=datetime.fromtimestamp(first_utc, NY).isoformat(),
                   last_update_ny=datetime.fromtimestamp(last_utc, NY).isoformat(),
                   duration_seconds=contiguous_seconds, points=points,
                   loss=dict(all_logged=stats(recent_losses), first_10=stats(recent_losses[:10]),
                             last_10=stats(recent_losses[-10:])),
                   grad_norm=stats([entry['grad_norm'] for entry in update]),
                   gap_seconds=stats(gaps) if gaps else None,
                   stable_first_step=stable[0]['step'] if stable else None,
                   stable_last_step=stable[-1]['step'] if stable else None,
                   stable_seconds_per_update=rate,
                   remaining_update_hours=(scheduler['total_steps'] - update[-1]['step']) * rate / 3600 if rate else None,
                   completed_validation_events=[entry for entry in source_log if entry['event'] in ('selection', 'checkpoint')],
                   resume_events=[entry for entry in source_log if entry['event'] == 'restored'])
    dump(output / 'window-analysis.json', summary)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('labels', nargs='+', choices=('t0', 't15', 't30'))
    summarize(parser.parse_args())
