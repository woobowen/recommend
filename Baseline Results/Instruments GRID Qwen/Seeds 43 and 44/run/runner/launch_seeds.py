"""Two isolated downstream GRID runs sharing the exact completed seed42 inputs/code."""
from pathlib import Path
import argparse, datetime, fcntl, hashlib, json, math, os, shutil, subprocess, sys, time, traceback

ROOT = Path('/home/jcy/GRID_wmh_Qwen_TIGER_20261009')
BASE = ROOT / 'experiments/instruments_grid_qwen_20261125_005542'
CONTROL = ROOT / 'codex/grid_instruments_seeds_20261126'
PY = ROOT / 'environments/grid/bin/python'
BASE_COMMIT = 'bc6176dc144b827b1b29f73ad3b216e28b39f48f'
ASSIGNMENTS = {43: 0, 44: 1}


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()


def write(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf8')
    tmp.replace(p)


def gpu_info():
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,memory.used,memory.total',
                                   '--format=csv,noheader,nounits'], text=True)
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                    '--format=csv,noheader,nounits'], text=True)
    return gpu, apps


def available(gpu_id, gpu, apps):
    row = next(l for l in gpu.splitlines() if int(l.split(',')[0]) == gpu_id)
    fields = [s.strip() for s in row.split(',')]
    assert int(fields[3]) < 512 and fields[1] not in apps, f'GPU {gpu_id} occupied; no task will be stopped'
    return fields


def prepare():
    import yaml
    assert json.loads((BASE / 'status.json').read_text())['phase'] == 'complete'
    assert json.loads((BASE / 'formal/exit.json').read_text())['returncode'] == 0
    frozen = json.loads((BASE / 'source_manifest.json').read_text())
    for rel, h in frozen.items():
        assert sha(BASE / rel) == h, rel
    audit = json.loads((BASE / 'data_audit.json').read_text())
    assert sha(audit['sid_path']) == audit['sid_sha256']
    assert sha(audit['mapping_path']) == audit['mapping_sha256']
    assert sha(audit['interactions_path']) == audit['interactions_sha256']
    for split, row in audit['splits'].items():
        assert sha(BASE / 'data' / split / 'part-00000.tfrecord.gz') == row['sha256']
    gpu, apps = gpu_info()
    for value in ASSIGNMENTS.values():
        available(value, gpu, apps)
    group = ROOT / 'experiments' / ('instruments_grid_qwen_seed43_44_' + time.strftime('%Y%m%d_%H%M%S'))
    group.mkdir()
    for rel, h in frozen.items():
        if rel.startswith('source/'):
            dest = group / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(BASE / rel, dest)
            assert sha(dest) == h
    (group / 'runner').mkdir()
    shutil.copy2(Path(__file__), group / 'runner/launch_seeds.py')
    basecfg = yaml.safe_load((BASE / 'source/configs/instruments_grid.yaml').read_text())
    assert basecfg['seed'] == 42 and basecfg['ckpt_path'] is None and basecfg['test'] is True
    configs = []
    for seed, gpu_id in ASSIGNMENTS.items():
        run = group / f'seed_{seed}'
        run.mkdir()
        cfg = yaml.safe_load((BASE / 'source/configs/instruments_grid.yaml').read_text())
        cfg['seed'] = seed
        cfg['paths']['root_dir'] = str(group / 'source')
        check = yaml.safe_load(yaml.safe_dump(cfg))
        check['seed'] = 42
        check['paths']['root_dir'] = basecfg['paths']['root_dir']
        assert check == basecfg, 'Unexpected research/configuration change'
        config = group / 'source/configs' / f'instruments_seed{seed}.yaml'
        config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf8')
        write(run / 'effective_configuration_input.json', cfg)
        write(run / 'input_provenance.json', {'base_run': str(BASE), 'baseline_publication_commit': BASE_COMMIT,
              'data_audit': audit, 'train_seed': seed, 'physical_gpu': gpu_id,
              'training_from_scratch': True, 'checkpoint_initialization': None,
              'upstream_sid_relearned': False, 'test_conditions': ['normal'],
              'shared_input_policy': 'Read existing seed42 TFRecords/SID; no writes to original inputs'})
        write(run / 'status.json', {'phase': 'prepared', 'time_beijing': now(), 'seed': seed, 'gpu': gpu_id})
        configs.append({'seed': seed, 'gpu': gpu_id, 'config': str(config), 'sha256': sha(config)})
    files = {str(f.relative_to(group)): sha(f) for top in ['source', 'runner']
             for f in (group / top).rglob('*') if f.is_file() and '__pycache__' not in f.parts}
    write(group / 'source_manifest.json', files)
    report = {'time_beijing': now(), 'group': str(group), 'base_run': str(BASE),
              'source_files_verified': len(frozen), 'baseline_publication_commit': BASE_COMMIT,
              'configurations': configs, 'allowed_changes': ['downstream seed', 'runtime root and output paths', 'GPU placement'],
              'settings_unchanged': ['upstream SID', 'data splits', 'architecture', 'FP32', 'batch/accumulation',
                                     'optimizer/lr', 'validation/early stopping', 'normal-order beam10 evaluator'],
              'preflight_reuse': 'Existing seed42 two-update/full-path smoke and completed full training/test; only seed/path changes, no repeated GPU smoke',
              'monitor_interval_seconds': 900, 'per_run_timeout_seconds': 14 * 86400,
              'disk_free_bytes': shutil.disk_usage(ROOT).free, 'gpu_snapshot': gpu, 'existing_gpu_processes': apps,
              'review': 'Author static/config/hash checks; no new independent reviewer available in this side conversation'}
    write(group / 'prelaunch_verification.json', report)
    write(CONTROL / 'latest_group.json', {'group': str(group), 'state': 'prepared', 'time_beijing': now()})
    print(json.dumps(report), flush=True)


def status(run, phase, **kw):
    write(run / 'status.json', {'phase': phase, 'time_beijing': now(), 'supervisor_pid': os.getpid(), **kw})


def worker(group, seed):
    group = group.resolve()
    assert group.parent == ROOT / 'experiments' and group.name.startswith('instruments_grid_qwen_seed43_44_')
    gpu_id = ASSIGNMENTS[seed]
    run = group / f'seed_{seed}'
    locks = []
    try:
        for p in [ROOT / f'stage_gpu_locks/gpu_{gpu_id}.lock',
                  ROOT / f'codex/letter_lc_rec_smoke_20261121/gpu{gpu_id}.lock', run / 'job.lock']:
            f = p.open('a')
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locks.append(f)
        gpu, apps = gpu_info()
        available(gpu_id, gpu, apps)
        write(run / 'gpu_start.json', {'time_beijing': now(), 'physical_gpu': gpu_id, 'gpus': gpu, 'apps': apps})
        for rel, h in json.loads((group / 'source_manifest.json').read_text()).items():
            assert sha(group / rel) == h, rel
        source = group / 'source'
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu_id), 'OMP_NUM_THREADS': '4',
               'OPENBLAS_NUM_THREADS': '4', 'TF_CPP_MIN_LOG_LEVEL': '3', 'TF_NUM_INTRAOP_THREADS': '1',
               'TF_NUM_INTEROP_THREADS': '1', 'HYDRA_FULL_ERROR': '1', 'PYTHONUNBUFFERED': '1'}
        for key in ['PROJECT_ROOT', 'METADATA_DIR', 'LOCAL_RANK', 'RANK', 'WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT']:
            env.pop(key, None)
        formal = run / 'formal'
        formal.mkdir()
        argv = [str(PY), str(source / '_运行/grid_stage.py'), f'--config-name=instruments_seed{seed}',
                f'hydra.run.dir={formal}']
        write(formal / 'command.json', {'argv': argv, 'cwd': str(source), 'seed': seed,
              'CUDA_VISIBLE_DEVICES': str(gpu_id), 'timeout_seconds': 14 * 86400,
              'monitor_interval_seconds': 900, 'launch_time_beijing': now()})
        with (formal / 'console.log').open('ab', buffering=0) as log:
            child = subprocess.Popen(argv, cwd=source, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
            status(run, 'training_running', seed=seed, physical_gpu=gpu_id, child_pid=child.pid,
                   automatic_best_checkpoint_test=True, test_conditions=['normal'])
            deadline = time.monotonic() + 14 * 86400
            while True:
                try:
                    rc = child.wait(timeout=min(900, max(1, deadline - time.monotonic())))
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= deadline:
                        child.terminate()
                        try:
                            child.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            child.kill()
                            child.wait()
                        write(formal / 'exit.json', {'returncode': child.returncode, 'timed_out': True, 'time_beijing': now()})
                        raise TimeoutError('Inherited 14-day job limit reached')
                    snapshot = {'time_beijing': now(), 'seed': seed, 'gpu': gpu_id, 'child_pid': child.pid,
                                'process_alive': child.poll() is None}
                    progress = formal / 'progress.json'
                    if progress.is_file():
                        snapshot['progress'] = json.loads(progress.read_text())
                    with (run / 'observations.jsonl').open('a') as f:
                        f.write(json.dumps(snapshot) + '\n')
        write(formal / 'exit.json', {'returncode': rc, 'time_beijing': now()})
        assert rc == 0, f'Formal job failed with exit {rc}'
        result = json.loads((formal / 'stage_result.json').read_text())
        assert result['test_metrics'] and Path(result['checkpoint']).is_file()
        assert all(math.isfinite(float(v)) for row in result['test_metrics'] for v in row.values())
        result.update(train_seed=seed, physical_gpu=gpu_id, full_test_set=True, test_users=27530,
                      checkpoint_sha256=sha(result['checkpoint']), test_condition='normal',
                      base_run=str(BASE), baseline_publication_commit=BASE_COMMIT)
        write(run / 'result.json', result)
        status(run, 'complete', seed=seed, physical_gpu=gpu_id, returncode=0, result=result)
    except BaseException as e:
        status(run, 'failed', seed=seed, physical_gpu=gpu_id, error=repr(e), traceback=traceback.format_exc())
        raise
    finally:
        for f in reversed(locks):
            f.close()


def start(group):
    group = group.resolve()
    assert group.parent == ROOT / 'experiments' and group.name.startswith('instruments_grid_qwen_seed43_44_')
    assert (group / 'prelaunch_verification.json').is_file()
    assert not (group / 'launch_receipt.json').exists(), 'Already submitted; inspect the existing job'
    gpu, apps = gpu_info()
    for g in ASSIGNMENTS.values():
        available(g, gpu, apps)
    jobs = []
    for seed, gpu_id in ASSIGNMENTS.items():
        run = group / f'seed_{seed}'
        assert json.loads((run / 'status.json').read_text())['phase'] == 'prepared'
        argv = [str(PY), '-u', str(group / 'runner/launch_seeds.py'), '--worker', str(group), '--seed', str(seed)]
        with (run / 'supervisor.log').open('ab', buffering=0) as log:
            child = subprocess.Popen(argv, cwd=group / 'source', stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=log, start_new_session=True)
        jobs.append({'seed': seed, 'physical_gpu': gpu_id, 'supervisor_pid': child.pid,
                     'argv': argv, 'run': str(run)})
        write(run / 'submission.json', jobs[-1])
        write(group / 'launch_receipt.json', {'time_beijing': now(), 'group': str(group), 'jobs': jobs})
    write(CONTROL / 'latest_group.json', {'group': str(group), 'state': 'submitted', 'jobs': jobs, 'time_beijing': now()})
    print(json.dumps({'group': str(group), 'jobs': jobs}), flush=True)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--start', type=Path)
    p.add_argument('--worker', type=Path)
    p.add_argument('--seed', type=int, choices=[43, 44])
    a = p.parse_args()
    if a.worker:
        assert a.seed is not None
        worker(a.worker, a.seed)
    else:
        CONTROL.mkdir(exist_ok=True)
        with (CONTROL / 'submission.lock').open('a') as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if a.prepare:
                assert not (CONTROL / 'latest_group.json').exists(), 'Existing group found; inspect before creating another'
                prepare()
            elif a.start:
                start(a.start)
            else:
                p.error('Choose --prepare, --start or --worker')


if __name__ == '__main__':
    main()
