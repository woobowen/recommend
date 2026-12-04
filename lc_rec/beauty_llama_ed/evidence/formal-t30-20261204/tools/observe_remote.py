import base64
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path('/data/bwwu/lc-rec/beauty-llama-ed-20261203')
COMMIT = '00693c7b793a5f2e6528159efe1617155bc36e50'
OUTPUT = ROOT / 'formal-20261204'
SNAPSHOT = ROOT / 'releases' / COMMIT
JOB = Path('/home/bwwu/grid-audits/sid-extensions-p0/jobs/letter-beauty-v2-ed-formal-20261204-formal-train-r1')
GPU = 'GPU-59cac3bd-3645-668b-79c8-839e0d878893'
CONTROLLER = 3688228


def now():
    return datetime.now(timezone.utc).isoformat()


def command(argv):
    return subprocess.check_output(argv, cwd=SNAPSHOT, text=True, timeout=20)


def read_prefix(path):
    with path.open('rb') as stream:
        stat = os.fstat(stream.fileno())
        raw = stream.read(stat.st_size)
    if len(raw) != stat.st_size:
        raise ValueError(f'file was truncated during capture: {path}')
    return raw, stat


def proc(pid):
    base = Path('/proc') / str(pid)
    try:
        visible = {'CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER', 'BEAUTY_ED_SCOPE', 'GRID_JOB_ID', 'GRID_JOB_DIR'}
        env = dict(part.split('=', 1) for part in (base / 'environ').read_bytes().decode().split('\0') if '=' in part)
        return dict(pid=pid, proc_stat=(base / 'stat').read_text().rstrip(), cwd=os.readlink(base / 'cwd'),
                    exe=os.readlink(base / 'exe'), fds={fd: os.readlink(base / 'fd' / fd) for fd in ('0', '1', '2')},
                    argv=(base / 'cmdline').read_bytes().decode().rstrip('\0').split('\0'),
                    environment={key: env[key] for key in sorted(visible) if key in env})
    except FileNotFoundError:
        return dict(pid=pid, missing=True)


def main():
    label, = sys.argv[1:]
    capture_started_at = now()
    if label == 't0':
        deadline = time.monotonic() + 160
        while time.monotonic() < deadline:
            log = (JOB / 'work.log').read_bytes().splitlines()
            if any(b'"event": "update"' in line for line in log):
                break
            time.sleep(2)
        else:
            raise ValueError('first optimizer update not visible within the bounded wait')
    cutoff_started_at = now()
    snapshot = {}
    for name, path in {
        'work.log': JOB / 'work.log',
        'supervisor.log': JOB / 'supervisor.log',
        'runner-status.json': JOB / 'status.json',
        'accepted.json': JOB / 'accepted.json',
        'attempt.json': JOB / 'attempt.json',
        'runner-request.json': JOB / 'request.json',
        'controller-request.json': OUTPUT / (JOB.name + '.json'),
        'dry-run-request.json': ROOT / 'transport/ed-20261204-formal-train-dry-run.json',
        'plan.json': OUTPUT / 'chain/plan.json',
        'controller.log': OUTPUT / 'chain/controller.log',
        'controller-status.json': OUTPUT / 'chain/status.json',
        'submit-resources.json': OUTPUT / 'chain/train-r1.resources.json',
        'train-phase.json': OUTPUT / 'pipeline-train-attempt-1/train.json',
        'initial-resources.json': OUTPUT / 'pipeline-train-attempt-1/initial-resources.json',
        'effective.json': OUTPUT / 'training/attempt-1/effective.json',
    }.items():
        try:
            raw, stat = read_prefix(path)
        except FileNotFoundError:
            snapshot[name] = dict(path=str(path), missing=True, observed_at=now())
            continue
        snapshot[name] = dict(path=str(path), inode=stat.st_ino, size=len(raw), mtime_ns=stat.st_mtime_ns,
                              sha256=hashlib.sha256(raw).hexdigest(), observed_at=now(),
                              bytes_b64=base64.b64encode(raw).decode())
    runner = json.loads(base64.b64decode(snapshot['runner-status.json']['bytes_b64']))
    ids = {CONTROLLER, *(item['pid'] for item in runner.get('worker_group', {}).get('known_members', []))}
    for role in ('supervisor', 'worker'):
        if runner.get(role):
            ids.add(runner[role]['pid'])
    query = command(['/usr/bin/python3', '-B', '-m', 'lc_rec.beauty_llama_ed.chain', 'query', '--output', str(OUTPUT)])
    devices = command(['nvidia-smi', '--query-gpu=index,name,uuid,pci.bus_id,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw', '--format=csv'])
    bound_apps = command(['nvidia-smi', '-i', GPU, '--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory', '--format=csv'])
    disk = command(['df', '-B1', str(OUTPUT), str(JOB)])
    print(json.dumps(dict(label=label, capture_started_at=capture_started_at, cutoff_started_at=cutoff_started_at,
                          capture_ended_at=now(), boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                          snapshots=snapshot, query_stdout=query, gpu_csv=devices, bound_apps_csv=bound_apps,
                          disk_stdout=disk, processes=[proc(pid) for pid in sorted(ids)]), ensure_ascii=False))


if __name__ == '__main__':
    main()
