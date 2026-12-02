#!/usr/bin/env bash
set -euo pipefail
attempt=${1:-1}
[[ "$attempt" =~ ^[1-9][0-9]?$ ]]
root=/data/bwwu/lc-rec/instruments-history-attention-20261201
commit=6a80a381b867ccfc1faada494edb01af48bedbc2
job_name="letter-instruments-history-b-formal-20261201-r$attempt"
job="/home/bwwu/grid-audits/sid-extensions-p0/jobs/$job_name"
output="$root/formal-b-letter-instruments-20261201"
python=/data/bwwu/envs/letter-20261110/bin/python
cd "$root/releases/$commit"
date -Is
observed=$("$python" -B -m lc_rec.instruments_history_attention.formal observe --attempt "$attempt")
printf '%s\n' "$observed"
"$python" -B - "$observed" "$job" "$output" "$attempt" <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys

observed = json.loads(sys.argv[1])
job, output = map(Path, sys.argv[2:4])
attempt = sys.argv[4]
runner = observed['runner']
if runner is None:
    raise SystemExit(0)

processes = [p['pid'] for k in ('supervisor', 'worker') if (p := runner.get(k))]
worker = runner.get('worker')
if worker:
    lines = subprocess.check_output(['ps', '--ppid', str(worker['pid']), '-o', 'pid='], text=True).split()
    processes.extend(map(int, lines))
for pid in processes:
    process = Path('/proc') / str(pid)
    if not process.is_dir():
        continue
    subprocess.run(['ps', '-p', str(pid), '-o', 'pid,ppid,pgid,sid,tty,lstart,etime,stat,pcpu,rss,args'], check=False)
    for name in ('cwd', 'fd/0', 'fd/1', 'fd/2'):
        try:
            print(pid, name, os.readlink(process / name), flush=True)
        except OSError as error:
            print(pid, name, error.strerror, flush=True)
    try:
        environment = (process / 'environ').read_bytes().split(b'\0')
        for item in environment:
            if item.startswith((b'CUDA_VISIBLE_DEVICES=', b'CUDA_DEVICE_ORDER=', b'LOCAL_RANK=', b'WORLD_SIZE=')):
                print(pid, item.decode(), flush=True)
    except OSError as error:
        print(pid, 'selected process environment', error.strerror, flush=True)

def last_lines(path, limit, read_bytes):
    with path.open('rb') as stream:
        before = os.fstat(stream.fileno())
        start = max(0, before.st_size - read_bytes)
        stream.seek(start)
        chunk = stream.read(before.st_size - start)
    rows = chunk.splitlines()
    if start:
        rows = rows[1:]
    if not chunk.endswith(b'\n'):
        rows = rows[:-1]
    print(f'--- {path} size_at_open={before.st_size} scanned_offset={start} last_complete_lines={limit}', flush=True)
    for row in rows[-limit:]:
        print(row.decode(errors='replace'), flush=True)

attempt_dir = output / f'attempt-r{attempt}'
choice = attempt_dir / 'training.json'
if choice.is_file():
    training = Path(json.loads(choice.read_text())['path'])
    assert training.parent == output and training == training.resolve()
    for path in sorted(training.iterdir()) if training.is_dir() else ():
        stat = path.stat()
        print('training_member', path, stat.st_size, stat.st_mtime_ns)
    events = training / 'events.rank0.jsonl'
    if events.is_file():
        last_lines(events, 24, 256 * 1024)
for key in ('work', 'supervisor', 'stdout', 'stderr'):
    path = job / f'{key}.log'
    if path.is_file():
        last_lines(path, 12, 64 * 1024)
PY
date -Is
