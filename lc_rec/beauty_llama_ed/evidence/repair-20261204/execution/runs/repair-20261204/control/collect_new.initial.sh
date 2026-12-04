#!/usr/bin/env bash
# Curated evidence: includes final selected trainables; full base/optimizer stay on server.
set -euo pipefail
umask 077
root=/data/bwwu/lc-rec/beauty-llama-ed-20261203
jobs=/home/bwwu/grid-audits/sid-extensions-p0/jobs
runner="$jobs/../scripts/runner-beauty-cbb963fab68c34cc.py"
stage="$(mktemp -d "$root/transport/repair-evidence.XXXXXXXX")"
mkdir "$stage/runner" "$stage/runs"
for job in "$jobs"/letter-beauty-v2-ed-repair-*; do
    [[ -f "$job/request.json" ]] || continue
    name="${job##*/}"
    mkdir "$stage/runner/$name"
    /usr/bin/python3 -I -S -B "$runner" query "$job" > "$stage/runner/$name/readback.json"
    /usr/bin/python3 - "$stage/runner/$name/readback.json" <<'PY'
import json,sys
s=json.load(open(sys.argv[1]))
assert s['worker_alive'] is False and s['supervisor_alive'] is False
assert s['workgroup_live'] is False and s['cleanup_verified'] is True
PY
    for file in request.json accepted.json attempt.json status.json cleanup.json supervisor.log work.log; do
        [[ ! -f "$job/$file" ]] || cp "$job/$file" "$stage/runner/$name/"
    done
done
for name in repair-20261204 repair-final-r3; do
    source="$root/$name"
    [[ -d "$source" ]] || continue
    mkdir "$stage/runs/$name"
    find "$source" -type f ! -name latest.pt ! -name 'selection-epoch-*.pt' ! -name selected-cross-and-lora.pt -print0 |
        /usr/bin/python3 -c 'import sys; root=sys.argv[1]+"/"; sys.stdout.buffer.write(b"\0".join(x[len(root):] for x in sys.stdin.buffer.read().decode().split("\0") if x).encode()+b"\0")' "$source" |
        tar -C "$source" --null -T - -cf - | tar -C "$stage/runs/$name" -xf -
done
if [[ -f "$root/repair-final-r3/training/complete.json" ]]; then
    /usr/bin/python3 - "$root/repair-final-r3/training" "$stage/runs/repair-final-r3/training" <<'PYINNER'
import hashlib,json,shutil,sys
from pathlib import Path
source,target=map(Path,sys.argv[1:])
receipt=json.loads((source/'complete.json').read_text())
selected=source/receipt['selected_file']
with selected.open('rb') as stream:
    assert hashlib.file_digest(stream,'sha256').hexdigest()==receipt['selected_sha256']
shutil.copyfile(selected,target/selected.name)
files=[]
for path in sorted(source.glob('*.pt')):
    with path.open('rb') as stream:
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
    files.append(dict(path=str(path),bytes=path.stat().st_size,sha256=digest,
                      included_full_file=path==selected))
(target/'large-state-assets.json').write_text(json.dumps(files,indent=2)+'\n')
PYINNER
fi
date -u > "$stage/observed-utc.txt"
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu --format=csv > "$stage/gpus.csv"
ps -u bwwu -o pid,ppid,lstart,comm > "$stage/processes.txt"
df -B1 /data/bwwu /home/bwwu > "$stage/disk.txt"
tar -C "$stage" -czf "$stage.tgz" .
sha256sum "$stage.tgz"
