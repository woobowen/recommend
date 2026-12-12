#!/usr/bin/env bash
# One terminal attempt, complete except for the external checkpoint file.
set -euo pipefail
[[ $1 =~ ^grid-bido-1212-(beauty|toys|instruments)-r[0-3]$ ]]
j=$1
dest=$2/$j
ctl=/home/bwwu/grid-audits/sid-extensions-p0
job=$ctl/jobs/$j
out=/data/bwwu/grid-bido-20261212/outputs/$j
mkdir -p "$dest/runner"
connect_windows() {
    ssh.exe -o BatchMode=yes -o ConnectTimeout=12 new-server "$@"
}
connect_windows "/usr/bin/python3 -I -S -B $ctl/scripts/runner-ipa-formal-ca171be788212a16.py query $job" > "$dest/runner/query.json"
python3 - "$dest/runner/query.json" <<'PY'
import sys,json
d=json.load(open(sys.argv[1]))
assert d['exit_code'] is not None and d['cleanup_verified'] and not d['worker_alive']
print(d['job_id'],d['status'],d['exit_code'])
PY
collect_verified() {
    local root=$1 output=$2
    local list='find . -type f ! -name "*.ckpt" ! -name "*.lock" -print0 | sort -z'
    connect_windows "set -eo pipefail; cd $root; $list | xargs -0 -r sha256sum" > "$output/REMOTE.sha256"
    connect_windows "set -eo pipefail; cd $root; $list | tar czf - --null -T -" | tar xzf - -C "$output"
    (cd "$output" && sha256sum --quiet -c REMOTE.sha256)
}
collect_verified "$job" "$dest/runner"
if connect_windows "test -d $out"; then
    collect_verified "$out" "$dest"
    connect_windows "cd $out; find . -type f -name '*.ckpt' -exec sha256sum {} +; du -sb ." > "$dest/external.txt"
fi
