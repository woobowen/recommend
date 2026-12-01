#!/bin/bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
commit="${1:?fixed Git commit required}"
support="${2:?WSL evidence directory required}"
stage="${3:?Windows staging directory required}"
phase="${4:?stage required}"
attempt="${5:?attempt required}"
[[ "$commit" =~ ^[0-9a-f]{40}$ && "$attempt" =~ ^r[0-9]+$ ]]
job="letter-instruments-history-b-$phase-$attempt"
ssh=/mnt/c/Windows/System32/OpenSSH/ssh.exe
scp=/mnt/c/Windows/System32/OpenSSH/scp.exe
root=/data/bwwu/lc-rec/instruments-history-attention-20261201
jobroot=/home/bwwu/grid-audits/sid-extensions-p0/jobs
runner=/home/bwwu/grid-audits/sid-extensions-p0/scripts/runner-beauty-cbb963fab68c34cc.py
request="$stage/$job.json"
python3 -B - "$commit" "$support" "$phase" "$job" "$request" "${6:-}" <<'PY'
import json
from pathlib import Path
import sys
from lc_rec.instruments_history_attention.settings import ENV, GPU, PYTHON, ROOT

commit, support, phase, job, request, training_output = sys.argv[1:]
limits = {"train-pilot": 2100, "generation-pilot": 1200, "cpu-audit": 1800, "metrics-pilot": 300}
timeout = limits[phase]
gpu = GPU if phase in ("train-pilot", "generation-pilot") else ""
snapshot = ROOT / "releases" / commit
out = ROOT / f"preflight-{job}"
module = {"train-pilot": "pilot", "generation-pilot": "validation",
          "cpu-audit": "cpu_audit", "metrics-pilot": "validation"}[phase]
argv = [str(PYTHON), "-B", "-m", f"lc_rec.instruments_history_attention.{module}",
        "--commit", commit, "--output", str(out)]
if phase in ("generation-pilot", "metrics-pilot"):
    argv += ["--stage", phase, "--training-output", training_output]
files = Path(support, f"export-{commit}", "SOURCE.sha256").read_text().splitlines()
inputs = [{"path": str(snapshot / name), "sha256": sha}
          for sha, name in (line.split("  ", 1) for line in files)]
obj = dict(schema=1, host="zwlab-01", uid=1005, user="bwwu",
           namespace="sid-extensions-p0/new-server",
           deployment_sha256="e610be95a47894472c3f6b8396af8eb48fb1a998696a3a4914af2d886cc00877",
           capture_version=commit, job_id=job, cwd=str(snapshot), timeout_seconds=timeout,
           argv=argv, env=ENV | {"CUDA_VISIBLE_DEVICES": gpu}, inputs=inputs)
with Path(request).open("x") as stream:
    json.dump(obj, stream, indent=2)
PY
cp "$request" "$support/$job.request.json"
"$scp" -q "$(wslpath -w "$request")" "new-server:$root/inputs/$job.json"
"$ssh" -T -o BatchMode=yes -o StrictHostKeyChecking=yes new-server "/usr/bin/python3 -I -S -B '$runner' submit '$jobroot' '$root/inputs/$job.json'" | tee "$support/$job.submission.json"
