#!/usr/bin/env bash
set -euo pipefail
umask 077

commit="$1"
dest="$2"
[[ "$commit" =~ ^[0-9a-f]{40}$ ]]
[[ "$dest" == /data/bwwu/lc-rec/beauty-llama-ed-20261203/transport/ed-closeout-validation-* ]]
root=/data/bwwu/lc-rec/beauty-llama-ed-20261203
snapshot="$root/releases/$commit"
old="$root/releases/d372569b26a377db598d5e6cdc9b57b195e1ca71"
jobroot=/home/bwwu/grid-audits/sid-extensions-p0/jobs
runner=/home/bwwu/grid-audits/sid-extensions-p0/scripts/runner-beauty-cbb963fab68c34cc.py
output="$root/formal-closeout-dry-${commit:0:12}"
gpu="$3"
test ! -e "$output"
test ! -e "$jobroot/letter-beauty-v2-ed-${output##*/}-formal-train-r1"
test ! -e "$jobroot/letter-beauty-v2-ed-${output##*/}-formal-evaluation-r1"
cd "$snapshot"
sha256sum -c --quiet SOURCE.sha256
cp SOURCE.sha256 "$dest/current.SOURCE.sha256"
cp "$old/SOURCE.sha256" "$dest/prior.SOURCE.sha256"
/usr/bin/python3 -I -S -B "$runner" query "$jobroot/letter-beauty-v2-ed-repair-final-r3" >"$dest/historical-runner-live.json"
for stage in train evaluation; do
    /usr/bin/python3 -B -m lc_rec.beauty_llama_ed.launch formal \
        --scope formal --stage "$stage" --commit "$commit" --gpu "$gpu" \
        --output "$output" --attempt 1 \
        >"$dest/$stage.dry-run.request.json" 2>"$dest/$stage.dry-run.stderr"
done
set +e
/usr/bin/python3 -B -m lc_rec.beauty_llama_ed.launch formal --scope formal --stage train \
    --commit "$commit" --gpu "$gpu" --output "$output" --attempt 1 --submit \
    >"$dest/production-gate-negative.stdout" 2>"$dest/production-gate-negative.stderr"
code="$?"
set -e
test "$code" -ne 0
grep -q 'implementation/web/formal authorization records are pending' "$dest/production-gate-negative.stderr"
printf '%s\n' "$code" > "$dest/production-gate-negative.exit"
test ! -e "$output"
test ! -e "$jobroot/letter-beauty-v2-ed-${output##*/}-formal-train-r1"
test ! -e "$jobroot/letter-beauty-v2-ed-${output##*/}-formal-evaluation-r1"

/data/bwwu/envs/letter-20261110/bin/python -B - "$commit" "$gpu" <<'PY' >"$dest/live-binding-and-assets.json"
import importlib.metadata
import json
from pathlib import Path
import sys
import time

from lc_rec.beauty_history_attention.formal import resources, PYTHON, check_runner
from lc_rec.beauty_history_attention.identity import sha, verify_assets
from lc_rec.beauty_history_attention.train import HISTORICAL_VERSIONS
from lc_rec.beauty_llama_ed.formal_gate import preflight_equivalence, snapshot_files
from lc_rec.beauty_llama_ed.pipeline import verify_handoff_assets
from lc_rec.beauty_llama_ed.train_config import CONFIG, config_at

started = time.monotonic()
versions = {name: importlib.metadata.version(name) for name in HISTORICAL_VERSIONS}
assert {name: version.split("+")[0] for name, version in versions.items()} == HISTORICAL_VERSIONS
deployment = Path.cwd()
ident = preflight_equivalence(deployment, sys.argv[1], *snapshot_files(deployment))
check_runner()
assert str(PYTHON) == sys.executable
inputs = verify_handoff_assets(CONFIG)
data = verify_assets(config_at(CONFIG)["data_root"])
historical = deployment.parents[1] / "repair-final-r3/training"
old_run = json.loads((historical / "complete.json").read_text())
assert data == old_run["binding"]["assets"]
assert sha(CONFIG) == old_run["binding"]["config_sha"]
tick = time.monotonic()
assert sha(historical / old_run["selected_file"]) == old_run["selected_sha256"]
duration = time.monotonic() - tick
result = dict(preflight_equivalence=ident, letter_python=sys.executable, package_versions=versions,
              handoff_evaluation_assets=inputs, training_assets=data, resource_readback=resources(sys.argv[2]),
              selected_preflight_read_seconds=duration, elapsed_seconds=time.monotonic()-started,
              current_output_created=False, production_job_created=False, GPU_model_loaded=False)
print(json.dumps(result, indent=2, ensure_ascii=False))
PY
