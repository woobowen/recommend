#!/usr/bin/env bash
set -euo pipefail
umask 077
root=/data/bwwu/lc-rec/beauty-llama-ed-20261203
commit=00693c7b793a5f2e6528159efe1617155bc36e50
output="$root/formal-20261204"
gpu=GPU-59cac3bd-3645-668b-79c8-839e0d878893
gate_dir="$root/authorizations/$commit/${output##*/}"
gate="$gate_dir/gate.json"
digest=6d9363f7821133a9ab4e0cbc880e9bb5e6b5e9093b5bbbccbf21531c94cb54cc
dry_run="$root/transport/ed-20261204-formal-train-dry-run.json"
jobs=/home/bwwu/grid-audits/sid-extensions-p0/jobs
date -Is
if [[ -e "$output" ]] || [[ -n $(find "$root" -maxdepth 4 -path '*/chain/plan.json' -print -quit) ]] ||
   [[ -n $(find "$jobs" -mindepth 1 -maxdepth 1 -name 'letter-beauty-v2-ed-*-formal-*' -print -quit) ]]; then
    printf 'Refusing new start: formal output, plan, or job already exists; query the original identity.\n' >&2
    exit 1
fi
test "$(sha256sum "$gate" | cut -d' ' -f1)" = "$digest"
cd "$root/releases/$commit"
set -o noclobber
/usr/bin/python3 -B -m lc_rec.beauty_llama_ed.launch formal --scope formal --stage train \
    --commit "$commit" --gpu "$gpu" --output "$output" --formal-gate "$gate" \
    --formal-gate-sha256 "$digest" > "$dry_run"
/usr/bin/python3 -B -c 'import json, sys
with open(sys.argv[1]) as stream:
    request = json.load(stream)
if (request["job_id"], request["env"]["CUDA_VISIBLE_DEVICES"], request["timeout_seconds"]) != (sys.argv[2], sys.argv[3], 219600):
    sys.exit("dry run identity or budget differs")' "$dry_run" "letter-beauty-v2-ed-${output##*/}-formal-train-r1" "$gpu"
/usr/bin/python3 -B -m lc_rec.beauty_llama_ed.chain start --commit "$commit" --gpu "$gpu" \
    --output "$output" --formal-gate "$gate" --formal-gate-sha256 "$digest"
date -Is
