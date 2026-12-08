#!/usr/bin/env bash
set -euo pipefail
[[ $# == 4 ]]
bundle=$(cd "$(dirname "$0")" && pwd)
group=$1
stage=$2
gpu=$3
job=$4
[[ $group =~ ^G[56]$ && $stage =~ ^(smoke|formal)$ && $gpu =~ ^[0-3]$ ]]
project=/home/jcy/GRID_wmh_Qwen_TIGER_20261009
python="$project/environments/grid/bin/python"
if [[ $group == G5 && $stage == formal ]]; then
    exec bash "$bundle/run_grid_formal.sh" --formal "$bundle/G5.json" "$gpu" "$job" 4200
fi
umask 077
mkdir "$job"
exec >>"$job/runner.log" 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$job/exit.tmp"; mv -- "$job/exit.tmp" "$job/exit.txt"' EXIT
exec 8<"$project/stage_gpu_locks/gpu_${gpu}.lock"
exec 9<"$project/codex/letter_lc_rec_smoke_20261121/gpu${gpu}.lock"
flock -n 8
flock -n 9
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader)
if grep -qF "$uuid" <<<"$apps"; then exit 12; fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$uuid" PYTHONDONTWRITEBYTECODE=1
printf 'group=%s stage=%s gpu=%s pid=%s started=%s\n' "$group" "$stage" "$gpu" "$$" "$(date -Is)"
if [[ $group == G5 ]]; then
    for condition in S2 S3a S3b S4; do
        timeout --kill-after=30s 240 "$python" -B -u "$bundle/preflight_grid.py" "$bundle/G5.json" "$condition" "$job/$condition" --capture >"$job/$condition.log" 2>&1
    done
    timeout --kill-after=30s 240 "$python" -B -u "$bundle/preflight_grid.py" "$bundle/G5.json" S2 "$job/S2-off" >"$job/S2-off.log" 2>&1
    "$python" -B - "$job" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
def read(name):
    return json.loads((path / name / "preflight.json").read_text())
summaries = {c: read(c) for c in ("S2", "S3a", "S3b", "S4")}
for result in summaries.values():
    assert result["users"] == 16 and result["batches"] == 2
    assert result["candidate_capture"] and result["shuffle_calls"] == 4
off = read("S2-off")
for key in ("users", "metrics", "candidate_identity_sha256"):
    assert summaries["S2"][key] == off[key], key
print("All four bounded conditions passed, including capture on/off")
PY
else
    export GRID_FROZEN_DOWNSTREAM="$bundle/source/g6"
    assets="$bundle/private/G6"
    if [[ $stage == smoke ]]; then
        args=(--smoke-batches 2)
        budget=300
    else
        args=(--formal)
        budget=4200
    fi
    for condition in Shuffle2 Shuffle3b; do
        printf 'started %s %s\n' "$condition" "$(date -Is)"
        timeout --kill-after=60s "$budget" "$python" -B -u "$bundle/implementation/evaluate_g6.py" \
            --condition "$condition" --output "$job/$condition" --inputs "$assets/inputs" \
            --sid "$assets/upstream" --bound "$assets/bound" --training "$assets/training" \
            "${args[@]}" >"$job/$condition.log" 2>&1
        printf 'verified %s %s\n' "$condition" "$(date -Is)"
    done
fi

