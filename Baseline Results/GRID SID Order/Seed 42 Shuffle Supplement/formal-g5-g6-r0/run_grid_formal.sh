#!/usr/bin/env bash
set -euo pipefail

[[ $# == 5 && $1 == --formal ]] || {
    echo "Usage: run_grid_formal.sh --formal BINDING GPU JOB_DIR CONDITION_TIMEOUT_SECONDS" >&2
    exit 2
}
binding=$(realpath "$2")
gpu=$3
job=$4
budget=$5
[[ $gpu =~ ^[0-3]$ && $budget =~ ^[1-9][0-9]*$ ]]
bundle=$(cd "$(dirname "$0")" && pwd)
project=/home/jcy/GRID_wmh_Qwen_TIGER_20261009
python="$project/environments/grid/bin/python"
model=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8-sig"))["id"])' "$binding")
case "$model" in
    G1|G2|G3|G4) conditions=(S2 S3b) ;;
    G5) conditions=(S2 S3a S3b S4) ;;
    *) exit 2 ;;
esac
mkdir -- "$job"
job=$(realpath "$job")
exec >>"$job/runner.log" 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$job/exit.tmp"; mv -- "$job/exit.tmp" "$job/exit.txt"' EXIT
printf 'model=%s gpu=%s pid=%s started=%s\n' "$model" "$gpu" "$$" "$(date -Is)"
exec 8<"$project/stage_gpu_locks/gpu_${gpu}.lock"
exec 9<"$project/codex/letter_lc_rec_smoke_20261121/gpu${gpu}.lock"
flock -n 8
flock -n 9
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
nvidia-smi -i "$gpu" --query-gpu=uuid,name,memory.total,memory.used --format=csv,noheader
apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader)
if grep -qF "$uuid" <<<"$apps"; then
    exit 12
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$uuid" PYTHONDONTWRITEBYTECODE=1
for condition in "${conditions[@]}"; do
    printf 'started %s %s\n' "$condition" "$(date -Is)"
    timeout --kill-after=60s "$budget" "$python" -B -u "$bundle/preflight_grid.py" \
        "$binding" "$condition" "$job/$condition" --formal --capture >"$job/$condition.log" 2>&1
    "$python" -B "$bundle/recompute_grid.py" "$job/$condition" >"$job/$condition.verify.tmp"
    mv -- "$job/$condition.verify.tmp" "$job/$condition.verify.json"
    printf 'verified %s %s\n' "$condition" "$(date -Is)"
done
