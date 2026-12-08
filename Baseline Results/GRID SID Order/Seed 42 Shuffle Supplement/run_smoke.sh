#!/usr/bin/env bash
set -euo pipefail
root=/home/jcy/GRID_wmh_Qwen_TIGER_20261009
cd "$root"
bundle="$1"
gpu="$2"
output="$bundle/smoke"
mkdir "$output"
exec 8<"$root/stage_gpu_locks/gpu_${gpu}.lock"
exec 9<"$root/codex/letter_lc_rec_smoke_20261121/gpu${gpu}.lock"
flock -n 8
flock -n 9
uuid=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
if nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep -qF "$uuid"; then
    exit 12
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONDONTWRITEBYTECODE=1
status="$output/exit.txt"
trap 'printf "%s\n" "$?" > "$status"' EXIT
python="$root/environments/grid/bin/python"
for model in G1 G2 G3 G4; do
    for condition in S2 S3b; do
        timeout 150 "$python" -B -u "$bundle/preflight_grid.py" "$bundle/bindings/$model.json" "$condition" "$output/$model-$condition" --capture >"$output/$model-$condition.log" 2>&1
    done
    timeout 150 "$python" -B -u "$bundle/preflight_grid.py" "$bundle/bindings/$model.json" S2 "$output/$model-S2-off" >"$output/$model-S2-off.log" 2>&1
done
