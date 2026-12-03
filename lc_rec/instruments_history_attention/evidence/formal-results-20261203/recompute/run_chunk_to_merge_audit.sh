#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
root=/data/bwwu/lc-rec/instruments-history-attention-20261201
script="$root/postrun-audit-20261203/recompute/chunk_to_merge_audit.py"
args=(/data/bwwu/envs/letter-20261110/bin/python -B "$script" "$root/formal-b-letter-instruments-20261201/generation")
printf 'start_utc='; date -u -Is
sha256sum "$script"
printf 'argv='; printf ' %q' "${args[@]}"; printf '\n'
"${args[@]}"
printf 'end_utc='; date -u -Is
