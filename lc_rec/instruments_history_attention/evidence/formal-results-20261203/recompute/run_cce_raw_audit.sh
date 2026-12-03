#!/usr/bin/env bash
set -euo pipefail
umask 077
commit=6a80a381b867ccfc1faada494edb01af48bedbc2
root=/data/bwwu/lc-rec/instruments-history-attention-20261201
release="$root/releases/$commit"
orig="$root/formal-b-letter-instruments-20261201"
audit="$root/postrun-audit-20261203/recompute"
v2=/data/bwwu/lc-rec/letter-shuffle-v2-20261120
history="$release/lc_rec/shuffle/results/v2-a0-instruments/final-20261121"
data=/home/bwwu/lc-rec/letter-a0-normal-det-20261112/releases/4c6a83d9ba42dc2fe737792759e410ef1874da76/lc_rec/letter/vendor/LETTER/data/Instruments
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
script="$audit/cce_raw_audit.py"
args=(/data/bwwu/envs/letter-20261110/bin/python -u -B "$script" --data-root "$data" --replay "$v2/cpu-replay-r1" --a-projection "$v2/cpu-review-export-r0" --a-results "$history" --b-generation "$orig/generation" --b-metrics "$orig/attempt-r1/metrics" --official-cce "$release/lc_rec/letter/review/final_audit_20261113/external/official_cce.py" --output "$audit/cce-raw-audit.json")
cd "$release"
printf 'start_utc='; date -u -Is
printf 'argv='; printf ' %q' "${args[@]}"; printf '\n'
sha256sum "$script" SOURCE.sha256 "$release/lc_rec/letter/review/final_audit_20261113/external/official_cce.py"
"${args[@]}"
printf 'end_utc='; date -u -Is
sha256sum "$audit/cce-raw-audit.json"
