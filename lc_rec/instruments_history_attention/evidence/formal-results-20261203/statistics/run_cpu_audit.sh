#!/usr/bin/env bash
set -euo pipefail
umask 077
root=/data/bwwu/lc-rec/instruments-history-attention-20261201
commit=6a80a381b867ccfc1faada494edb01af48bedbc2
snapshot="$root/releases/$commit"
formal="$root/formal-b-letter-instruments-20261201"
audit="$root/postrun-audit-20261203/stats"
python=/data/bwwu/envs/letter-20261110/bin/python
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
cd "$snapshot"
argv=("$python" -B "$audit/verify_statistics.py"
    --historical "$snapshot/lc_rec/shuffle/results/v2-a0-instruments/final-20261121"
    --metrics "$formal/attempt-r1/metrics"
    --comparison "$formal/comparison"
    --beauty "$snapshot/lc_rec/beauty_history_attention/evidence/aprime-results-20261201/metrics.csv"
    --output "$audit/results")
printf 'cwd=%s version=%s CUDA_VISIBLE_DEVICES=%q OPENBLAS_NUM_THREADS=%q\n' "$PWD" "$commit" "$CUDA_VISIBLE_DEVICES" "$OPENBLAS_NUM_THREADS"
printf 'argv'; printf ' %q' "${argv[@]}"; printf '\n'
sha256sum "$audit/verify_statistics.py" "$audit/run_cpu_audit.sh"
date -Is
set +e
"${argv[@]}"
result=$?
set -e
date -Is
printf 'exit_code=%s\n' "$result"
exit "$result"
