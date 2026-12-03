#!/usr/bin/env bash
set -euo pipefail
umask 077
commit=6a80a381b867ccfc1faada494edb01af48bedbc2
root=/data/bwwu/lc-rec/instruments-history-attention-20261201
release="$root/releases/$commit"
orig="$root/formal-b-letter-instruments-20261201"
audit="$root/postrun-audit-20261203/recompute"
mkdir -p "$audit"
cd "$release"
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python=/data/bwwu/envs/letter-20261110/bin/python
v2=/data/bwwu/lc-rec/letter-shuffle-v2-20261120
history="$release/lc_rec/shuffle/results/v2-a0-instruments/final-20261121"
data=/home/bwwu/lc-rec/letter-a0-normal-det-20261112/releases/4c6a83d9ba42dc2fe737792759e410ef1874da76/lc_rec/letter/vendor/LETTER/data/Instruments
args=("$python" -B -m lc_rec.instruments_history_attention.compare --generation "$orig/generation" --metrics "$orig/attempt-r1/metrics" --replay-dir "$v2/cpu-replay-r1" --data-root "$data" --output "$audit/frozen-compare" --run-commit "$commit" --purpose formal --historical-export "$v2/cpu-review-export-r0" --historical-results "$history")
cd "$release"
test ! -e "$audit/frozen-compare"
printf 'start_utc='; date -u -Is
printf 'argv='; printf ' %q' "${args[@]}"; printf '\n'
sha256sum SOURCE.sha256 lc_rec/instruments_history_attention/compare.py lc_rec/shuffle_v2/independent_beauty_review.py lc_rec/beauty_history_attention/aprime_results.py lc_rec/letter/review/final_audit_20261113/external/official_cce.py
"${args[@]}" > "$audit/frozen-compare.stdout.json"
printf 'end_utc='; date -u -Is
for name in metrics.csv effects.csv cross_dataset.csv arrays.npz; do
    cmp "$orig/comparison/$name" "$audit/frozen-compare/$name"
    printf 'identical to formal comparison: %s\n' "$name"
    sha256sum "$audit/frozen-compare/$name"
done
