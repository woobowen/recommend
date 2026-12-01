#!/bin/bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
commit="$(git rev-parse "${1:?fixed Git commit required}^{commit}")"
support="${2:?WSL evidence directory required}"
stage="${3:?Windows staging directory required}"
ssh=/mnt/c/Windows/System32/OpenSSH/ssh.exe
scp=/mnt/c/Windows/System32/OpenSSH/scp.exe
root=/data/bwwu/lc-rec/instruments-history-attention-20261201
mkdir -p "$support" "$stage"
export_dir="$support/export-$commit"
mkdir "$export_dir"
mapfile -t experiment < <(git ls-tree -r --name-only "$commit" lc_rec/instruments_history_attention lc_rec/beauty_history_attention |
  awk '!/\/evidence\//')
git archive "$commit" "${experiment[@]}" \
    lc_rec/letter/vendor/LETTER/LETTER-LC-Rec lc_rec/letter/scripts \
    lc_rec/letter/evidence/formal_20261111/precision_approval.json \
    lc_rec/letter/config/{author_instruments,formal_instruments_seed42,a0_evaluation_v1}.json \
    lc_rec/letter/review/final_audit_20261113/{external/official_cce.py,statistics_verify.py} \
    lc_rec/a0_beauty/{single_gpu_training,trainer_loop_patch,training_rows,zero2_partial_state,checkpoint_receipt,g3_identity}.py \
    lc_rec/a1_qwen3_06b/scripts/offline_metrics.py lc_rec/shuffle/core.py lc_rec/shuffle_v2 \
    lc_rec/shuffle/results/v2-a0-instruments/final-20261121/{arrays.npz,summary.json,metrics.csv,review-export-manifest.json} \
    lc_rec/beauty_history_attention/evidence/aprime-results-20261201/metrics.csv |
    tar -xf - -C "$export_dir"
(
    cd "$export_dir"
    find lc_rec -type f -print0 | sort -z | xargs -0 sha256sum > SOURCE.sha256
    tar -czf "$stage/$commit.tar.gz" SOURCE.sha256 lc_rec
)
sha256sum "$stage/$commit.tar.gz" > "$support/deploy-$commit.tar.sha256"
"$ssh" -T -o BatchMode=yes -o StrictHostKeyChecking=yes new-server "umask 077; mkdir -p '$root/inputs' '$root/releases'"
"$scp" -q "$(wslpath -w "$stage/$commit.tar.gz")" "new-server:$root/inputs/$commit.tar.gz"
"$ssh" -T -o BatchMode=yes -o StrictHostKeyChecking=yes new-server "umask 077; mkdir '$root/releases/$commit' && cd '$root/releases/$commit' && tar -xzf '$root/inputs/$commit.tar.gz' && sha256sum -c SOURCE.sha256" > "$support/deploy-$commit.log"
wc -l "$support/deploy-$commit.log"
