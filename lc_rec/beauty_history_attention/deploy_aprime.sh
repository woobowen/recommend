#!/usr/bin/env bash
set -euo pipefail
umask 077
commit="${1:?Give the full A-prime source commit}"
baseline_manifest="${2:?Give the verified local B SOURCE.sha256}"
support="${3:?Give an existing local evidence directory}"
[[ "$commit" =~ ^[a-f0-9]{40}$ ]]
test "$(git rev-parse "$commit^{commit}")" = "$commit"
test "$(sha256sum < "$baseline_manifest" | cut -d ' ' -f1)" = 34d1cb7445abb670f4e92efc127f09f585e0d67f8841e09d232e3c07855d3cdd
root=/data/bwwu/lc-rec/beauty-history-attention-20261127
snapshot="$root/aprime-releases/$commit"
wstage=$(mktemp -d /mnt/c/Users/lenovo/AppData/Local/Temp/beauty-aprime.XXXXXX)
printf '%s\n' "$wstage" > "$support/windows-stage-$commit.txt"
export_dir="$support/export-$commit"
mkdir "$export_dir"
mapfile -t members < <(cut -c67- "$baseline_manifest")
git archive "$commit" "${members[@]}" \
    lc_rec/beauty_history_attention/{aprime_preflight.py,aprime_results.py,policy.py,deploy_aprime.sh} \
    lc_rec/shuffle_v2/a0_beauty_letter_aprime.json \
    lc_rec/shuffle/results/v2-a0-beauty-letter/final-r0/metrics.csv |
    tar -xf - -C "$export_dir"
(
    cd "$export_dir"
    find lc_rec -type f -print0 | sort -z | xargs -0 sha256sum > SOURCE.sha256
    tar -czf "$wstage/$commit.tar.gz" SOURCE.sha256 lc_rec
)
tar_sha=$(sha256sum < "$wstage/$commit.tar.gz" | cut -d ' ' -f1)
printf '%s\n' "$tar_sha" > "$support/deploy-$commit.tar.sha256"
ssh=/mnt/c/Windows/System32/OpenSSH/ssh.exe
scp=/mnt/c/Windows/System32/OpenSSH/scp.exe
"$ssh" -T -o BatchMode=yes -o StrictHostKeyChecking=yes new-server \
    "umask 077; mkdir -p '$root/aprime-releases'; mkdir '$root/aprime-input-$commit'"
"$scp" -q "$(wslpath -w "$wstage/$commit.tar.gz")" "new-server:$root/aprime-input-$commit/source.tar.gz"
"$ssh" -T -o BatchMode=yes -o StrictHostKeyChecking=yes new-server \
    "set -eu; umask 077; cd '$root/aprime-input-$commit'; echo '$tar_sha  source.tar.gz' | sha256sum -c -; mkdir '$snapshot'; cd '$snapshot'; tar -xzf '$root/aprime-input-$commit/source.tar.gz'; sha256sum -c SOURCE.sha256; chmod -R a-w '$snapshot'" \
    > "$support/deploy-$commit.log"
wc -l "$support/deploy-$commit.log"
