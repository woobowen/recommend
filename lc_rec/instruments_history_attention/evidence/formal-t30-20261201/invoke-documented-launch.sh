#!/usr/bin/env bash
# Invoke the approved executable and arguments from the frozen FORMAL_LAUNCH.md.
set -euo pipefail
root=/data/bwwu/lc-rec/instruments-history-attention-20261201
commit=6a80a381b867ccfc1faada494edb01af48bedbc2
plan="$root/inputs/plan-$commit.json"
plan_sha=aa730d107b9c273d133cc06977f953ef3fb52950eb9b0e6477c66cbb8c2601ea
authorization="$root/inputs/authorization-instruments-b-formal-20261201.json"
auth_sha=473b08ddf4a3a8265bcdc94fb0d1ab0a46e4e08535e3b09c1ca811e0ff5684a2
python=/data/bwwu/envs/letter-20261110/bin/python
output="$root/formal-b-letter-instruments-20261201"
jobs=/home/bwwu/grid-audits/sid-extensions-p0/jobs
cd "$root/inputs"
sha256sum -c approval-files-instruments-b-formal-20261201.sha256
cd "$root/releases/$commit"
entry=("$python" -B -m lc_rec.instruments_history_attention.formal)
args=(--attempt 1 --plan "$plan" --plan-sha256 "$plan_sha"
      --formal-authorization "$authorization" --formal-authorization-sha256 "$auth_sha")
date -Is
printf 'host=%s uid=%s workdir=%s\n' "$(hostname)" "$(id -u)" "$PWD"
test -w "$root" && test -w "$root/inputs"
shopt -s nullglob
prior=("$jobs"/letter-instruments-history-b-formal-20261201-r* "$root"/inputs/letter-instruments-history-b-formal-20261201-r*.json)
"${entry[@]}" observe --attempt 1
if (( ${#prior[@]} > 0 )) || [[ -e "$output" ]]; then
    printf 'A formal record or output now exists. Query the original job through a separate connection.\n' >&2
    exit 17
fi
printf 'Existing GPU 1 locks visible to this account:\n'
lslocks --noheadings --notruncate --output PID,TYPE,PATH | awk '$NF ~ /\/gpu-1\.lock$/ {print; matched=1} END {if (matched) exit 18}'
printf 'ARGV'; printf ' %q' "${entry[@]}" gate "${args[@]}"; printf '\n'
"${entry[@]}" gate "${args[@]}"
date -Is
printf 'ARGV'; printf ' %q' "${entry[@]}" submit "${args[@]}"; printf '\n'
"${entry[@]}" submit "${args[@]}"
date -Is
printf 'ARGV'; printf ' %q' "${entry[@]}" observe --attempt 1; printf '\n'
"${entry[@]}" observe --attempt 1
date -Is
