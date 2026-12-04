#!/usr/bin/env bash
set -euo pipefail
repo=/home/addaswsw/recommend-worktrees/shuffle-v2
branch=wbw-lc-rec-shuffle-v2
prefix=lc_rec/beauty_llama_ed/evidence/formal-t30-20261204
commit=${1:?expected commit}
source=${2:?prepared folder}
date -u -Is
remote_tip=$(git -C "$repo" ls-remote origin "refs/heads/$branch" | cut -f1)
[[ "$remote_tip" == "$commit" ]]
printf 'origin refs/heads/%s = %s\n' "$branch" "$remote_tip"
for item in REPORT.md INDEX.md task-user-original.txt gate/gate.json gate/web-second-review-original.txt gate/formal-authorization-original.txt \
    observations/t0.observation.json observations/t15.observation.json observations/t30.observation.json \
    observations/objects/accepted.json observations/objects/effective.json observations/work-through-t30.log \
    observations/window-analysis.json nonauthor/training.md nonauthor/control.md; do
    expected=$(sha256sum "$source/$item" | cut -d' ' -f1)
    actual=$(curl -fsSL --connect-timeout 8 --max-time 20 --retry 2 \
        "https://raw.githubusercontent.com/woobowen/recommend/$commit/$prefix/$item" | sha256sum | cut -d' ' -f1)
    [[ "$actual" == "$expected" ]]
    printf '%s  %s\n' "$actual" "$item"
done
date -u -Is
