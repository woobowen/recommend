#!/usr/bin/env bash
set -euo pipefail
root=/data/bwwu/lc-rec/beauty-llama-ed-20261203/transport
source="$root/repair-evidence.20VoiDJy"
test -f "$source/runs/repair-final-r3/preflight-complete.json"
test ! -e "$root/repair-light.20VoiDJy.tgz"
tar -C "$source" --exclude='*.pt' --exclude='*.pyc' -czf "$root/repair-light.20VoiDJy.tgz" .
sha256sum "$root/repair-light.20VoiDJy.tgz"
