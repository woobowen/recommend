#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ssh=/mnt/c/Windows/System32/OpenSSH/ssh.exe
remote_tmp=/tmp/letter-beauty-ed-audit-20261207.FHu1ik
formal=/data/bwwu/lc-rec/beauty-llama-ed-20261203/formal-20261204
beauty=/home/bwwu/grid-audits/sid-extensions-p0/transfers/letter-a0-beauty-author-8d0154e28de3/Beauty
replay=/data/bwwu/lc-rec/letter-shuffle-v2-beauty/cpu-replay-r3
"$ssh" -T -o BatchMode=yes -o ConnectTimeout=10 new-server "/usr/bin/python3 -B - '$formal' '$beauty' '$replay' '$remote_tmp/evidence'" < "$here/capture_predictions.py"
