#!/bin/bash
set -euo pipefail
old=/data/bwwu/ipa-eight-20261209/formal-runs/ipa-72-grid-1-pu-20261210/jobs/grid-instruments-decoder-42-qf/attempt-001
./winssh new-server "cd $old && tar czf - validation-*/Normal.jsonl" | tar xzf - -C evidence/attempt-001
./winssh new-server "cd $old && sha256sum *.json *.jsonl *.log *.claim validation-*/*" > evidence/original.sha256
(cd evidence/attempt-001 && sha256sum -c ../original.sha256)
