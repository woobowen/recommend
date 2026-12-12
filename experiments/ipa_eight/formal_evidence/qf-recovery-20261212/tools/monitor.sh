#!/bin/bash
set -euo pipefail
# Sampling schedule in UTC, based on the first pre-update record (18:20:02.47 UTC).
for target in 18:22:35 18:25:06 18:26:10 18:30:06 18:35:06 18:40:06 18:45:06 18:50:12; do
    delay=$(( $(date -u -d "2026-12-12 $target UTC" +%s) - $(date -u +%s) ))
    if ((delay>0)); then sleep "$delay"; fi
    bash snapshot.sh
done
