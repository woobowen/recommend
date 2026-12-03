#!/usr/bin/env bash
# Run on new-server. Collect original job receipts and bounded output into one staging tar.
set -euo pipefail
umask 077
root=/data/bwwu/lc-rec/beauty-llama-ed-20261203
jobs=/home/bwwu/grid-audits/sid-extensions-p0/jobs
result="$root/transport"
stage="$(mktemp -d "$result/evidence.XXXXXXXX")"
mkdir -p "$stage/runner" "$stage/runs" "$stage/snapshots"
for attempt in preflight-r0 preflight-r1 preflight-r3; do
    run="$root/$attempt"
    [[ -d "$run" ]] || continue
    dest="$stage/runs/$attempt"
    mkdir "$dest"
    for request in "$run"/letter-beauty-*.json; do
        [[ -f "$request" ]] || continue
        cp "$request" "$dest/"
    done
    if [[ -d "$run/training" ]]; then
        mkdir "$dest/training"
        find "$run/training" -maxdepth 2 -type f \( -name '*.json' -o -name '*.sha256' -o -name 'resume-cross-oracle.pt' \) -printf '%P\0' |
            tar -C "$run/training" --null -T - -cf - | tar -C "$dest/training" -xf -
    fi
    if [[ -d "$run/generation" ]]; then
        mkdir "$dest/generation"
        # Keep all original committed row streams and manifests. A failed probe
        # can leave the original final directory absent.
        find "$run/generation" -type f \( -name '*.json' -o -name '*.jsonl' \) -printf '%P\0' |
            tar -C "$run/generation" --null -T - -cf - | tar -C "$dest/generation" -xf -
    fi
    if [[ -d "$run/diagnostic" ]]; then
        cp -r "$run/diagnostic" "$dest/diagnostic"
    fi
done
for job in "$jobs"/letter-beauty-v2-ed-preflight-* "$jobs"/letter-beauty-v2-llama-ed-cpu-*; do
    [[ -f "$job/request.json" ]] || continue
    target="$stage/runner/${job##*/}"
    mkdir "$target"
    /usr/bin/python3 -I -S -B "$jobs/../scripts/runner-beauty-cbb963fab68c34cc.py" \
        query "$job" > "$target/readback.json"
    /usr/bin/python3 -B - "$target/readback.json" <<'PYTHON'
import json, sys
s = json.load(open(sys.argv[1]))
observation = s.get("workgroup_observation", {})
if (s.get("worker_alive") is not False or s.get("supervisor_alive") is not False
    or s.get("workgroup_live") is not False or observation.get("verified_empty") is not True
    or observation.get("scan_complete") is not True or observation.get("scan_errors")):
    raise SystemExit("Run must have a verified-empty job group before receipt collection")
PYTHON
    for file in request.json accepted.json attempt.json status.json cleanup.json supervisor.log work.log; do
        [[ ! -f "$job/$file" ]] || cp "$job/$file" "$target/"
    done
done
for folder in "$root"/releases/*; do
    [[ -f "$folder/SOURCE.sha256" ]] || continue
    cp "$folder/SOURCE.sha256" "$stage/snapshots/${folder##*/}.sha256"
done
archive="$stage.tgz"
tar -C "$stage" -czf "$archive" .
sha256sum "$archive"
