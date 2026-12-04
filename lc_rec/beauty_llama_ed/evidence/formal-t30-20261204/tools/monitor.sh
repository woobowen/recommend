#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "$0")/.."
export TZ=America/New_York
ssh=/mnt/c/Windows/System32/OpenSSH/ssh.exe
first=$(jq -r '.snapshots["work.log"].bytes_b64 | @base64d' raw/t0.capture.json |
    sed -n '/^{"event": "update"/p' | jq -sr '.[0].utc | floor')
for point in t15 t30; do
    case "$point" in
        t15) offset=900 ;;
        t30) offset=1835 ;;
    esac
    target=$((first + offset))
    wait_s=$((target - $(date +%s)))
    printf 'Scheduled %s for %s\n' "$point" "$(date -d "@$target" -Ins)"
    if (( wait_s > 0 )); then sleep "$wait_s"; fi
    if [[ -s raw/$point.capture.json ]]; then
        printf 'Refusing to overwrite %s\n' "$point" >&2
        exit 1
    fi
    date -Ins > "raw/$point.local-start.txt"
    if timeout 50s "$ssh" -T -o BatchMode=yes -o ConnectTimeout=12 new-server "/usr/bin/python3 -B - $point" \
        < tools/observe_remote.py > "raw/$point.capture.json" 2> "raw/$point.capture.stderr"; then
        jq -e --arg point "$point" '.label == $point and .snapshots["work.log"].size > 0' "raw/$point.capture.json" >/dev/null
        printf 'Captured %s %s\n' "$point" "$(jq -r .cutoff_started_at "raw/$point.capture.json")"
    else
        result=$?
        printf 'Capture %s failed with exit %s; preserve both streams and reconnect to the same job.\n' "$point" "$result" >&2
        exit "$result"
    fi
    date -Ins > "raw/$point.local-end.txt"
done
