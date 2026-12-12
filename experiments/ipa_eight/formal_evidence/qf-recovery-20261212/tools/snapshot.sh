#!/bin/bash
set -eo pipefail
name=evidence/monitor/$(date -u +%Y%m%dT%H%M%SZ).json
./winssh -o BatchMode=yes -o ConnectTimeout=12 new-server '/usr/bin/python3 -B -' < observe.py > "$name"
python3 - "$name" <<'PY'
import sys,json
d=json.load(open(sys.argv[1]))
print(d['utc'],d['seconds_from_555'],d['runner']['status'],d['runner']['supervisor_alive'],d['runner']['worker_alive'],list(d['processes']))
print(d['devices'],d['gpu_apps'])
print('errors',d['errors'],d['exit'],d['progress']['phase'],d['progress']['step'],len(d['conditions']))
print(d['last_update'])
print('replay-555',(d['replay'] or {}).get('max_delta'))
print([(k.split('attempt-002/')[-1],v['bytes']) for k,v in d['files'].items() if k.endswith('.jsonl')][-5:])
PY
