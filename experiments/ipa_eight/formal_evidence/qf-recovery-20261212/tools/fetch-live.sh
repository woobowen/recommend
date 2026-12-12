#!/bin/bash
set -euo pipefail
dest=evidence/live
mkdir "$dest"
./winssh -o BatchMode=yes new-server '/usr/bin/python3 -B -' <live.py | tar xzf - -C "$dest"
python3 -B - <<'PY'
from pathlib import Path
import hashlib,json
p=Path('evidence/live')
m=json.loads((p/'manifest.json').read_bytes())
for k,f in m['files'].items():
    data=(p/k).read_bytes()
    assert hashlib.sha256(data).hexdigest()==f['sha256']
    print(k,len(data),f['lines'])
    if k.endswith('.jsonl'):
        rows=[json.loads(line) for line in data.splitlines()]
        assert len({r['user_id'] for r in rows})==len(rows)
        assert all(len(r['candidate_sid'])==10 for r in rows)
print(m['start'],json.loads((p/'progress.json').read_bytes()))
PY
