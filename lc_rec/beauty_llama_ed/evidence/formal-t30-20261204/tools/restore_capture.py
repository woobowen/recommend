import base64
import hashlib
import json
import sys
from pathlib import Path


folder = Path(sys.argv[1])
label = sys.argv[2]
capture = json.loads((folder / f'{label}.observation.json').read_bytes())
for item in capture['snapshots'].values():
    if item.get('missing'):
        continue
    if 'verified_prefix_of' in item:
        file = folder / item.pop('verified_prefix_of')
        with file.open('rb') as source:
            raw = source.read(item['size'])
    else:
        raw = (folder / item.pop('local_member')).read_bytes()
    if len(raw) != item['size'] or hashlib.sha256(raw).hexdigest() != item['sha256']:
        sys.exit(f"bad original bytes: {item['path']}")
    item['bytes_b64'] = base64.b64encode(raw).decode()
sys.stdout.buffer.write((json.dumps(capture, ensure_ascii=False) + '\n').encode())
