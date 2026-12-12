"""Export the QF-only event history. Omit the private attempt marker and unrelated jobs."""
from pathlib import Path
import hashlib,json,os
base=Path(os.environ['A'])/'raw'
path=base/'events.jsonl'
events=[]
for i,line in enumerate(path.read_bytes().splitlines(),1):
    row=json.loads(line)
    if row.get('id')=='grid-instruments-decoder-42-qf':
        row.pop('token',None)
        events.append({'line':i,'event':row})
assert [x['event']['event'] for x in events]==['dispatch','worker_exit']
assert events[1]['event']['exit_code']==1 and events[1]['event']['result'] is None
record=dict(source='ipa-72-grid-1-pu-20261210/events.jsonl (postrun-20261212 capture)',
            snapshot_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            selection='matching id, token omitted',events=events)
Path('evidence/original-events.json').write_text(json.dumps(record,indent=2)+'\n')
