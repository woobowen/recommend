"""Extract the complete pilot test prefix from a verified previous GRID export."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile

here=Path(__file__).resolve().parent
archive=Path(sys.argv[1])
with zipfile.ZipFile(archive) as z:
    provenance={'source':archive.name,'sha256':hashlib.sha256(archive.read_bytes()).hexdigest(),'members':{}}
    for d in ('beauty','toys','instruments'):
        axis=json.loads((here.parent/f'ipa_eight/formal_grid_axes/{d}.json').read_text())['test_axis']
        name='predictions/grid/axes/'+axis['identity']+'.jsonl'
        raw=z.read(name)
        assert hashlib.sha256(raw).hexdigest()==axis['identity']
        lines=raw.splitlines(True)
        assert len(lines)==axis['users']
        prefix=b''.join(lines[:1024])
        (here/'history'/d/'test-prefix.jsonl').write_bytes(prefix)
        provenance['members'][d]=dict(name=name,total=len(lines),start=0,stop_exclusive=1024,
                                      prefix_sha256=hashlib.sha256(prefix).hexdigest())
    (here/'history/prefix-source.json').write_text(json.dumps(provenance,indent=2)+'\n')
