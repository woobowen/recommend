"""Extract only the pre-existing Instruments decoder baseline and its three source receipts."""
import hashlib
import json
import subprocess
from pathlib import Path
out=Path('evidence/b0')
base=Path('src/experiments/ipa_eight/formal_evidence/postrun-20261212/baseline')
source=json.loads((base/'baseline.json').read_bytes())['Instruments|decoder']
origins={}
for name in ('Normal','S2','S3a','S3b','S4'):
    data=source[name]
    assert data['checkpoint_sha256']=='6ddb6fa50101b4870176e5b0d3002bd97f3d81652b88b1d3b7a87e202f2fe2c5'
    key=data['source'].split('#')[0]
    if key not in origins:
        path=out/Path(key).name
        raw=subprocess.check_output(['git','-C','src','show',key])
        print(path,len(raw))
        path.write_bytes(raw)
        origins[key]=dict(name=path.name,sha256=hashlib.sha256(raw).hexdigest())
(out/'matching.json').write_text(json.dumps({'source_objects':origins,'historical':source},indent=2)+'\n')
