"""Fetch only previously uncaptured closed records and check their SHA-256 locally."""
from pathlib import Path
import subprocess
import tarfile
import hashlib
import json
import tempfile
import shutil
import sys
base=Path('evidence')
known=[f.relative_to(base).as_posix() for d in ('attempt-002','runner') for f in (base/d).rglob('*') if f.is_file()]
with tempfile.TemporaryDirectory(dir=base) as temp:
    tmp=Path(temp)
    command=['./winssh','-o','BatchMode=yes','-o','ConnectTimeout=12','new-server','/usr/bin/python3 -B - '+' '.join(known)]
    with open('collect.py','rb') as script,subprocess.Popen(command,stdin=script,stdout=subprocess.PIPE) as proc:
        with tarfile.open(fileobj=proc.stdout,mode='r|gz') as tar:
            for m in tar:
                p=tmp/m.name
                if not m.isfile() or '..' in Path(m.name).parts or Path(m.name).parts[0] not in ('attempt-002','runner','capture') or p.exists():
                    raise ValueError('invalid export member')
                p.parent.mkdir(parents=True,exist_ok=True)
                with p.open('xb') as f:
                    shutil.copyfileobj(tar.extractfile(m),f)
        proc.stdout.read()
        if proc.wait():
            raise RuntimeError('failed transfer')
    manifest,=(tmp/'capture').glob('*.json')
    record=json.loads(manifest.read_bytes())
    assert {p.relative_to(tmp).as_posix() for p in tmp.rglob('*') if p.is_file() and p!=manifest}==set(record['files'])
    for k,m in record['files'].items():
        assert (tmp/k).stat().st_size==m['bytes'] and hashlib.sha256((tmp/k).read_bytes()).hexdigest()==m['sha256']
    for p in [*[tmp/k for k in record['files']],manifest]:
        dest=base/p.relative_to(tmp)
        dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists():
            raise FileExistsError(dest)
        p.rename(dest)
    print(record['start'],record['status'],len(record['files']),sum(v['bytes'] for v in record['files'].values()),'bytes verified')
