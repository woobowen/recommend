"""Capture active status and an exact prefix of a growing prediction file for the final observation only."""
from pathlib import Path
import hashlib
from datetime import datetime, timezone
import io,json,sys,tarfile
job=Path('/home/bwwu/grid-audits/sid-extensions-p0/jobs/ipa-formal-instruments-do-qf-42-20261212-02')
out=Path('/data/bwwu/ipa-eight-20261209/qf-recovery-20261212/grid-instruments-decoder-42-qf/attempt-002')
def utc():return datetime.now(timezone.utc).isoformat()
stamp=utc()
manifest={}
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz',compresslevel=2) as archive:
    def emit(name,raw):
        item=tarfile.TarInfo(name)
        item.size=len(raw)
        item.mode=0o600
        archive.addfile(item,io.BytesIO(raw))
    def take(name,path,lines=False):
        with path.open('rb') as file:
            initial=path.stat()
            raw=file.read(initial.st_size)
        if lines and not raw.endswith(b'\n'):
            raw=raw[:raw.rfind(b'\n')+1]
        manifest[name]=dict(source=str(path),mtime_ns=initial.st_mtime_ns,source_bytes=initial.st_size,
                            bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),lines=raw.count(b'\n'))
        emit(name,raw)
        return raw
    status=json.loads(take('status.json',job/'status.json'))
    progress=json.loads(take('progress.json',out/'progress.json'))
    for name in ['work.log','supervisor.log']:
        take(name,job/name)
    if progress['phase']=='evaluation':
        cond=progress['condition']
        p=out/('test-'+progress['selection'])/cond/(cond+'.jsonl')
        if p.exists() and not (p.parent/'result.json').exists():
            take('prediction-prefix.jsonl',p,True)
    emit('manifest.json',(json.dumps(dict(start=stamp,end=utc(),files=manifest),indent=2)+'\n').encode())
