"""Stream closed files for this one job, with a digest for every payload. Never open a .pt for export."""
import hashlib
import json
from pathlib import Path
import tarfile
import io
import sys
from datetime import datetime,timezone
from time import time

def utc():
    return datetime.now(timezone.utc).isoformat()
job_id='ipa-formal-instruments-do-qf-42-20261212-02'
unit='grid-instruments-decoder-42-qf'
job=Path('/home/bwwu/grid-audits/sid-extensions-p0/jobs')/job_id
data=Path('/data/bwwu/ipa-eight-20261209')
out=data/'qf-recovery-20261212'/unit/'attempt-002'
known=set(sys.argv[1:])
stamp=utc()
status=json.loads((job/'status.json').read_bytes())
if status['job_id']!=job_id or json.loads((out/'job.json').read_bytes())['runner_job_id']!=job_id:
    raise ValueError('identity')
final=status['status'] in {'SUCCEEDED','FAILED','TIMED_OUT','INTERRUPTED','SUPERVISOR_ERROR','CLEANUP_UNCONFIRMED'}
files={}
def add(p,folder):
    name=folder+'/'+p.relative_to(job if folder=='runner' else out).as_posix()
    if name not in known and p.is_file() and not p.is_symlink():
        files[name]=p

for name in ['request.json','accepted.json','attempt.json']:
    add(job/name,'runner')
if final:
    for name in ['status.json','work.log','supervisor.log','cleanup.json']:
        add(job/name,'runner')
for p in out.glob('*'):
    if p.name in ['progress.json','updates.jsonl','step_starts.jsonl'] and not (
         final or (out/'route_audit.json').is_file() and p.name!='progress.json'):
        continue
    if p.suffix in ('.json','.jsonl','.claim'):
        add(p,'attempt-002')
for receipt in [*out.glob('test-*/*/result.json'),*out.glob('validation-*/validation.json')]:
    pred=Path(json.loads(receipt.read_bytes())['predictions']['path'])
    if pred.parent != receipt.parent or pred.suffix != '.jsonl':
        raise ValueError('prediction destination')
    add(receipt,'attempt-002')
    add(pred,'attempt-002')
manifest={}
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|gz',compresslevel=2) as tar:
    def emit(key,data):
        info=tarfile.TarInfo(key)
        info.size=len(data)
        info.mode=0o600
        tar.addfile(info,io.BytesIO(data))
    for key,p in sorted(files.items()):
        initial=p.stat()
        payload=p.read_bytes()
        if initial.st_size!=len(payload) or p.stat().st_mtime_ns!=initial.st_mtime_ns:
            raise RuntimeError('changed during read: '+key)
        manifest[key]=dict(source=str(p),mtime_ns=initial.st_mtime_ns,sha256=hashlib.sha256(payload).hexdigest(),bytes=len(payload))
        emit(key,payload)
    summary=dict(start=stamp,end=utc(),status=status['status'],job=job_id,terminal=final,files=manifest)
    emit('capture/'+stamp.replace(':','-')+'.json',(json.dumps(summary,indent=2)+'\n').encode())
