"""Remote read-only samples for the one detached QF worker, also after terminal state."""
import json
from datetime import datetime,timezone
from pathlib import Path
import os
import subprocess
import time

root = Path('/home/bwwu/grid-audits/sid-extensions-p0')
job = root/'jobs/ipa-formal-instruments-do-qf-42-20261212-02'
out = Path('/data/bwwu/ipa-eight-20261209/qf-recovery-20261212/grid-instruments-decoder-42-qf/attempt-002')
runner = root/'scripts/runner-ipa-formal-ca171be788212a16.py'
def cmd(*argv):
    return subprocess.run(argv, text=True, capture_output=True, timeout=20, check=True).stdout
def read(p):
    return json.loads(p.read_bytes()) if p.exists() else None
def tail(p,n):
    return cmd('tail','-n',str(n),p) if p.exists() else None
def snap():
    stamp = datetime.now(timezone.utc).isoformat()
    ticks = time.monotonic_ns()
    status=json.loads(cmd('/usr/bin/python3','-I','-S','-B',runner,'query',job))
    worker=read(out/'worker.json')
    pids=[status[k]['pid'] for k in ('supervisor','worker') if status.get(k)]
    if worker:
        pids.append(worker['pid'])
    files={}
    for path in [job/'work.log',job/'supervisor.log',job/'status.json',*sorted(out.rglob('*'))]:
        if path.is_file():
            s=path.stat()
            files[str(path)]={'bytes':s.st_size,'mtime_ns':s.st_mtime_ns}
    starts=out/'step_starts.jsonl'
    first=json.loads(cmd('head','-n','1',starts)) if starts.exists() and starts.stat().st_size else None
    procs={}
    for pid in pids:
        p=Path('/proc')/str(pid)
        try:
            if p.stat().st_uid != os.getuid():
                continue
            argv=(p/'cmdline').read_bytes().replace(b'\0',b' ').decode()
            if job.name not in argv and 'experiments.ipa_eight.qf_recovery' not in argv and str(out) not in argv:
                continue
            procs[pid]=dict(argv=argv,cwd=os.readlink(p/'cwd'),stat=(p/'stat').read_text(),
                            fds=[os.readlink(p/'fd'/str(i)) for i in range(3)],
                            locks=[os.readlink(x) for x in (p/'fd').iterdir()
                                  if x.exists() and os.readlink(x).endswith('.lock')])
        except (PermissionError, FileNotFoundError,ProcessLookupError):
            continue
    return dict(utc=stamp, monotonic_ns=ticks,
                seconds_from_555=(ticks-first['start_monotonic_ns'])/1e9 if first else None,
                first_start=first, runner=status, processes=procs,
                devices=cmd('nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu','--format=csv'),
                gpu_apps=cmd('nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv'),
                space=cmd('df','-h',out,job),files=files, progress=read(out/'progress.json'),
                last_update=tail(out/'updates.jsonl',1),last_start=tail(starts,1),
                errors=[s for s in (job/'work.log').read_text(errors='replace').splitlines()
                        if any(w in s.lower() for w in ('traceback','out of memory','error:','nan','infinity','oom:'))],
                work_tail=tail(job/'work.log',3),exit=read(out/'exit.json'),
                replay=read(out/'replay-555.json'),validation=read(out/'validation-000600/validation.json'),
                conditions={str(p.relative_to(out)):read(p)['metrics'] for p in out.glob('test-*/*/result.json')})
if __name__ == '__main__':
    print(json.dumps(snap(),indent=2,allow_nan=False))
