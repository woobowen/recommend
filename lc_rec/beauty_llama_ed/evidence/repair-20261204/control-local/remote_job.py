"""Bounded repair diagnostics using the existing verified Beauty runner only."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path('/data/bwwu/lc-rec/beauty-llama-ed-20261203')
JOBS = Path('/home/bwwu/grid-audits/sid-extensions-p0/jobs')
RUNNER = JOBS.parent/'scripts/runner-beauty-cbb963fab68c34cc.py'
RUNNER_SHA = 'cbb963fab68c34cc977653afc46f260e7ede962cb4a8f105458331a0e0e19a75'
def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('spec', type=Path)
    p.add_argument('--submit', action='store_true')
    a = p.parse_args()
    s = json.loads(a.spec.read_text())
    assert sha(RUNNER) == RUNNER_SHA
    original = json.loads((ROOT/'preflight-r3/letter-beauty-v2-ed-preflight-r3-diagnose-r1.json').read_text())
    req = {k:v for k,v in original.items() if k not in ('inputs','argv','job_id','cwd','timeout_seconds')}
    req.update({k:s[k] for k in ('argv','job_id','cwd','timeout_seconds')})
    assert req['job_id'].startswith('letter-beauty-v2-ed-repair-')
    assert 0 < req['timeout_seconds'] <= 3600
    req['env']['CUDA_VISIBLE_DEVICES'] = 'GPU-59cac3bd-3645-668b-79c8-839e0d878893'
    req['inputs'] = [{'path':str(Path(f)), 'sha256':sha(Path(f))} for f in s['files']]
    target = a.spec.with_suffix('.request.json')
    if target.exists():
        assert json.loads(target.read_text()) == req
    else:
        target.write_text(json.dumps(req, indent=2)+'\n')
    if a.submit:
        subprocess.run(['/usr/bin/python3','-I','-S','-B',str(RUNNER),'submit',str(JOBS),str(target)],check=True)
    else:
        print(json.dumps(req,indent=2))
if __name__ == '__main__':
    main()
