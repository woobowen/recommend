"""Compare GitHub ref, tree and chosen raw bodies with Git and the execution manifest."""
import datetime, subprocess, json, hashlib, sys, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
def git(*args):
    return subprocess.check_output(['git','-C','src',*args])
def api(path,raw=False):
    accept = 'application/vnd.github.raw+json' if raw else 'application/vnd.github+json'
    for attempt in range(3):
        try:
            return subprocess.check_output(['gh','api','-H',f'Accept: {accept}','repos/woobowen/recommend/'+path])
        except subprocess.CalledProcessError:
            if attempt == 2:
                raise
            time.sleep(2)
rev=git('rev-parse','HEAD').decode().strip()
deployment=json.load(open('evidence/deploy.json'))
tree=git('rev-parse',rev+'^{tree}').decode().strip()
remote=git('ls-remote','origin','refs/heads/wbw-sid-order').decode().split()[0]
actual=json.loads(api('git/ref/heads/wbw-sid-order'))['object']['sha']
assert rev==remote==actual and tree==json.loads(api('git/commits/'+rev))['tree']['sha']
files=git('diff','--name-only',rev+'^',rev).decode().splitlines()
prefix='experiments/ipa_eight/'
files=sorted(set(files+[prefix+f for f in ('grid_route.py','formal_grid.py','probe.py','objective.py','qf_recovery.py','qf_submit.py','qf_diagnose.py','config.py','formal_grid_axes/instruments.json','grid_sources/native_decoder.py')] + ['tools/sid-extensions-prep/runner.py','experiments/experiment_e/runtime.py']))
def verify(p):
    data=api('contents/'+p+'?ref='+rev,True)
    sha=hashlib.sha256(data).hexdigest()
    assert data == git('show',rev+':'+p),p
    if p in deployment['sources']:
        assert deployment['sources'][p]==sha,p
    return dict(path=p,bytes=len(data),sha256=sha,in_deployment=p in deployment['sources'])
with ThreadPoolExecutor(max_workers=4) as pool:
    checked=list(pool.map(verify,files))
doc=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),repository='woobowen/recommend',branch='wbw-sid-order',
         github_ref=actual,git_remote=remote,tree=tree,commit=rev,deployment_commit=deployment['commit'],files=checked)
Path(sys.argv[1]).write_text(json.dumps(doc,indent=2)+'\n')
print(rev,len(checked),'files checked')
