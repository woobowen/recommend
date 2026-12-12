"""Bind the two worker versions to the source actually captured on new-server."""
from pathlib import Path
import json
import hashlib
import subprocess
import datetime

evidence=Path('evidence')
deploy=json.loads((evidence/'deploy.json').read_bytes())
new=deploy['commit']
old=json.loads((evidence/'attempt-001/effective.json').read_bytes())['source_commit']
old_root=json.loads((evidence/'attempt-001/identity.json').read_bytes())['cwd']
def git(*args):
    return subprocess.check_output(['git','-C','src',*args])
def fetch(script):
    return subprocess.check_output(['./winssh','-o','BatchMode=yes','new-server',script])
pair={}
for rev,root in [(old,old_root),(new,deploy['release_physical'])]:
    receipt=fetch(f'cd {root} && sha256sum --quiet -c SOURCE.sha256 && cat SOURCE.sha256')
    manifest=dict(line.split('  ',1)[::-1] for line in receipt.decode().splitlines())
    (evidence/f'source-{rev}.sha256').write_bytes(receipt)
    if rev==new:
        assert manifest==deploy['sources']
    for rel,expected in manifest.items():
        assert hashlib.sha256(git('show',rev+':'+rel)).hexdigest()==expected,rel
    pair[rev]=manifest
    print(rev,len(manifest),'match')
prefix='experiments/ipa_eight/'
files='formal_grid.py grid_route.py probe.py objective.py config.py grid_units.json grid_axes.json formal_grid_axes/instruments.json grid_sources/native_decoder.py grid_sources/instruments-decoder-42-config.yaml grid_sources/native_causal.py lifecycle/compile_workers.py'.split()
common=[prefix+p for p in files]+[f'experiments/experiment_e/{n}' for n in ['grid.json','runtime.py','objective.py','grid_route.py']]
common+=[p for p in pair[new] if p.startswith('experiments/experiment_e/grid_native/')]
different=sorted(p for p in common if pair[new][p]!=pair[old][p])
assert different==[prefix+n for n in ['formal_grid.py','grid_route.py','probe.py']]
chain=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),before=old,after=new,
           branch='wbw-sid-order',old_root=old_root,new_root=deploy['release_physical'],
           matched_files={k:len(v) for k,v in pair.items()},compared=sorted(common),changed=different)
(evidence/'source-comparison.json').write_text(json.dumps(chain,indent=2)+'\n')
(evidence/'repair.diff').write_bytes(git('diff',old,new,'--',*different))
(evidence/'code-change.diff').write_bytes(git('diff',new+'^',new))
print(len(common),different)
