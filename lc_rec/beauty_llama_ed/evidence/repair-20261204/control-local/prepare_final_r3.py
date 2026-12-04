import json,subprocess
from pathlib import Path
s=Path('/home/addaswsw/recommend-support/beauty-ed-repair-20261204/control')
sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd='/home/addaswsw/recommend-worktrees/shuffle-v2',text=True).strip()
root='/data/bwwu/lc-rec/beauty-llama-ed-20261203'
snap=root+'/releases/'+sha
p=s/'calibration-r3.json';d=json.loads(p.read_text());old=d['cwd'];d['cwd']=snap;d['job_id']='letter-beauty-v2-ed-repair-calibration-r3-audit';d['argv']=[x.replace('calibration-r3','calibration-r3-audit') for x in d['argv']];d['files']=[x.replace(old,snap) for x in d['files']];(s/'calibration-r3-audit.json').write_text(json.dumps(d,indent=2)+'\n')
d=json.loads((s/'final.json').read_text());d['cwd']=snap;d['files']=[x.replace(old,snap) for x in d['files']];(s/'final.json').write_text(json.dumps(d,indent=2)+'\n')
(s/'execution-identity.json').write_text(json.dumps(dict(execution_commit=sha,server_snapshot=snap,round=3,scorer_reference_corrected=True),indent=2)+'\n')
print(sha)
