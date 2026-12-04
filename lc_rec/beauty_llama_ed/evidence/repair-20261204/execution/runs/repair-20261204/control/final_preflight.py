"""Bounded final preflight only; the accepted runner owns every child process."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('/data/bwwu/lc-rec/beauty-llama-ed-20261203')
SNAPSHOT=Path.cwd()
DEST=ROOT/'repair-final-r3'
ASSIGNMENT=Path('/data/bwwu/lc-rec/beauty-llama-ed-audit-20261203-r0/output/preflight_users.json')
CONFIG=SNAPSHOT/'lc_rec/beauty_llama_ed/config.json'
PACKAGE='lc_rec.beauty_llama_ed.'

def main():
    assert os.environ['BEAUTY_ED_SCOPE']=='preflight' and os.environ['GRID_JOB_ID']
    assert not DEST.exists(), 'preserve any existing attempt; observe original job before retry'
    DEST.mkdir()
    (DEST/'phases').mkdir()
    common=['--config',str(CONFIG),'--scope','preflight','--source-commit',SNAPSHOT.name]
    records=[]
    def run(name,module,argv,limit=1500,script=False):
        args=[sys.executable,'-B',*([] if script else ['-m']),module,*map(str,argv)]
        record=dict(phase=name,argv=args,cwd=str(SNAPSHOT),started_at=datetime.now(timezone.utc).isoformat(),
                    timeout_seconds=limit,job_id=os.environ['GRID_JOB_ID'],device=os.environ['CUDA_VISIBLE_DEVICES'])
        tick=time.monotonic()
        path=DEST/'phases'/(name+'.json')
        path.write_text(json.dumps(record,indent=2))
        with (DEST/'phases'/(name+'.log')).open('xb') as stream:
            try:
                result=subprocess.run(args,stdout=stream,stderr=subprocess.STDOUT,timeout=limit)
                record['exit_code']=result.returncode
                assert result.returncode==0, f'preflight phase failed: {name}; original log retained'
            finally:
                record['elapsed_seconds']=time.monotonic()-tick
                record['ended_at']=datetime.now(timezone.utc).isoformat()
                path.write_text(json.dumps(record,indent=2))
        records.append(record)
        print(json.dumps(record),flush=True)
    run('train1',PACKAGE+'train',[*common,'--output',DEST/'training','--attempt','1','--bounded-interrupt'])
    run('train2',PACKAGE+'train',[*common,'--output',DEST/'training','--attempt','2','--resume'])
    gen=[*common,'--output',DEST/'generation','--training',DEST/'training','--assignment',ASSIGNMENT]
    run('generate1',PACKAGE+'generate',[*gen,'--one-chunk'],1200)
    run('generate2',PACKAGE+'generate',gen,1200)
    run('metrics',PACKAGE+'independent_metrics',['--predictions',DEST/'generation','--output',DEST/'metrics',
                                             '--assignment',ASSIGNMENT],300)
    run('heldout',str(ROOT/'repair-20261204/control/final_numerical.py'),[],1800,True)
    run('selected-state',str(SNAPSHOT/'lc_rec/beauty_llama_ed/tools/export_review_state.py'),
        [DEST/'training',DEST/'selected-state'],300,True)
    (DEST/'preflight-complete.json').write_text(json.dumps(dict(status='PASS',scope='bounded final preflight',
          execution_commit=SNAPSHOT.name,formal_run_started=False,web_second_review='PENDING',phases=records),indent=2))

if __name__=='__main__':
    main()
