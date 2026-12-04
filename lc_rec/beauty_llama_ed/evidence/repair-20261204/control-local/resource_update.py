"""CPU-only resource extrapolation, final preflight receipts required."""
from datetime import datetime,timezone
import hashlib,json,os
from pathlib import Path
import subprocess,sys,time
root=Path('/data/bwwu/lc-rec/beauty-llama-ed-20261203')
dest=root/'repair-final-r3'
snapshot=Path.cwd()
args=[sys.executable,'-B','-m','lc_rec.beauty_llama_ed.tools.extrapolate',
 '--cpu-audit','/data/bwwu/lc-rec/beauty-llama-ed-audit-20261203-resume/output/summary.json',
 '--training',str(dest/'training'),'--train-log',str(dest/'phases/train1.log'),str(dest/'phases/train2.log'),
 '--generation',str(dest/'generation'),'--generation-warmup-users','0','734',
 '--generation-log',str(dest/'phases/generate1.log'),str(dest/'phases/generate2.log'),
 '--metrics',str(dest/'metrics/summary.json'),
 '--comparison-fixture','/data/bwwu/lc-rec/beauty-llama-ed-compare-fixture-20261203-r0/fixture-output/summary.json',
 '--output',str(dest/'resource-envelope.json')]
assert not (dest/'resource-execution.json').exists()
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
tick=time.monotonic()
record=dict(argv=args,cwd=str(snapshot),started_at=datetime.now(timezone.utc).isoformat(),
            gpu_visible='',source_commit=snapshot.name,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
with (dest/'resource-update.log').open('xb') as log:
 result=subprocess.run(args,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=300)
record.update(exit_code=result.returncode,elapsed_seconds=time.monotonic()-tick,ended_at=datetime.now(timezone.utc).isoformat())
(dest/'resource-execution.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record),flush=True)
assert result.returncode==0
r=json.loads((dest/'resource-envelope.json').read_text())
limits=json.loads((snapshot/'lc_rec/beauty_llama_ed/formal_limits.json').read_text())
checks=dict(train_suggested_within_stage=r['suggested_hard_limits']['train_seconds']<=limits['train_seconds'],
  generation_suggested_within_stage=r['suggested_hard_limits']['generation_seconds']<=limits['generation_seconds'],
  train_within_runner=r['suggested_hard_limits']['train_seconds']<=limits['train_job_seconds'],
  evaluation_within_runner=(r['suggested_hard_limits']['generation_seconds']+limits['metrics_seconds']+
                           limits['comparison_seconds'])<=limits['evaluation_job_seconds'],
  disk_reserve_within_entry=r['suggested_hard_limits']['minimum_free_bytes']<=limits['minimum_free_bytes'])
(dest/'resource-caps-check.json').write_text(json.dumps(dict(status='PASS' if all(checks.values()) else 'PARTIAL',
        checks=checks,unchanged_limits=limits,estimates=r['estimate_seconds'],suggested=r['suggested_hard_limits'],
        note='Small-window planning estimate, not full-run timing guarantee. No formal submission.'),indent=2)+'\n')
