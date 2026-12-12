#!/bin/bash
set -eu
date -u
cd /data/bwwu/ipa-eight-20261209/formal-runs/ipa-72-grid-1-pu-20261210
cat gpu0-grid-share.json
python3 - <<'PY'
import os,json,subprocess
from pathlib import Path
from datetime import datetime,timezone
permit=json.load(open('gpu0-grid-share.json'))
q=json.load(open('queue.json'))
print('campaign',q['job_id'],q['updated_at'],q['gpu_admission'],q['grid_share_gpu0_uid'])
for line in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader,nounits'],text=True).splitlines():
 pid,uuid,memory=[item.strip() for item in line.split(',')]
 if uuid!=permit['gpu']: continue
 try:
  p=Path('/proc')/pid
  print(dict(pid=pid,used_mib=memory,own_process=(p.stat().st_uid==os.getuid()),matches_permit_uid=(p.stat().st_uid==permit['external_uid']),start_ticks=(p/'stat').read_text().rsplit(')',1)[1].split()[19]))
 except FileNotFoundError:
  print('ended during snapshot',pid)
PY
nvidia-smi --query-gpu=index,uuid,memory.used,memory.free,utilization.gpu --format=csv
cd /data/bwwu/ipa-eight-20261209/qf-recovery-20261212/grid-instruments-decoder-42-qf/attempt-002
cat progress.json
wc -l test-best/S4/S4.jsonl
