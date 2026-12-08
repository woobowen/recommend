import json, os, signal, subprocess, time
from pathlib import Path
root=Path('/home/jcy/GRID_wmh_Qwen_TIGER_20261009/experiments/strict_shuffle2_20261207')
group=977048
assert json.loads((root/'attempt-v3/status.json').read_text())['pid']==group
members={int(p): (int(g),s) for p,g,s in (line.split() for line in subprocess.check_output(['ps','-s',str(group),'-o','pid=,pgid=,stat='],text=True).splitlines())}
assert members.keys()=={977048,978627,978628}
for pid,(pgid,state) in members.items():
 assert pgid==group and state.startswith('T')
 argv=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
 assert any(str(root/'attempt-v3').encode() in arg for arg in argv)
 assert any(str(root/'source-v3').encode() in arg for arg in argv)
 for sig in (signal.SIGTERM,):
  status=dict(line.split(':',1) for line in Path(f'/proc/{pid}/status').read_text().splitlines() if ':' in line)
  assert not int(status['SigCgt'].strip(),16) & (1 << (sig-1))
os.killpg(group,signal.SIGTERM)
os.killpg(group,signal.SIGCONT)
for _ in range(15):
 if all(not Path(f'/proc/{p}/cmdline').exists() or not Path(f'/proc/{p}/cmdline').read_bytes() for p in members):
  break
 time.sleep(1)
print(subprocess.run(['ps','-s',str(group),'-o','pid,pgid,stat'],text=True,capture_output=True).stdout)
print(subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.used','--format=csv,noheader'],text=True))
print(subprocess.check_output(['date','-Iseconds'],text=True))
