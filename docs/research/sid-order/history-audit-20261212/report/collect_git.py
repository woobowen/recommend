import subprocess as sp,pathlib as pl
from pathlib import Path as P
repo='../.audit-20261212/publication'
git=['git','-C',repo,'-c','gc.auto=0','-c','maintenance.auto=false']
sel={}
for d in ['ll','do','ed']:
 for l in open(d+'.tree'):
  o,p=l.rstrip('\n').split('\t',1);oid=o.split()[2]
  if (d=='ll' and p.startswith(('lc_rec/beauty_history_attention/','lc_rec/instruments_history_attention/'))) or (d=='do' and p.startswith(('Baseline Results/GRID SID Order/','Baseline Results/Beauty GRID Decoder Only/','Baseline Results/Instruments GRID Qwen/'))) or (d=='ed' and p.startswith(('5seed Results/delivery/source_snapshots/','5seed Results/delivery/runtime_records/','5seed Results/delivery/control/','5seed Results/runs/')) and '/mlp/' not in p):
   if p.endswith(('.py','.yaml','.yml','.log','.json','.txt','.md','.csv','.sh','.tsv','.jsonl','.toml','.lock','.gz','.out','.patch','.diff')):
    sel.setdefault(oid,[]).append(d+'/'+p)
oids=list(sel)
for i in range(0,len(oids),400):
 ids=oids[i:i+400]
 def batch(mode):
  return sp.check_output([*git,'cat-file',mode],input=('\n'.join(ids)+'\n').encode()).splitlines()
 q=[(o+' missing').encode() for o in ids]
 missing=[l.split()[0].decode() for l in q if b'missing' in l]
 print(i,len(oids),len(missing),flush=True)
 if missing: sp.run([*git,'fetch','--quiet','--no-tags','--no-write-fetch-head','origin',*missing],check=True)
 proc=sp.Popen([*git,'cat-file','--batch'],stdin=sp.PIPE,stdout=sp.PIPE)
 for oid in ids:
  proc.stdin.write((oid+'\n').encode());proc.stdin.flush(); h=proc.stdout.readline();n=int(h.split()[2]);b=proc.stdout.read(n);assert proc.stdout.read(1)==b'\n'
  for name in sel[oid]:
   p=P(name);p.parent.mkdir(exist_ok=True,parents=True);p.write_bytes(b)
 proc.stdin.close();assert proc.wait()==0
