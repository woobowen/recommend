from pathlib import Path as P
s=P('collect_git.py').read_text()
exec(s[:s.index('for d in')] + '''
for d in ['main','g3','ed','do']:
 for l in open(d+'.tree'):
  o,p=l.rstrip('\\n').split('\\t',1);oid=o.split()[2]
  if (d in ['main','g3'] or d=='ed' and p.startswith('5seed Results/') and not any(x in p for x in ('/attention/','/runtime_records/','/runs/','/source_snapshots/','/control/')) or d=='do' and (p.endswith('.json') and p.startswith(('GRID baseline/experiments/beauty','GRID baseline/experiments/toys')) or p=='GRID baseline/README.md' or p.startswith('GRID baseline/src/') or ('GRID SID Order/' in p or 'Beauty GRID Decoder Only/' in p) and p.endswith(('.json.gz','.ndjson','.err','.cfg','.jsonl.gz','.stdout','.stderr')))):
   if not p.endswith(('.pt','.ckpt','.docx')):sel.setdefault(oid,[]).append(d+'/'+p)
''' + s[s.index('oids=list'):])
