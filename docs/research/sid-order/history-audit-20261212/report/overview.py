"""Render the 21 rows of the overview from the audited, unrounded records."""
import csv
from pathlib import Path
assets=list(csv.DictReader(Path('report/grid-assets.csv').open()))
values={(r['unit'],r['condition']):r for r in csv.DictReader(Path('report/grid-values.csv').open())}
def key(a):
 unit=a['unit']
 d,tail=unit.split('-',1)
 m,s=tail.rsplit('-',1)
 return (int(s),['beauty','toys','instruments'].index(d),['ed','causal-ed','decoder'].index(m))
for a in sorted(assets,key=key):
 s,d,m=key(a);unit=a['unit']
 cells=[['Beauty','Toys','原生 Instruments'][d]+' '+'ECD'[m]+' '+str(s),a['best']+'/'+a['last']]
 for mode in ['Normal','S2','S3a','S3b','S4']:
  v=values.get((unit,mode))
  cell='—' if v is None else f"{float(v['recall@5']):.6f}"+('' if mode=='Normal' else f" ({float(v['fraction_change_recall@5']):+.2%})")
  cells.append(cell)
 cells.append(('轴回执' if s==42 else '清单')+('、候选×2' if m==0 and s==42 and d!=1 else ''))
 print('|'+'|'.join(cells)+'|')
