"""Read public release metadata only, no downloads or credentials."""
import json,sys,time,urllib.request,urllib.error,platform
from pathlib import Path
root='https://api.github.com/repos/woobowen/recommend/releases/tags/'
tags=('justin-research-delivery-20261121','instruments-grid-baseline-20261125','instruments-grid-seeds43-44-20261208','grid-decoder-only-beauty-20261128','grid-sid-order-20261202','grid-sid-order-followup-20261204','letter-instruments-llama-b-final-results-review-20261203')
start=time.monotonic()
out={}
for tag in tags:
 try:
  with urllib.request.urlopen(root+tag,timeout=15) as f:
   r=json.load(f)
   out[tag]={'status':f.status,'id':r['id'],'matched_tag':r['tag_name']==tag,'assets':[{k:a.get(k) for k in ['id','name','size','state','digest','browser_download_url']} for a in r['assets'] if not any(v in a['name'] for v in ('mlp','attention','sports'))]}
 except Exception as e:out[tag]={'error':str(e)}
print(json.dumps(dict(seconds=time.monotonic()-start,python=platform.python_version(),api=root,release_metadata=out),indent=2))
