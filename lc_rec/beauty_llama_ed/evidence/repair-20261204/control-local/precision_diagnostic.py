"""Collect failed calibration errors without converting diagnostics to acceptance."""
import json
from pathlib import Path
import time
import torch
from lc_rec.beauty_llama_ed import numerical_audit as audit
from lc_rec.beauty_llama_ed.data import Data
from lc_rec.beauty_llama_ed.inference import StableInference
from lc_rec.beauty_llama_ed.generate import padded, beam
from lc_rec.beauty_llama_ed.state import build,load_exact
from lc_rec.beauty_llama_ed.train_config import CONFIG,config_at

root=Path('/data/bwwu/lc-rec/beauty-llama-ed-20261203')
output=root/'repair-20261204/precision-diagnostic-r2'
output.mkdir()
torch.set_num_threads(4)
config=config_at(CONFIG);data=Data(config)
training=json.loads((root/'preflight-r3/training/complete.json').read_text())
base,_=build(config,data.tokenizer,quantized=False)
payload=torch.load(root/'preflight-r3/training'/training['selected_file'],map_location='cpu',weights_only=True)
load_exact(base,payload['trainable']); del payload
base.eval();model=StableInference(base)
original_require=audit.require
failures=[]
def diagnostic_require(ok,message):
    if not ok and message.startswith('fixed-prefix probability error'):
        failures.append(message)
    else:
        original_require(ok,message)
audit.require=diagnostic_require
records=[]
with torch.no_grad():
    for idx in (0,8):
        source=data.tokenizer(data.test[idx]['input_ids'])['input_ids']
        ids,mask=padded([source])
        targets=ids.new_tensor([[slot[(lane*17+step)%len(slot)] for step,slot in enumerate(data.positions)]+[2] for lane in range(20)])
        result=audit.compare_prefix(model,ids,mask,targets,reference=True)
        result['status']='DIAGNOSTIC_ONLY'; result['user']=idx
        memory=model.encode(ids,mask).expand(20,-1,-1);wide_mask=mask.expand(20,-1)
        full_ids=torch.cat((torch.ones_like(targets[:,:1]),targets[:,:4]),1)
        fixed=model.decode(full_ids,memory,wide_mask)[0]
        future=[]
        for step in range(5):
            changed=full_ids.clone();changed[:,step+1:]=0
            actual=model.decode(changed,memory,wide_mask)[0]
            future.append(audit.errors(fixed[:,:step+1],actual[:,:step+1]))
        result['fixed_shape_future_padding']=future
        tick=time.monotonic(); uncached,_=beam(model,ids,mask,data.positions,use_cache=False)
        torch.cuda.synchronize();result['ordinary_fp32_uncached_beam_seconds']=time.monotonic()-tick
        records.append(result)
        (output/'partial.json').write_text(json.dumps(records,indent=2))
(output/'diagnostic.json').write_text(json.dumps(dict(status='DIAGNOSTIC_ONLY',results=records,failures=failures),indent=2))
print(json.dumps(dict(status='DIAGNOSTIC_ONLY',results=[{k:v for k,v in r.items() if k in ('user','comparison','fixed_shape_future_padding','ordinary_fp32_uncached_beam_seconds')} for r in records])))
