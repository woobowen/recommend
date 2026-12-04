"""Held-out final 7B audit plus actual projected-cross batch/padding checks."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import torch
from lc_rec.beauty_llama_ed.data import Data
from lc_rec.beauty_llama_ed.inference import FixedPrefixInference
from lc_rec.beauty_llama_ed.generate import padded
from lc_rec.beauty_llama_ed.numerical_audit import audit,errors,POLICY
from lc_rec.beauty_llama_ed.state import build,load_exact
from lc_rec.beauty_llama_ed.train_config import CONFIG,config_at
from lc_rec.beauty_history_attention.identity import require,sha

torch.set_num_threads(4)
root=Path('/data/bwwu/lc-rec/beauty-llama-ed-20261203/repair-final-r3')
config=config_at(CONFIG);data=Data(config);data._evaluation_config=config['evaluation_config']
training=json.loads((root/'training/complete.json').read_text()); selected=root/'training'/training['selected_file']
require(sha(selected)==training['selected_sha256'],'heldout selection changed')
base,_=build(config,data.tokenizer,quantized=False)
payload=torch.load(selected,map_location='cpu',weights_only=True);load_exact(base,payload['trainable']);del payload
base.eval();model=FixedPrefixInference(base)
audit(model,data,root/'heldout','heldout')
users=POLICY['heldout_users'][:2]
sources=[data.tokenizer(data.test[i]['input_ids'])['input_ids'] for i in users]
targets=torch.tensor([[1,*[slot[(j*17+i)%len(slot)] for i,slot in enumerate(data.positions)]] for j in range(20)],device='cuda')
def actual(sources,left=False):
    ids,mask=padded(sources,left=left);mem=model.encode(ids,mask)
    kv={k:tuple(t.repeat_interleave(20,0) for t in entries) for k,entries in model.project_memory(mem).items()}
    return model.decode(targets.repeat(len(sources),1),mem.repeat_interleave(20,0),mask.repeat_interleave(20,0),projected=kv)[0]
with torch.no_grad():
    singles=[actual([source]) for source in sources]
    checks=[]
    for left in (False,True):
        mixed=actual(sources,left)
        for i in range(2):
            diff=errors(singles[i].double().log_softmax(-1),mixed[i*20:(i+1)*20].double().log_softmax(-1))
            require(diff['max_abs']<=POLICY['absolute_logprob_budget'],'actual projected batch/padding error')
            checks.append(dict(user=users[i],left_padding=left,logprob=diff))
(root/'heldout/actual-projected-batch-padding.json').write_text(json.dumps(dict(status='PASS',checks=checks),indent=2))
print(json.dumps(dict(status='PASS',actual_projected_cross_batch_padding=checks)),flush=True)
