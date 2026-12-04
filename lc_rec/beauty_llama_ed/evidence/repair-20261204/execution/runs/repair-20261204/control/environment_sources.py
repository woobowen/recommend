"""Read actual installed-version source files without a CUDA context."""
import os
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
import hashlib,importlib,importlib.metadata,json,shutil,sys
from pathlib import Path
out=Path('/data/bwwu/lc-rec/beauty-llama-ed-20261203/repair-20261204/installed-source-final')
out.mkdir(exist_ok=False)
modules=['transformers.models.llama.modeling_llama','transformers.generation.beam_search',
 'transformers.generation.utils','peft.tuners.lora','bitsandbytes.autograd._functions']
records={}
for name in modules:
 m=importlib.import_module(name);p=Path(m.__file__).resolve();b=p.read_bytes();dest=out/(name+'.py');dest.write_bytes(b)
 records[name]=dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest(),stored_as=dest.name)
import torch
assert not torch.cuda.is_initialized()
record=dict(status='PASS_INSTALLED_SOURCE_CAPTURE',python=sys.executable,versions={p:importlib.metadata.version(p)
 for p in ('torch','transformers','peft','bitsandbytes')},files=records,cuda_initialized=torch.cuda.is_initialized())
(out/'identity.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record,indent=2))
