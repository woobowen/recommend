"""Synthetic CPU implementation checks; no research result or GPU job."""
import json
from pathlib import Path
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from lc_rec.beauty_llama_ed.model import EncoderDecoder
from lc_rec.beauty_llama_ed.inference import FixedPrefixInference
from lc_rec.beauty_llama_ed.tools.reference_native_fp32 import reference_full_fp32
from lc_rec.beauty_llama_ed.tools.beam_same_logits import audit_beam

torch.set_num_threads(1)
torch.manual_seed(73)
cfg = LlamaConfig(hidden_size=64, intermediate_size=96, num_hidden_layers=3,
                  num_attention_heads=4, vocab_size=135, max_position_embeddings=128)
base = EncoderDecoder(LlamaForCausalLM(cfg), [0,2], 64, 84, .8, precision=torch.float32).eval()
with torch.no_grad():
    for cross in base.cross.values():
        cross.output.weight.normal_(std=.03)
model = FixedPrefixInference(base)
source = torch.tensor([[1,4,6,12],[1,8,0,0]])
mask = source.ne(0)
target = torch.tensor([[1,5,9,11,3],[1,7,13,22,18]])
with torch.no_grad():
    memory = model.encode(source,mask)
    full,_ = model.decode(target,memory,mask)
    ref = reference_full_fp32(base,target,memory,mask)
    torch.testing.assert_close(full,ref,atol=2e-6,rtol=2e-6)
    for step in range(5):
        short,_=model.decode(target[:,:step+1],memory,mask)
        assert torch.equal(short,full[:,:step+1])
    try:
        model.decode(target,memory,mask,cache=True)
        raise AssertionError("retired cache was accepted")
    except ValueError:
        pass
    altered=target.clone(); altered[:,-1]=44
    assert torch.equal(full[:,:-1],model.decode(altered,memory,mask)[0][:,:-1])
    noise=source.masked_fill(~mask,77)
    assert torch.equal(memory,model.encode(noise,mask))
    logits=torch.randn(8,5,135); labels=torch.randint(0,135,(8,5))
    chosen=torch.nn.functional.cross_entropy((logits[:6]/.8).flatten(0,1),labels[:6].flatten())
    expected=-(logits[:6].double()/.8).log_softmax(-1).gather(-1,labels[:6,:,None]).mean()
    assert abs(float(chosen-expected))<2e-6
    slots=[tuple(range(4+i*30,29+i*30)) for i in range(4)]
    audit_beam(model,source,mask,slots,Path(__import__('sys').argv[1]))
print(json.dumps(dict(status='PASS',scope='synthetic CPU only',native_logit_max=float((full-ref).abs().max()),
                      self_cache='retired and rejected',tail_validation='six genuine rows only')))
