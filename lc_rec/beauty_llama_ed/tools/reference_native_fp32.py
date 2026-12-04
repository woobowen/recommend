"""Independent bounded native-HF4.31 FP32 decoder reference.

Uses native LlamaDecoderLayer and original LlamaAttention.forward (explicit
matmul/FP32 softmax), not the production custom decoder or its SDPA attention.
Temporarily upcasts one layer's currently loaded BF16 parameter values, retains
every original data tensor, then restores the exact references in finally.
No model-wide float conversion and no LoRA roundtrip to BF16 occur.
"""
from contextlib import contextmanager
from types import MethodType

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.models.llama.modeling_llama import LlamaAttention


@contextmanager
def upcast_current_values(module):
    originals = [(parameter, parameter.data) for parameter in module.parameters()
                 if parameter.dtype in (torch.bfloat16, torch.float16)]
    try:
        for parameter, data in originals:
            parameter.data = data.float()
        yield
    finally:
        for parameter, data in originals:
            parameter.data = data


@torch.no_grad()
def reference_full_fp32(base, ids, memory, mask):
    """Current BF16 numerical base weights upcast, saved FP32 trainables intact.

    memory is fixed caller-supplied encoder output. Recomputes cross K/V in
    FP32 from the same memory at each appropriate layer. Full-prefix only.
    Native HF attention repeats no key/value heads for this MHA LLaMA asset.
    """
    assert not base.training, "reference cannot run during training"
    assert not any(getattr(layer.self_attn.q_proj, "merged", False)
                   for layer in base.backbone.model.layers), "unmerged LoRA expected"
    device = ids.device
    batch, length = ids.shape
    positions = torch.arange(length, device=device)[None].expand(batch, -1)
    q = torch.arange(length, device=device)
    causal = (q[None, :] <= q[:, None])[None, None].expand(batch, 1, length, length)
    bias = torch.zeros(causal.shape, dtype=torch.float32, device=device).masked_fill_(~causal, -torch.inf)
    source_bias = torch.zeros((batch, 1, 1, mask.shape[-1]), dtype=torch.float32,
                              device=device).masked_fill_(~mask[:, None, None, :], -torch.inf)
    model = base.backbone.model
    with torch.autocast(device.type, enabled=False), sdpa_kernel(SDPBackend.MATH):
        state = model.embed_tokens(ids).float()
        for index, layer in enumerate(model.layers):
            old_forward = layer.self_attn.forward
            try:
                layer.self_attn.forward = MethodType(LlamaAttention.forward, layer.self_attn)
                with upcast_current_values(layer):
                    state = layer(state, attention_mask=bias, position_ids=positions,
                                  past_key_value=None, output_attentions=False, use_cache=False)[0]
            finally:
                layer.self_attn.forward = old_forward
            key = str(index)
            if key in base.cross:
                state = base.cross[key](state, memory.float(), source_bias)
        with upcast_current_values(model.norm):
            state = model.norm(state)
        return base.backbone.lm_head(state).float()


@torch.no_grad()
def fp64_linear_witness(module, inputs):
    """One projection only, CPU FP64; explicit BF16-value+FP32-LoRA reference.

    A large LLaMA MLP projection is at most ~360MB in FP64 on CPU, and only one
    such matrix is live. The returned reference is FP64. No optimizer state.
    """
    value = inputs.detach().cpu().double()
    bias = None if getattr(module, "bias", None) is None else module.bias.detach().cpu().double()
    result = torch.nn.functional.linear(value, module.weight.detach().cpu().double(), bias)
    if hasattr(module, "lora_A") and not module.disable_adapters:
        active = module.active_adapter
        if active in module.lora_A:
            result += torch.nn.functional.linear(
                torch.nn.functional.linear(value, module.lora_A[active].weight.detach().cpu().double()),
                module.lora_B[active].weight.detach().cpu().double()) * module.scaling[active]
    return result
