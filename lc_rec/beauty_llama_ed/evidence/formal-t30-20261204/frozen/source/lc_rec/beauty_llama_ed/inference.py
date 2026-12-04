"""Production inference arithmetic: current BF16 base values, FP32 decoder.

No extra parameters or second persistent base. Only one projection matrix is
temporarily upcast. Training retains the existing int8/BF16 execution.
"""
import math
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
from lc_rec.beauty_history_attention.identity import require


def linear(module, value):
    result = F.linear(value, module.weight.float(),
                      None if getattr(module, "bias", None) is None else module.bias.float())
    if hasattr(module, "lora_A") and not module.disable_adapters:
        active = module.active_adapter
        if active in module.lora_A:
            result = result + F.linear(F.linear(value, module.lora_A[active].weight),
                                        module.lora_B[active].weight) * module.scaling[active]
    return result


def norm(module, value):
    return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + module.variance_epsilon) * module.weight.float()


class StableInference:
    def __init__(self, base):
        require(not base.training, "stable inference requires eval mode")
        require(not any(getattr(l.self_attn.q_proj, "merged", False) for l in base.backbone.model.layers),
                "merged LoRA is not supported")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.base = base

    @torch.no_grad()
    def encode(self, ids, mask):
        # One canonical valid source per call. Padding and other users cannot
        # select a different encoder arithmetic shape for this user's memory.
        output = torch.zeros((*ids.shape, self.base.backbone.config.hidden_size),
                             device=ids.device, dtype=self.base.precision)
        for i in range(ids.shape[0]):
            valid = ids[i, mask[i]].unsqueeze(0)
            require(valid.shape[1] > 0, "empty source")
            with torch.autocast(ids.device.type, dtype=torch.bfloat16):
                memory = self.base.encode(valid, torch.ones_like(valid, dtype=torch.bool))
            output[i, mask[i]] = memory[0]
        return output

    @torch.no_grad()
    def project_memory(self, memory):
        with torch.autocast(memory.device.type, enabled=False):
            return self.base.project_memory(memory.float())

    @torch.no_grad()
    def decode(self, decoder_ids, memory, source_mask, *, past=None, projected=None, cache=False):
        require(not self.base.training, "inference adapter cannot train")
        with torch.autocast(memory.device.type, enabled=False), sdpa_kernel(SDPBackend.MATH):
            model = self.base.backbone.model
            b, qlen = decoder_ids.shape
            seen = 0 if past is None else past[0][0].shape[2]
            pos = torch.arange(seen, seen+qlen, device=decoder_ids.device)[None].expand(b, -1)
            keys = torch.arange(seen+qlen, device=decoder_ids.device)
            bias = torch.zeros((1, 1, qlen, seen+qlen), device=memory.device).masked_fill_(
                ~(keys <= pos[0, :, None])[None, None], -torch.inf)
            source_bias = torch.zeros_like(source_mask[:, None, None, :], dtype=torch.float32).masked_fill_(
                ~source_mask[:, None, None, :], -torch.inf)
            state = model.embed_tokens(decoder_ids).float()
            saved = []
            for i, layer in enumerate(model.layers):
                att = layer.self_attn
                hidden = norm(layer.input_layernorm, state)
                q, k, v = (linear(proj, hidden).view(b, qlen, att.num_heads, att.head_dim).transpose(1, 2)
                           for proj in (att.q_proj, att.k_proj, att.v_proj))
                cos, sin = att.rotary_emb(v, seq_len=seen+qlen)
                q, k = apply_rotary_pos_emb(q, k, cos, sin, pos)
                if past is not None:
                    k = torch.cat((past[i][0], k), 2)
                    v = torch.cat((past[i][1], v), 2)
                if cache:
                    saved.append((k, v))
                attention = torch.softmax((q @ k.transpose(-2,-1)) / math.sqrt(att.head_dim) + bias, dim=-1) @ v
                state = state + linear(att.o_proj, attention.transpose(1, 2).reshape(b, qlen, -1))
                hidden = norm(layer.post_attention_layernorm, state)
                mlp = layer.mlp
                state = state + linear(mlp.down_proj, mlp.act_fn(linear(mlp.gate_proj, hidden)) * linear(mlp.up_proj, hidden))
                name = str(i)
                if name in self.base.cross:
                    cross = self.base.cross[name]
                    q = cross.split(linear(cross.query, norm(cross.norm, state)))
                    k, v = cross.project(memory.float()) if projected is None else projected[name]
                    out = F.scaled_dot_product_attention(q, k, v, attn_mask=source_bias, dropout_p=0.)
                    state = state + linear(cross.output, out.transpose(1, 2).flatten(2))
            return linear(self.base.backbone.lm_head, norm(model.norm, state)), tuple(saved) if cache else None


class FixedPrefixInference(StableInference):
    """Accepted candidate: five decoder positions; no decoder self-cache.

    Canonical 20-lane groups and valid memory columns give every supported
    source the same arithmetic shape under batching or source padding. Smaller
    semantic probes use independent one-lane groups. Future slots are causal.
    """
    supports_self_cache = False

    @torch.no_grad()
    def decode(self, decoder_ids, memory, source_mask, *, past=None, projected=None, cache=False):
        require(not cache and past is None, "decoder self-cache is retired; use fixed-prefix inference")
        b, length = decoder_ids.shape
        require(1 <= length <= 5, "decoder prefix outside four SID plus EOS task")
        full = F.pad(decoder_ids, (0,5-length), value=0)
        group = 20 if b % 20 == 0 else 1
        outputs = []
        for start in range(0,b,group):
            end = start+group
            mask = source_mask[start:end]
            require(torch.equal(mask,mask[:1].expand_as(mask)), "canonical decoder group spans different source masks")
            valid = mask[0]
            mem = memory[start:end,valid].contiguous()
            kv = None if projected is None else {
                name: tuple(t[start:end,:,valid].contiguous() for t in entries)
                for name, entries in projected.items()}
            logits,_ = super().decode(full[start:end].contiguous(), mem, torch.ones_like(mask[:,valid]),
                                      projected=kv, cache=False)
            outputs.append(logits[:,:length])
        return torch.cat(outputs,0), None
