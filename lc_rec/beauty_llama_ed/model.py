"""Two explicit LLaMA executions, with shared weights and source-conditioned decoding."""

from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint
from transformers.models.llama.modeling_llama import LlamaRMSNorm, apply_rotary_pos_emb

from lc_rec.beauty_history_attention.identity import require


def bias_for(edges, dtype):
    columns = edges.shape[-1]
    # Aligned rows permit the existing environment's memory-efficient CUDA SDPA.
    bias = torch.empty((*edges.shape[:-1], (columns + 7) // 8 * 8),
                       device=edges.device, dtype=dtype)[..., :columns]
    return bias.masked_fill_(edges, 0).masked_fill_(~edges, -torch.inf)


def source_edges(mask):
    # Padded queries are discarded. Leaving them valid keys avoids all-masked rows.
    return mask[:, None, None, :].expand(-1, 1, mask.shape[1], -1)


def self_attention(self, hidden_states, attention_mask=None, position_ids=None,
                   past_key_value=None, output_attentions=False, use_cache=False):
    """Instance-local SDPA using the pinned native LLaMA 4.31 weights and RoPE."""
    require(not output_attentions and self.num_heads == self.num_key_value_heads,
            "unsupported attention request or grouped-query base")
    b, qlen, _ = hidden_states.shape
    q, k, v = (proj(hidden_states).view(b, qlen, self.num_heads, self.head_dim).transpose(1, 2)
               for proj in (self.q_proj, self.k_proj, self.v_proj))
    length = qlen + (0 if past_key_value is None else past_key_value[0].shape[2])
    cos, sin = self.rotary_emb(v, seq_len=length)
    q, k = apply_rotary_pos_emb(q, k, cos, sin, position_ids)
    if past_key_value is not None:
        k = torch.cat((past_key_value[0], k), dim=2)
        v = torch.cat((past_key_value[1], v), dim=2)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, dropout_p=0.0)
    out = out.transpose(1, 2).reshape(b, qlen, self.hidden_size)
    return self.o_proj(out), None, (k, v) if use_cache else None


class CrossAttention(nn.Module):
    def __init__(self, hidden, width, eps):
        super().__init__()
        self.heads = width // 64
        self.norm = LlamaRMSNorm(hidden, eps=eps)
        self.query = nn.Linear(hidden, width, bias=False)
        self.key = nn.Linear(hidden, width, bias=False)
        self.value = nn.Linear(hidden, width, bias=False)
        self.output = nn.Linear(width, hidden, bias=False)
        nn.init.zeros_(self.output.weight)

    def split(self, tensor):
        return tensor.unflatten(-1, (self.heads, 64)).transpose(1, 2)

    def project(self, memory):
        return (self.split(self.key(memory)), self.split(self.value(memory)))

    def forward(self, state, memory, source_bias, projected=None):
        q = self.split(self.query(self.norm(state)))
        k, v = self.project(memory) if projected is None else projected
        # Target length is at most five. The math path avoids atomic-reduction
        # drift in cross Q/norm backward observed in the resume oracle.
        with sdpa_kernel(SDPBackend.MATH):
            result = F.scaled_dot_product_attention(q, k, v, attn_mask=source_bias, dropout_p=0.0)
        return state + self.output(result.transpose(1, 2).flatten(2))


class EncoderDecoder(nn.Module):
    def __init__(self, backbone, cross_layers, cross_width, init_seed, temperature, precision=torch.bfloat16):
        super().__init__()
        cfg = backbone.config
        require(cfg.pretraining_tp == 1 and not cfg.tie_word_embeddings, "unexpected LLaMA config")
        require(cross_layers == sorted(set(cross_layers)) and cross_layers
                and 0 <= min(cross_layers) <= max(cross_layers) < len(backbone.model.layers),
                "invalid cross-attention layer mapping")
        require(cross_width > 0 and cross_width % 64 == 0, "invalid cross-attention width")
        self.backbone = backbone
        self.precision = precision
        self.temperature = temperature
        self.checkpointing = True
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(init_seed)
            self.cross = nn.ModuleDict({str(i): CrossAttention(cfg.hidden_size, cross_width, cfg.rms_norm_eps)
                                        for i in cross_layers})
        for layer in backbone.model.layers:
            layer.self_attn.forward = MethodType(self_attention, layer.self_attn)

    def run_layer(self, layer, state, bias, positions):
        if self.training and self.checkpointing:
            return checkpoint(layer, state, bias, positions, use_reentrant=False)[0]
        return layer(state, bias, positions)[0]

    def encode(self, source_ids, source_mask):
        positions = (source_mask.long().cumsum(1) - 1).clamp_min(0)
        bias = bias_for(source_edges(source_mask), self.precision)
        model = self.backbone.model
        state = model.embed_tokens(source_ids).to(self.precision)
        for layer in model.layers:
            state = self.run_layer(layer, state, bias, positions)
        return model.norm(state).masked_fill(~source_mask.unsqueeze(-1), 0)

    def project_memory(self, memory):
        return {name: cross.project(memory) for name, cross in self.cross.items()}

    def decode(self, decoder_ids, memory, source_mask, *, past=None, projected=None, cache=False):
        need_ckpt = self.training and self.checkpointing
        require(not need_ckpt or (not cache and past is None and projected is None),
                "training checkpointing must recompute the current source")
        model = self.backbone.model
        seen = 0 if past is None else past[0][0].shape[2]
        query = torch.arange(seen, seen + decoder_ids.shape[1], device=decoder_ids.device)
        keys = torch.arange(seen + decoder_ids.shape[1], device=decoder_ids.device)
        positions = query[None].expand(decoder_ids.shape[0], -1)
        bias = bias_for((keys <= query[:, None])[None, None], self.precision)
        source_bias = bias_for(source_mask[:, None, None, :], self.precision)
        state = model.embed_tokens(decoder_ids).to(self.precision)
        cached = []
        for index, layer in enumerate(model.layers):
            if cache or past is not None:
                state, kv = layer(state, bias, positions, None if past is None else past[index], use_cache=cache)
                cached.append(kv)
            else:
                state = self.run_layer(layer, state, bias, positions)
            name = str(index)
            if name in self.cross:
                cross = self.cross[name]
                if need_ckpt:
                    state = checkpoint(cross, state, memory, source_bias, use_reentrant=False)
                else:
                    state = cross(state, memory, source_bias, None if projected is None else projected[name])
        logits = self.backbone.lm_head(model.norm(state)).float()
        return logits, tuple(cached) if cache else None

    def forward(self, source_ids, source_mask, decoder_ids, labels=None):
        memory = self.encode(source_ids, source_mask)
        logits, _ = self.decode(decoder_ids, memory, source_mask)
        if labels is None:
            return logits
        # Every decoder position predicts the corresponding label. No HF shift.
        return F.cross_entropy((logits / self.temperature).flatten(0, 1), labels.flatten()), logits
