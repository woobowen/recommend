"""Apply token-causal self-attention to GRID's existing T5 encoder."""

import torch

from codex.plan_v1_1.protocol import ShuffleModel


def apply_token_mask(module, args, kwargs):
    # T5 4.47 adds this mask to the relative position bias in block zero.
    # Later blocks receive that same masked bias from T5Stack.
    padding_bias = kwargs["attention_mask"]
    length = args[0].size(1)
    assert padding_bias.shape[1:] == (1, 1, length)
    positions = torch.arange(length, device=padding_bias.device)
    future = positions[None, :] > positions[:, None]
    kwargs["attention_mask"] = padding_bias.masked_fill(future, torch.finfo(padding_bias.dtype).min)
    return args, kwargs


class TokenCausalEncoder(ShuffleModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        stack = self.encoder.encoder.encoder
        assert not stack.is_decoder and stack.block[0].layer[0].SelfAttention.has_relative_attention_bias
        stack.block[0].register_forward_pre_hook(apply_token_mask, with_kwargs=True)
