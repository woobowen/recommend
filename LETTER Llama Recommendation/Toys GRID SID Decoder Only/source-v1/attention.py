"""Shared Llama 4.47 attention bias for the two Toys decoder variants."""
from types import MethodType

import torch


def attach_history_attention(model, sid_ids, mode):
    """Extend the native mask during full prefill or training, preserving native KV decoding."""
    if mode not in ('causal', 'bidirectional'):
        raise ValueError(mode)
    decoder = model.model
    original = decoder._update_causal_mask
    # For training, both modes use identical explicit mask construction. Keeping
    # this state in the forward call also covers every checkpointed layer.
    vocab_cpu = torch.tensor(sorted(sid_ids), dtype=torch.long)
    current = {}
    model_forward = decoder.forward

    def forward(self, *args, **kwargs):
        if args or current:
            raise RuntimeError('Expected a non-reentrant keyword-only LlamaModel call')
        ids = kwargs.get('input_ids')
        if ids is None:
            raise RuntimeError('Toys attention requires input_ids')
        current['ids'] = ids
        current['dtype'] = torch.float16 if ids.is_cuda else torch.float32
        current['boundary'] = kwargs.pop('history_boundary', None)
        try:
            return model_forward(**kwargs)
        finally:
            current.clear()

    def causal_mask(self, attention_mask, input_tensor, cache_position, past_key_values, output_attentions):
        ids = current['ids']
        if past_key_values is not None and attention_mask.shape[-1] > ids.shape[-1]:
            return original(attention_mask, input_tensor, cache_position, past_key_values, output_attentions)
        valid = attention_mask.to(device=ids.device, dtype=torch.bool)
        if valid.shape != ids.shape or cache_position.shape[0] != ids.shape[-1]:
            raise ValueError('Expected a full prefill and a matching 2-D validity mask')
        history = torch.isin(ids, vocab_cpu.to(ids.device)) & valid
        boundary = current['boundary']
        if boundary is not None:
            history &= torch.arange(ids.shape[-1], device=ids.device) < boundary.to(ids.device)[:, None]
        positions = torch.arange(ids.shape[-1], device=ids.device)
        allowed = (positions[:, None] >= positions[None, :]) & valid[:, None, :]
        if mode == 'bidirectional':
            allowed |= history[:, :, None] & history[:, None, :]
        # Give otherwise empty (padding-only) query rows one finite entry.
        # Valid keys remain masked for all subsequent valid queries as above.
        allowed[..., 0] |= ~allowed.any(dim=-1)
        # The efficient SDPA backend on Turing needs a padded row stride.
        width = ((ids.shape[-1] + 7) // 8) * 8
        bias = input_tensor.new_full((ids.shape[0], 1, ids.shape[-1], width),
                                     torch.finfo(current['dtype']).min, dtype=current['dtype'])
        bias = bias[..., :ids.shape[-1]]
        return bias.masked_fill_(allowed[:, None], 0)

    decoder.forward = MethodType(forward, decoder)
    decoder._update_causal_mask = MethodType(causal_mask, decoder)


def training_model_class():
    """Keep the exact LETTER forward and loss while carrying the response boundary."""
    from modeling_letter import LETTER

    class ToysLetter(LETTER):
        def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
            if labels is None:
                raise ValueError('The training model requires LETTER response labels')
            supervised = labels != -100
            if not supervised.any(dim=-1).all():
                raise ValueError('Each row requires a supervised response')
            boundary = supervised.long().argmax(dim=-1)
            # The original LETTER forward calls self.model without the boundary.
            # Carry it via the private decoder kwarg below for this single call.
            from functools import partial
            decoder = self.model
            original = decoder.forward
            decoder.forward = partial(original, history_boundary=boundary)
            try:
                return super().forward(input_ids=input_ids, attention_mask=attention_mask, labels=labels, **kwargs)
            finally:
                decoder.forward = original

    return ToysLetter
