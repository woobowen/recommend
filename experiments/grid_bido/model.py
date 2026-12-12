"""One GRID stack. Only the valid history block receives additional edges."""
import torch
from transformers.cache_utils import DynamicCache

from experiments.ipa_eight.grid_route import DecoderPolicy


def history_bias(valid, pred, dtype):
    """Full-sequence additive mask. pred is the physical PRED index per row."""
    col = torch.arange(valid.size(1), device=valid.device)
    history = valid & (col[None] < pred.reshape(-1, 1))
    causal = col[:, None] >= col[None, :]
    visible = causal | (history[:, :, None] & history[:, None, :])
    visible &= valid[:, None, :]
    # A discarded pad query has no outgoing edges except to itself.
    visible = torch.where(valid[:, :, None], visible, col[:, None] == col[None, :])
    return torch.zeros_like(visible, dtype=dtype).masked_fill_(~visible, torch.finfo(dtype).min)[:, None]


class BidirectionalHistoryDO(DecoderPolicy):
    """The published DO constructor, labels, heads, optimizer and beam scorer are inherited."""
    capture = None

    def __init__(self, *, purpose, sid_sha256, **kwargs):
        super().__init__(**kwargs)
        self.identity = dict(architecture='grid-bidirectional-history-do-v1',
                             dataset=self.dataset_name, purpose=purpose, sid_sha256=sid_sha256)
        if self.decoder.config._attn_implementation != 'eager' or not self.decoder.is_decoder:
            raise ValueError('Requires the audited eager decoder stack')

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        checkpoint['grid_identity'] = self.identity.copy()

    def on_load_checkpoint(self, checkpoint):
        if checkpoint.get('grid_identity') != self.identity:
            raise ValueError('Wrong architecture, dataset, SID or checkpoint purpose')
        super().on_load_checkpoint(checkpoint)

    def full(self, embeddings, mask, positions, *, use_cache=False, past_key_values=None, **kwargs):
        if past_key_values is not None and past_key_values.get_seq_length():
            raise ValueError('Full history must be prefetched together')
        # Left padding returns a shared vector, right padding returns [B, suffix].
        bias = history_bias(mask, positions[..., 0], embeddings.dtype)
        return self.decoder(inputs_embeds=embeddings, attention_mask=bias,
                            use_cache=use_cache, past_key_values=past_key_values, **kwargs)

    def forward(self, attention_mask, input_ids, user_id, future_ids):
        history, mask = self._history(input_ids, attention_mask, user_id)
        seq = self._sequence(history, mask, future_ids[:, :-1])
        hidden = self.full(*seq).last_hidden_state
        return hidden.gather(1, seq[2][..., None].expand(-1, -1, self.embedding_dim))

    def model_step(self, model_input, label_data):
        hidden, loss = super().model_step(model_input, label_data)
        self.last_ce = loss.detach()
        return hidden, loss

    @torch.no_grad()
    def generate(self, attention_mask, input_ids, user_id, output_attentions=False, use_cache=True):
        if output_attentions:
            raise ValueError('Use checks.verify for per-layer diagnostics')
        history, valid = self._history(input_ids, attention_mask, user_id)
        embeddings, mask, positions = self._sequence(history, valid, left_pad=True)
        cache = DynamicCache() if use_cache else None
        ids = scores = None
        for level, head in enumerate(self.output_heads):
            if level == 0 or not use_cache:
                out = self.full(embeddings, mask, positions, use_cache=use_cache, past_key_values=cache)
            else:
                # New Q=1 at K-1 sees every valid column. No history query is appended.
                out = self.decoder(inputs_embeds=embeddings, attention_mask=mask,
                                   past_key_values=cache, use_cache=True)
            if use_cache:
                cache = out.past_key_values
            logits = head(out.last_hidden_state[:, -1])
            ids, scores, _ = self._beam_search_one_step(logits, ids, scores, cache, level, input_ids.size(0))
            if level + 1 == self.num_hierarchies:
                break
            prefix = ids.flatten(0, 1)
            if use_cache:
                if level == 0:
                    cache.batch_repeat_interleave(self.top_k_for_generation)
                    mask = mask.repeat_interleave(self.top_k_for_generation, dim=0)
                mask = torch.nn.functional.pad(mask, (0, 1), value=True)
                embeddings = self._embed_sid(prefix)[:, -1:]
            else:
                if level == 0:
                    history = history.repeat_interleave(self.top_k_for_generation, dim=0)
                    valid = valid.repeat_interleave(self.top_k_for_generation, dim=0)
                embeddings, mask, positions = self._sequence(history, valid, prefix, left_pad=True)
        if self.capture is not None:
            self.capture(ids, scores, use_cache)
        return ids, scores
