"""GRID next-item recommendation with one causal T5 stack."""

import torch
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.models.t5.modeling_t5 import T5Config, T5Stack

from codex.plan_v1_1.protocol import ProtocolMixin
from codex.sid_order_launch.sid_order_shuffle_model import (
    SemanticIDGenerativeRecommender,
    T5MultiLayerFF,
)


class GridDecoderOnly(ProtocolMixin, SemanticIDGenerativeRecommender):
    def __init__(
        self, *, codebooks, num_hierarchies, decoder_config, mlp_layers,
        num_user_bins, shuffle_embedding_on_test, hierarchies_to_shuffle,
        top_k_for_generation, should_check_prefix=False, **kwargs,
    ):
        config = T5Config(**decoder_config)
        super().__init__(
            codebooks=codebooks, num_hierarchies=num_hierarchies,
            num_embeddings_per_hierarchy=int(codebooks.max()) + 1,
            embedding_dim=config.d_model, should_check_prefix=should_check_prefix,
            top_k_for_generation=top_k_for_generation, huggingface_model=None,
            **kwargs,
        )
        if num_user_bins is not None:
            raise ValueError("This configuration requires the GRID baseline without user embeddings")
        self.decoder = T5Stack(config)
        for block in self.decoder.block:
            block.layer = nn.ModuleList([block.layer[0], T5MultiLayerFF(config, num_layers=mlp_layers)])
        self.sid_embedding = self._spawn_embedding_tables(
            self.num_hierarchies * self.num_embeddings_per_hierarchy, self.embedding_dim,
        )
        self.sep_token = nn.Parameter(torch.randn(1, self.embedding_dim))
        self.pred_token = nn.Parameter(torch.randn(1, self.embedding_dim))
        self.output_heads = nn.ModuleList(
            nn.Linear(self.embedding_dim, self.num_embeddings_per_hierarchy, bias=False)
            for _ in range(self.num_hierarchies)
        )
        self.shuffle_embedding_on_test = shuffle_embedding_on_test
        self.hierarchies_to_shuffle = hierarchies_to_shuffle

    def _make_deterministic(self, is_training):
        self.decoder.train(is_training)

    def _embed_sid(self, ids, mask=None):
        offsets = self._add_repeating_offset_to_rows(
            ids, self.num_embeddings_per_hierarchy, self.num_hierarchies, mask,
        )
        return self.sid_embedding(offsets)

    def _history(self, input_ids, attention_mask, user_id):
        embeddings = self._embed_sid(input_ids, attention_mask)
        if self.is_testing and self.shuffle_embedding_on_test:
            self._protocol_user_ids = user_id[:, 0].tolist()
            embeddings = self._shuffle_hierarchical_embeddings(
                embeddings, attention_mask, self.num_hierarchies, self.hierarchies_to_shuffle,
            )
        return self._inject_sep_token_between_sids(
            embeddings, attention_mask, self.sep_token, self.num_hierarchies,
        )

    def _sequence(self, history, history_mask, target_prefix=None, left_pad=False):
        lengths = history_mask.sum(dim=1)
        width = int(lengths.max())
        history = history[:, :width]
        suffix = self.pred_token.expand(history.size(0), 1, -1)
        if target_prefix is not None:
            suffix = torch.cat((suffix, self._embed_sid(target_prefix)), dim=1)
        steps = torch.arange(suffix.size(1), device=history.device)
        if left_pad:
            # Aligned final positions let cached decoding append one column for every row.
            positions = torch.arange(width, device=history.device)[None, :]
            source = positions - (width - lengths[:, None])
            history = history.gather(1, source.clamp_min(0)[..., None].expand_as(history))
            mask = torch.cat((source >= 0, torch.ones_like(suffix[:, :, 0], dtype=torch.bool)), 1)
            return torch.cat((history, suffix), 1), mask, width + steps

        positions = lengths[:, None] + steps
        pad = history.new_zeros(suffix.shape)
        embeddings = torch.cat((history, pad), 1).scatter(
            1, positions[..., None].expand_as(suffix), suffix,
        )
        mask = torch.arange(embeddings.size(1), device=history.device)[None, :] < (
            lengths[:, None] + suffix.size(1)
        )
        return embeddings, mask, positions

    def forward(self, attention_mask, input_ids, user_id, future_ids):
        history, mask = self._history(input_ids, attention_mask, user_id)
        embeddings, mask, positions = self._sequence(history, mask, future_ids[:, :-1])
        hidden = self.decoder(inputs_embeds=embeddings, attention_mask=mask, use_cache=False).last_hidden_state
        return hidden.gather(1, positions[..., None].expand(-1, -1, self.embedding_dim))

    def model_step(self, model_input, label_data):
        targets = next(iter(label_data.labels.values())).reshape(
            model_input.mask.size(0), self.num_hierarchies,
        ).long()
        hidden = self(
            attention_mask=model_input.mask, future_ids=targets,
            **{self.feature_to_model_input_map.get(key, key): value
               for key, value in model_input.transformed_sequences.items()},
        )
        loss = sum(self.loss_function(head(hidden[:, level]), targets[:, level])
                   for level, head in enumerate(self.output_heads))
        return hidden, loss

    @torch.no_grad()
    def generate(self, attention_mask, input_ids, user_id, output_attentions=False, use_cache=True):
        if output_attentions:
            raise ValueError("Attention export is outside this experiment")
        history, history_mask = self._history(input_ids, attention_mask, user_id)
        embeddings, mask, _ = self._sequence(history, history_mask, left_pad=True)
        cache = DynamicCache() if use_cache else None
        generated_ids = scores = None
        beam_history, beam_history_mask = history, history_mask
        for level, head in enumerate(self.output_heads):
            output = self.decoder(inputs_embeds=embeddings, attention_mask=mask,
                                  past_key_values=cache, use_cache=use_cache)
            if use_cache:
                cache = output.past_key_values
            logits = head(output.last_hidden_state[:, -1])
            generated_ids, scores, _ = self._beam_search_one_step(
                logits, generated_ids, scores, cache, level, input_ids.size(0),
            )
            if level + 1 == self.num_hierarchies:
                break
            beams = generated_ids.flatten(0, 1)
            if use_cache:
                if level == 0:
                    cache.batch_repeat_interleave(self.top_k_for_generation)
                    mask = mask.repeat_interleave(self.top_k_for_generation, dim=0)
                mask = torch.nn.functional.pad(mask, (0, 1), value=True)
                embeddings = self._embed_sid(beams)[:, -1:]
            else:
                if level == 0:
                    beam_history = history.repeat_interleave(self.top_k_for_generation, dim=0)
                    beam_history_mask = history_mask.repeat_interleave(self.top_k_for_generation, dim=0)
                embeddings, mask, _ = self._sequence(beam_history, beam_history_mask, beams, left_pad=True)
        return generated_ids, scores
