"""Read-only probes on an actual mixed-length batch, outside Trainer and timed phases."""
from contextlib import ExitStack
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache


def _delta(x, y):
    return float((x - y).abs().amax())


def _compare_logits(x, y):
    # Shape changes can select a different GEMM under the inherited medium policy.
    # Use a small allowance on logits only. Structural/zero/cache checks are exact.
    torch.testing.assert_close(x, y, atol=5e-3, rtol=1e-3)
    return _delta(x, y)


def _stack(m, sequence, bidirectional, **kwargs):
    emb, valid, _ = sequence
    if bidirectional:
        return m.full(*sequence, **kwargs)
    return m.decoder(inputs_embeds=emb, attention_mask=valid, **kwargs)


def _inspect(m, sequence, lengths, bidirectional):
    """Check every layer/head against an independent per-row block construction."""
    emb, valid, pos = sequence
    b, width = valid.shape
    first = m.decoder.block[0].layer[0].SelfAttention
    assert first.is_decoder and first.relative_attention_num_buckets == 32
    assert first.relative_attention_max_distance == 128
    distance = torch.arange(-160, 161, device=emb.device)
    bucket = first._relative_position_bucket(distance, bidirectional=False)
    assert not bucket[distance >= 0].any()
    assert torch.equal(bucket[145:161], -distance[145:161])
    assert bucket[0] == 31
    raw = first.compute_bias(width, width, device=emb.device)
    assert torch.equal(raw[0, :, 0], first.relative_attention_bias.weight[0, :, None].expand(-1, width))
    allowed = torch.zeros((b, width, width), device=emb.device, dtype=torch.bool)
    for row, end in enumerate(lengths.tolist()):
        assert torch.equal(pos[row], torch.arange(end, end + 4, device=emb.device))
        assert valid[row, :end+4].all() and not valid[row, end+4:].any()
        allowed[row, :end+4, :end+4] = torch.ones(
            end+4, end+4, device=emb.device, dtype=torch.bool).tril()
        if bidirectional:
            allowed[row, :end, :end] = True
            allowed[row, end+4:, end+4:].fill_diagonal_(True)
        else:
            # Original D also computes discarded pad queries over all valid keys.
            allowed[row, end+4:, :end+4] = True
    expected = raw.expand(b, -1, -1, -1).masked_fill(~allowed[:, None], torch.finfo(raw.dtype).min)
    records = []
    rows = torch.arange(b, device=emb.device)

    def request(module, args, kwargs):
        # Stack-level output_attentions=True also requests nonexistent cross-attentions
        # in HF 4.47. Collect at SelfAttention only and preserve its caller's tuple.
        assert not kwargs.get("output_attentions")
        kwargs["output_attentions"] = True
        return args, kwargs

    def collect(module, args, output):
        bias, weights = output[2:]
        assert torch.equal(bias, expected), module.layer_idx
        assert not weights.masked_select(~allowed[:, None]).any()
        torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
        to_sep = weights[rows, :, 0, lengths - 1]
        from_sep = weights[rows, :, lengths - 1, 0]
        assert (from_sep > 0).any(1).all()
        if bidirectional:
            assert (to_sep > 0).any(1).all()
        else:
            assert not to_sep.any()
        records.append(dict(layer=module.layer_idx, max_forbidden=0.0,
                            first_to_final_sep_min=float(to_sep.min()),
                            final_sep_to_first_min=float(from_sep.min()),
                            first_to_final_sep_max=float(to_sep.max())))
        return output[:3]

    with ExitStack() as handles:
        for block in m.decoder.block:
            attn = block.layer[0].SelfAttention
            handles.enter_context(attn.register_forward_pre_hook(request, with_kwargs=True))
            handles.enter_context(attn.register_forward_hook(collect))
        result = _stack(m, sequence, bidirectional, use_cache=False, output_hidden_states=True)
    assert [r["layer"] for r in records] == list(range(8))
    return result, dict(layers=records, allowed_per_head=int(allowed.sum()),
                        cells_per_head=allowed.numel(), right_bucket=int(bucket[-1]),
                        max_past_bucket=int(bucket[0]), position_table_max_abs=float(raw.abs().max()))


def _forced(m, history, targets, hidden, bidirectional):
    sequence = m._sequence(*history, left_pad=True)
    embeddings, valid, pos = sequence
    out = _stack(m, sequence, bidirectional, use_cache=True, past_key_values=DynamicCache())
    assert (~valid).any()
    perturbed = embeddings.clone()
    perturbed[~valid] += 17
    other = _stack(m, (perturbed, valid, pos), bidirectional, use_cache=False)
    assert torch.equal(out.last_hidden_state[valid], other.last_hidden_state[valid])
    records = []
    for level, head in enumerate(m.output_heads):
        if level:
            prefix = targets[:, :level]
            valid = F.pad(valid, (0, 1), value=True)
            out = m.decoder(inputs_embeds=m._embed_sid(prefix)[:, -1:], attention_mask=valid,
                            past_key_values=out.past_key_values, use_cache=True)
        cache = out.past_key_values
        assert len(cache) == 8 and cache.get_seq_length() == valid.size(1)
        logits = head(out.last_hidden_state[:, -1])
        teacher = head(hidden[:, level])
        records.append(dict(level=level, query=out.last_hidden_state.size(1),
                            key=cache.get_seq_length(), max_logit_delta=_compare_logits(logits, teacher)))
    return records


def _beam(m, fields, history, bidirectional):
    """Trace the unmodified beam helper. Recover parent IDs from selected prefixes."""
    original = m._beam_search_one_step
    trace, previous_kv = [], []
    b = fields["input_ids"].size(0)
    assert m.top_k_for_generation == 10 and not m.should_check_prefix

    def probe(logits, old, scores, cache, level, size):
        nonlocal previous_kv
        assert size == b and level == len(trace) and len(cache) == 8
        before = [value for pair in cache for value in pair]
        if level:
            assert len(previous_kv) == len(before) == 16
            for prev, current in zip(previous_kv, before):
                assert torch.equal(prev, current[:, :, :-1])
            hist = tuple(v.repeat_interleave(10, 0) for v in history)
            seq = m._sequence(*hist, old.flatten(0, 1), left_pad=True)
        else:
            seq = m._sequence(*history, left_pad=True)
        assert cache.get_seq_length() == seq[1].size(1)
        # Re-evaluate the exact parent prefixes, even if free-running paths diverge at ties.
        full = _stack(m, seq, bidirectional, use_cache=False)
        other = m.output_heads[level](full.last_hidden_state[:, -1])
        diff = _compare_logits(logits, other)
        ids, chosen, unused = original(logits, old, scores, cache, level, size)
        probs = logits.softmax(-1).reshape(b, -1, 256)
        if level:
            probs = probs * scores[:, :, None]
            matches = (old[:, None] == ids[:, :, None, :-1]).all(-1)
            assert (matches.sum(-1) == 1).all()
            parent = matches.long().argmax(-1)
        else:
            parent = torch.zeros_like(ids[..., -1])
        flat = probs.flatten(1)
        best = flat.topk(11).values
        assert torch.equal(chosen, best[:, :10])
        assert torch.equal(chosen, flat.gather(1, parent * 256 + ids[..., -1]))
        indices = (parent + torch.arange(b, device=parent.device)[:, None] * probs.size(1)).flatten()
        previous_kv = [v.index_select(0, indices) for v in before]
        if level:
            for expected, actual in zip(previous_kv, (v for pair in cache for v in pair)):
                assert torch.equal(expected, actual)
        trace.append(dict(level=level, cache_width=cache.get_seq_length(), parent=parent.tolist(),
                          cache_vs_full_logits_max_abs=diff,
                          min_cutoff_gap=float((best[:, 9] - best[:, 10]).min()),
                          min_adjacent_gap=float((best[:, :-1] - best[:, 1:]).min())))
        return ids, chosen, unused

    with patch.object(m, "_beam_search_one_step", probe):
        ids, scores = m.generate(**fields, use_cache=True)
    assert len(trace) == 4 and ids.shape == (b, 10, 4)
    uncached_ids, uncached_scores = m.generate(**fields, use_cache=False)
    assert torch.isfinite(scores).all() and torch.isfinite(uncached_scores).all()
    torch.testing.assert_close(scores, uncached_scores, atol=1e-6, rtol=5e-3)
    mismatch = (ids != uncached_ids).any(-1)
    report = dict(trace=trace, mismatched_slots=int(mismatch.sum()),
                  max_score_delta=_delta(scores, uncached_scores),
                  cached_ids=ids.tolist(), cached_scores=scores.tolist(),
                  uncached_ids=uncached_ids.tolist(), uncached_scores=uncached_scores.tolist())
    if mismatch.any():
        # Explicitly surface different rankings for review. Logit checks above
        # compare the exact same beam prefixes, independently of free-running rank.
        report["requires_rank_review"] = True
    return report


@torch.inference_mode()
def verify(model, batch, baseline, sid):
    inputs, labels = batch
    mask = inputs.mask
    ids, uid = (inputs.transformed_sequences[k] for k in ("sequence_data", "user_id"))
    targets = labels.labels["sequence_data"].reshape(-1, 4).long()
    assert torch.equal(mask.bool(), ids.ne(-1)) and (mask.sum(1) % 4 == 0).all()
    lengths = mask.sum(1).long() // 4 * 5
    assert lengths.unique().numel() > 1 and lengths.min() >= 5
    fields = dict(input_ids=ids, user_id=uid, attention_mask=mask)
    report = dict(history_tokens_including_sep=lengths.tolist(), targets=targets.tolist(),
                  float32_matmul_precision=torch.get_float32_matmul_precision(),
                  logit_atol=5e-3, logit_rtol=1e-3)
    for name, m, bidirectional in (("B", model, True), ("archived_D", baseline, False)):
        assert not m.training and not m.is_testing and not m.shuffle_embedding_on_test
        assert torch.equal(m.codebooks.cpu(), sid.T)
        history = m._history(ids, mask, uid)
        emb, valid = history
        assert torch.equal(valid.sum(1), lengths)
        offsets = torch.arange(ids.size(1), device=ids.device) % 4 * 256
        original = m.sid_embedding(((ids + offsets) * mask).long())
        blocks = emb.reshape(ids.size(0), -1, 5, emb.size(-1))
        assert torch.equal(blocks[:, :, :4].flatten(1, 2), original)
        assert torch.equal(blocks[:, :, 4], m.sep_token.expand_as(blocks[:, :, 4]))
        seq = m._sequence(*history, targets[:, :-1])
        x, keep, pos = seq
        rows = torch.arange(x.size(0), device=x.device)
        assert torch.equal(x[rows, lengths], m.pred_token.expand(len(rows), -1))
        assert torch.equal(x[rows[:, None], pos[:, 1:]], m._embed_sid(targets[:, :-1]))
        out, checks = _inspect(m, seq, lengths, bidirectional)
        hidden, loss = m.model_step(inputs, labels)
        assert torch.equal(out.last_hidden_state[rows[:, None], pos], hidden)
        ce = [F.cross_entropy(head(hidden[:, i]), targets[:, i]) for i, head in enumerate(m.output_heads)]
        assert torch.equal(sum(ce), loss) and torch.isfinite(loss)
        checks.update(ce_by_level=[float(v) for v in ce], loss=float(loss))
        grid = torch.arange(keep.size(1), device=keep.device)
        perturbations = []
        for cut in range(4):
            changed = targets.clone()
            changed[:, cut:] = (changed[:, cut:] + 1) % 256
            changed_seq = m._sequence(*history, changed[:, :-1])
            changed_out = _stack(m, changed_seq, bidirectional, use_cache=False, output_hidden_states=True)
            unaffected = grid[None] <= lengths[:, None] + cut
            for before, after in zip(out.hidden_states, changed_out.hidden_states):
                assert torch.equal(before[unaffected], after[unaffected])
            changed_h = m(**fields, future_ids=changed)
            assert torch.equal(hidden[:, :cut+1], changed_h[:, :cut+1])
            downstream = _delta(hidden, changed_h)
            assert (downstream > 0) == (cut < 3)
            perturbations.append(dict(first_unknown=cut, unchanged_through=cut,
                                      max_protected_delta=0.0, max_response=downstream))
        checks["target_perturbations"] = perturbations
        pad = x.clone()
        pad[~keep] += 13
        padded = _stack(m, (pad, keep, pos), bidirectional, use_cache=False)
        assert torch.equal(padded.last_hidden_state[keep], out.last_hidden_state[keep])
        checks["left_and_right_pad_max_delta"] = 0.0
        checks["forced"] = _forced(m, history, targets, hidden, bidirectional)
        checks["beam"] = _beam(m, fields, history, bidirectional)
        report[name] = checks

    # Same weights, same inputs. Only the full-history attention mask changes.
    history = model._history(ids, mask, uid)
    seq = model._sequence(*history, targets[:, :-1])
    x, keep, pos = seq
    responses = {}
    for tag, bidirectional in (("B", True), ("D_with_B_weights", False)):
        original = _stack(model, seq, bidirectional, use_cache=False)
        changes = {}
        for kind, column in (("last_sid_code", lengths-2), ("last_sep", lengths-1), ("pred", lengths)):
            alternate = x.clone()
            alternate[rows, column] = alternate[rows, column].roll(1, dims=-1)
            altered = _stack(model, (alternate, keep, pos), bidirectional, use_cache=False)
            magnitude = _delta(original.last_hidden_state[:, 0], altered.last_hidden_state[:, 0])
            assert (magnitude > 0) == (bidirectional and kind != "pred")
            changes[kind] = magnitude
        responses[tag] = changes
    report["first_history_position_max_response"] = responses
    return report
