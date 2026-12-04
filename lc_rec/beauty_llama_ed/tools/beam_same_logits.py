"""Non-author native HF4.31 scorer replay over exact production logits.

Call audit_beam(model, source_ids, source_mask, slots, output, **beam_kwargs)
from a bounded real-model runner. Captures only five final-position logits.
No model inputs or parameters are modified. No training or job submission.
"""
import json
from pathlib import Path
import struct

import torch
from transformers.generation.beam_search import BeamSearchScorer

from lc_rec.beauty_llama_ed.generate import beam, BEAMS


def fp32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


@torch.no_grad()
def audit_beam(model, source_ids, source_mask, slots, output, **beam_kwargs):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    original = model.decode
    raw = []
    production_topk = []
    original_topk = torch.topk

    def observe_topk(*args, **kwargs):
        result = original_topk(*args, **kwargs)
        production_topk.append(dict(scores=result.values.detach().cpu().clone(),
                                    indices=result.indices.detach().cpu().clone()))
        return result

    def observe(ids, *args, **kwargs):
        logits, cache = original(ids, *args, **kwargs)
        raw.append(dict(ids=ids.detach().cpu().clone(),
                        logits=logits[:, -1].detach().cpu().clone(),
                        logp=logits[:, -1].log_softmax(-1).detach().cpu().clone()))
        return logits, cache

    model.decode = observe
    torch.topk = observe_topk
    try:
        actual, production = beam(model, source_ids, source_mask, slots, **beam_kwargs)
    finally:
        model.decode = original
        torch.topk = original_topk
    assert len(raw) == 5, len(raw)
    assert len(production_topk) == 5, len(production_topk)
    samples = source_ids.shape[0]
    device = source_ids.device
    scorer = BeamSearchScorer(batch_size=samples, num_beams=BEAMS, device=device,
        length_penalty=1., do_early_stopping=False, num_beam_hyps_to_keep=BEAMS)
    prefixes = torch.ones(samples*BEAMS, 1, dtype=torch.long, device=device)
    scores = torch.full((samples, BEAMS), -1e9, device=device)
    scores[:, 0] = 0.
    records = []
    for step, allowed in enumerate((*slots, (2,))):
        logp = raw[step]["logp"].to(device)
        vocab = logp.shape[-1]
        allowed_mask = torch.zeros(vocab, dtype=torch.bool, device=device)
        allowed_mask[list(allowed)] = True
        expanded = (logp.masked_fill(~allowed_mask, -torch.inf).reshape(samples, BEAMS, vocab)
                    + scores.unsqueeze(-1))
        top_scores, indices = expanded.flatten(1).topk(2*BEAMS, dim=1, sorted=True)
        assert torch.equal(top_scores.cpu(), production_topk[step]["scores"]), "unnormalized top40 sums differ"
        assert torch.equal(indices.cpu(), production_topk[step]["indices"]), "top40 token/parent IDs differ"
        next_tokens, next_indices = indices % vocab, indices // vocab
        if step == 4:
            final_parents = (next_indices[:, :BEAMS]+torch.arange(samples,device=device)[:, None]*BEAMS).flatten()
            final_ids = torch.cat((prefixes.index_select(0,final_parents), next_tokens[:, :BEAMS].reshape(-1,1)),1)
            final_sums = top_scores[:, :BEAMS].cpu().tolist()
            sums_by_ids = [{tuple(ids):score for ids,score in zip(group, values, strict=True)}
                           for group, values in zip(final_ids[:,1:].reshape(samples,BEAMS,5).cpu().tolist(), final_sums, strict=True)]
            assert all(len(group) == BEAMS for group in sums_by_ids)
        result = scorer.process(prefixes, top_scores, next_tokens, next_indices,
                                pad_token_id=0, eos_token_id=2)
        next_scores = result["next_beam_scores"]
        parents = result["next_beam_indices"]
        tokens = result["next_beam_tokens"]
        if step < 4:
            assert production["ancestry"][step] == (parents % BEAMS).reshape(samples, BEAMS).cpu().tolist()
        fp64_logp = raw[step]["logits"].double().log_softmax(-1)
        probability_error = (fp64_logp[:, list(allowed)]-raw[step]["logp"][:, list(allowed)].double()).abs()
        gaps = (top_scores[:, 19]-top_scores[:, 20]).cpu().tolist()
        records.append(dict(step=step, retained_pruning_gap=gaps,
            top40_scores=top_scores.cpu().tolist(), top40_tokens=next_tokens.cpu().tolist(),
            top40_parents=next_indices.cpu().tolist(),
            native_parents=parents.cpu().tolist(), native_tokens=tokens.cpu().tolist(),
            native_scores=next_scores.cpu().tolist(),
            full_denominator_fp64_logprob_max_error=float(probability_error.max())))
        prefixes = torch.cat((prefixes.index_select(0, parents), tokens[:, None]), 1)
        scores = next_scores.reshape(samples, BEAMS)
    native = scorer.finalize(prefixes, scores.flatten(), tokens, parents, max_length=6,
                             pad_token_id=0, eos_token_id=2)
    expected_ids = native["sequences"][:, 1:].reshape(samples, BEAMS, 5).cpu().tolist()
    expected_scores = native["sequence_scores"].reshape(samples, BEAMS).cpu().tolist()
    assert [[ids for ids, _ in group] for group in actual] == expected_ids
    max_score_error = max(abs(score-expected_scores[i][j]) for i, group in enumerate(actual)
                          for j, (_, score) in enumerate(group))
    rounding = []
    for i, group in enumerate(actual):
        for j, (ids, score) in enumerate(group):
            cumulative = sums_by_ids[i][tuple(ids)]
            cuda_reciprocal_result = fp32(fp32(cumulative)*fp32(1./5.))
            native_python_result = fp32(float(cumulative)/5.)
            production_reference = cuda_reciprocal_result if device.type == "cuda" else native_python_result
            assert score == production_reference, ("production final rounding differs",score,production_reference)
            assert expected_scores[i][j] == native_python_result, ("native final rounding differs",expected_scores[i][j],native_python_result)
            rounding.append(dict(user=i,rank=j,unnormalized_sum=cumulative,
                production_device=device.type,cuda_fp32_reciprocal_result=cuda_reciprocal_result,
                hf_python_divide_then_fp32=native_python_result,difference=score-expected_scores[i][j]))
    torch.save(raw, output/"same-logits.pt")
    torch.save(production_topk, output/"production-top40.pt")
    summary = dict(status="PASS", production=production, native_ids=expected_ids,
                   native_scores=expected_scores, ordered_candidates_equal=True,
                   max_score_error=max_score_error, unnormalized_top40_sums_exact=True,
                   final_rounding_exact_for_each_implementation=True,
                   final_rounding=rounding, per_step=records,
                   note="HF4.31 native BeamSearchScorer replays exact captured logits; GPU topk identical shape. "
                        "Independent FP64 logsoftmax validates full-vocabulary denominator. "
                        "CUDA scalar /5 uses FP32 reciprocal multiplication; HF Python float /5 then FP32 rounds differently. "
                        "Both arithmetic orders are checked exactly with no tolerance. "
                        "This checks beam pruning, not full-tree exact search.")
    (output/"native-scorer-replay.json").write_text(json.dumps(summary, indent=2)+"\n")
    return summary
