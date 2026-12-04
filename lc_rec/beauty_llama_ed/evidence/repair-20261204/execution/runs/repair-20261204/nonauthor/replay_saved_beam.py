"""CPU-only nonauthor replay from actual captured logits, without model loads.

Runs native HF4.31 scorer again, independently validates top40 selection from
all raw vocabulary probabilities and recomputes FP64 softmax denominators.
Recorded GPU tie indices are retained, but every omitted score must be <= the
last retained score. This avoids demanding a particular CPU/GPU tie ordering.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import torch
from transformers.generation.beam_search import BeamSearchScorer


def run(path, slots):
    saved = json.loads((path/"native-scorer-replay.json").read_text())
    trace = torch.load(path/"same-logits.pt", map_location="cpu", weights_only=True)
    captured_top40 = torch.load(path/"production-top40.pt", map_location="cpu", weights_only=True)
    users = len(saved["native_ids"])
    beams = 20
    scorer = BeamSearchScorer(batch_size=users, num_beams=beams, device=torch.device("cpu"),
                             length_penalty=1., do_early_stopping=False, num_beam_hyps_to_keep=beams)
    prefixes = torch.ones(users*beams, 1, dtype=torch.long)
    scores = torch.full((users, beams), -1e9)
    scores[:, 0] = 0.
    errors = []
    for step, (raw, record) in enumerate(zip(trace, saved["per_step"], strict=True)):
        assert step == record["step"]
        assert torch.equal(raw["ids"], prefixes if raw["ids"].shape[1] == step+1 else prefixes[:, -1:])
        logp = raw["logp"]
        vocab = logp.shape[-1]
        values = logp.reshape(users, beams, vocab)+scores.unsqueeze(-1)
        tokens = torch.tensor(record["top40_tokens"], dtype=torch.long)
        parent = torch.tensor(record["top40_parents"], dtype=torch.long)
        expected = torch.tensor(record["top40_scores"], dtype=torch.float32)
        assert torch.equal(expected,captured_top40[step]["scores"])
        assert torch.equal(parent*vocab+tokens,captured_top40[step]["indices"])
        flat = values.flatten(1)
        selected = flat.gather(1, parent*vocab+tokens)
        # Masked-out candidates after the finite EOS choices carry -inf.
        finite = torch.isfinite(expected)
        assert torch.equal(selected[finite], expected[finite]), "cumulative scores differ"
        allowed = torch.tensor(slots[step] if step < 4 else [2])
        masked = torch.full_like(values, -torch.inf)
        masked[:, :, allowed] = values[:, :, allowed]
        assert torch.equal(masked.flatten(1).topk(40, dim=1).values, expected), "top40 pruning differs"
        result = scorer.process(prefixes, expected, tokens, parent, pad_token_id=0, eos_token_id=2)
        assert result["next_beam_indices"].tolist() == record["native_parents"]
        assert result["next_beam_tokens"].tolist() == record["native_tokens"]
        assert result["next_beam_scores"].tolist() == record["native_scores"]
        error = (raw["logits"].double().log_softmax(-1)-logp.double()).abs()
        assert float(error.max()) <= 0.000244140625, "FP64 logsoftmax exceeds predeclared FP32 engineering budget"
        errors.append(dict(step=step, full_vocabulary_logprob_max=float(error.max()),
                           finite_top40=int(finite.sum())))
        prefixes = torch.cat((prefixes.index_select(0,result["next_beam_indices"]), result["next_beam_tokens"][:, None]), 1)
        scores = result["next_beam_scores"].reshape(users, beams)
    final = scorer.finalize(prefixes, scores.flatten(), result["next_beam_tokens"], result["next_beam_indices"],
                            max_length=6, pad_token_id=0, eos_token_id=2)
    ids = final["sequences"][:, 1:].reshape(users, beams, 5).tolist()
    assert ids == saved["native_ids"]
    assert final["sequence_scores"].reshape(users,beams).tolist() == saved["native_scores"]
    fp32 = lambda value: struct.unpack("<f",struct.pack("<f",value))[0]
    for record in saved["final_rounding"]:
        cumulative = record["unnormalized_sum"]
        cuda = fp32(fp32(cumulative)*fp32(1./5.))
        native = fp32(float(cumulative)/5.)
        assert cuda == record["cuda_fp32_reciprocal_result"]
        assert native == record["hf_python_divide_then_fp32"]
        actual = cuda if record["production_device"] == "cuda" else native
        assert actual-native == record["difference"]
    return dict(path=str(path), status="PASS", users=users, ordered_candidates=users*beams,
                native_scores_exact=True, all_five_top40_pruning_scores_exact=True,
                final_rounding_each_order_exact=True, per_step=errors)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("roots", type=Path, nargs="+")
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(4)
    item_index = json.loads(args.index.read_text())
    names = sorted({token for sid in item_index.values() for token in sid})
    name_to_id = {name:i+32000 for i,name in enumerate(names)}
    slots = [sorted({name_to_id[sid[i]] for sid in item_index.values()}) for i in range(4)]
    reports = []
    for root in args.roots:
        paths = [root] if (root/"same-logits.pt").exists() else sorted(root.glob("native-*"))
        for path in paths:
            reports.append(run(path, slots))
    assert reports
    args.output.write_text(json.dumps(dict(status="PASS", reports=reports,
        index_path=str(args.index), index_sha256=hashlib.sha256(args.index.read_bytes()).hexdigest()), indent=2)+"\n")
    print(json.dumps(dict(status="PASS", beam_fixtures=len(reports), ordered_candidates=sum(x["ordered_candidates"] for x in reports))))


if __name__ == "__main__":
    main()
