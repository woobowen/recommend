"""Read-only, post-failure diagnosis on the frozen bounded 7B selection."""

import argparse
import os
from pathlib import Path
import time

import torch

from lc_rec.beauty_history_attention.evaluate import read_replay
from lc_rec.beauty_history_attention.formal import REPLAY
from lc_rec.beauty_history_attention.identity import require, sha
from lc_rec.beauty_history_attention.prediction_store import atomically_write_json, read_json
from .data import Data
from .generate import BEAMS, beam, padded, visibility_probe
from .state import build, load_exact
from .train import event, memory
from .train_config import CONFIG, config_at


class ProjectOnce:
    """Use the cached path's cross projection with either decoder execution."""

    def __init__(self, model):
        self.model = model

    def encode(self, ids, mask):
        memory_tensor = self.model.encode(ids, mask)
        self.projected = {name: tuple(t.repeat_interleave(BEAMS, 0) for t in entries)
                          for name, entries in self.model.project_memory(memory_tensor).items()}
        return memory_tensor

    def decode(self, ids, source, mask, *, past, projected, cache):
        return self.model.decode(ids, source, mask, past=past, projected=self.projected, cache=cache)


def compare_variants(variants):
    root = [{tuple(ids): score for ids, score in group} for group in variants["cached_batched"]]
    result = {}
    for name, groups in variants.items():
        comparisons = []
        for actual, expected in zip(groups, root, strict=True):
            values = {tuple(ids): score for ids, score in actual}
            common = values.keys() & expected.keys()
            comparisons.append(dict(common=len(common), all_path_rank_equal=list(values) == list(expected),
                                    max_common_abs=max((abs(values[x]-expected[x]) for x in common), default=None),
                                    baseline_20th_score=min(expected.values()), alternate_20th_score=min(values.values())))
        result[name] = comparisons
    return result


@torch.no_grad()
def identical_prefixes(model, sources, positions, variants):
    samples = []
    for i, source in enumerate(sources):
        sequences = sorted({tuple(ids) for group in variants.values() for ids, _ in group[i]})
        collected = []
        # Compare all completed sequences in the union of all comparison paths.
        # Exactly 20 decoder lanes keep test computation consistent with production.
        for offset in range(0, len(sequences), BEAMS):
            batch = sequences[offset:offset+BEAMS]
            target = torch.tensor(batch + [batch[-1]]*(BEAMS-len(batch)), device="cuda")
            decoded = torch.cat((torch.ones_like(target[:, :1]), target[:, :4]), dim=1)
            ids, mask = padded([source])
            wide_mask = mask.expand(BEAMS, -1)
            with torch.autocast("cuda", torch.bfloat16):
                mem = model.encode(ids, mask)
                projected = {name: tuple(t.expand(BEAMS, -1, -1, -1).contiguous() for t in kv)
                             for name, kv in model.project_memory(mem).items()}
                wide_mem = mem.expand(BEAMS, -1, -1)
                full, _ = model.decode(decoded, wide_mem, wide_mask, projected=projected)
                full_expanded, _ = model.decode(decoded, wide_mem, wide_mask)
                cache, cached = None, []
                for step in range(5):
                    logits, cache = model.decode(decoded[:, step:step+1], wide_mem, wide_mask,
                                                 past=cache, projected=projected, cache=True)
                    cached.append(logits)
                incremental = torch.cat(cached, dim=1)
            scores = {}
            for name, logits in (("reused_cross_full_self", full), ("recomputed_cross_full_self", full_expanded),
                                 ("reused_cross_cached_self", incremental)):
                logp = logits.double().log_softmax(-1)
                scores[name] = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1).cpu()
            delta = {
                "self_cache_logit_max": float((incremental-full).abs().max()),
                "cross_reuse_logit_max": float((full_expanded-full).abs().max()),
                "self_cache_allowed_logprob_max": [float(
                    (incremental[:, k].double().log_softmax(-1)[:, list(allowed)] -
                     full[:, k].double().log_softmax(-1)[:, list(allowed)]).abs().max())
                    for k, allowed in enumerate((*positions, (2,)))],
                "cross_reuse_allowed_logprob_max": [float(
                    (full_expanded[:, k].double().log_softmax(-1)[:, list(allowed)] -
                     full[:, k].double().log_softmax(-1)[:, list(allowed)]).abs().max())
                    for k, allowed in enumerate((*positions, (2,)))],
            }
            collected.append(dict(sequences=batch, per_token_logprob={
                name: score[:len(batch)].tolist() for name, score in scores.items()}, **delta))
        samples.append(collected)
    return samples


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--config", type=Path, default=CONFIG)
    args.add_argument("--scope", choices=("preflight",), required=True)
    args.add_argument("--source-commit", required=True)
    args.add_argument("--training", type=Path, required=True)
    args.add_argument("--assignment", type=Path, required=True)
    args.add_argument("--output", type=Path, required=True)
    cfg = args.parse_args()
    require(os.environ.get("GRID_JOB_ID") and os.environ.get("BEAUTY_ED_SCOPE") == "preflight",
            "diagnostic must be an independent bounded request")
    torch.set_num_threads(4)
    started = time.monotonic()
    config = config_at(cfg.config)
    training = read_json(cfg.training / "complete.json")
    require(training["scope"] == "preflight", "diagnostic expected actual bounded selection")
    state = cfg.training / training["selected_file"]
    require(sha(state) == training["selected_sha256"], "selection hash changed")
    here = Path(__file__).resolve().parent
    original = here.parents[2] / training["binding"]["source_commit"] / "lc_rec" / here.name
    hashes = {name: sha(here / name) for name in
              ("model.py", "state.py", "data.py", "generate.py", "config.json")}
    require(all(sha(original / name) == digest for name, digest in hashes.items()), "frozen reproduction differs")
    cfg.output.mkdir()
    data = Data(config)
    _, rows, _ = read_replay(REPLAY, read_json(Path(config["evaluation_config"])))
    assignment = read_json(cfg.assignment)
    extremes = tuple(fn(assignment, key=lambda i: rows[i]["encoded_length"]) for fn in (min, max))
    sources = [data.tokenizer(data.test[i]["input_ids"])["input_ids"] for i in extremes]
    model, _ = build(config, data.tokenizer, quantized=False)
    payload = torch.load(state, map_location="cpu", weights_only=True)
    require(payload["selection"] == training["best"] and payload["binding"] == training["binding"]
            and payload["binding"]["tokenizer"] == data.tokenizer_identity,
            "diagnostic load identity")
    load_exact(model, payload["trainable"])
    del payload
    model.eval()
    batch = padded(sources)
    variants = {
        "cached_batched": beam(model, *batch, data.positions)[0],
        "uncached_batched": beam(model, *batch, data.positions, use_cache=False)[0],
        "uncached_self_same_projected_cross": beam(ProjectOnce(model), *batch, data.positions, use_cache=False)[0],
        "cached_left_padding": beam(model, *padded(sources, left=True), data.positions)[0],
        "cached_single": [beam(model, *padded([source]), data.positions)[0][0] for source in sources],
    }
    summary = compare_variants(variants)
    event("diagnostic_cohort", users=extremes, comparison=summary)
    atomically_write_json(cfg.output / "raw-beam-candidates.json", variants)
    paths = identical_prefixes(model, sources, data.positions, variants)
    atomically_write_json(cfg.output / "raw-forced-prefix-scores.json", paths)
    visibility = visibility_probe(model, sources, data)
    summary = dict(status="DIAGNOSTIC_ONLY", cohorts=summary, visibility=visibility,
                   users=extremes, source_lengths=list(map(len, sources)), hashes=hashes,
                   selection=training["selected_sha256"], elapsed_seconds=time.monotonic()-started,
                   resource=memory("diagnostic_final"))
    atomically_write_json(cfg.output / "summary.json", summary)
    event("diagnostic_complete", **summary)


if __name__ == "__main__":
    main()
