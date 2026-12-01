"""Bounded real eager mask/cache/beam checks and five-condition CPU evaluation."""
import argparse
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from lc_rec.beauty_history_attention import evaluate as shared
from lc_rec.beauty_history_attention.final_preflight import physical_gpu, resource_record
from lc_rec.beauty_history_attention.identity import atomic_json, require, sha, verify_adapter_identity
from lc_rec.beauty_history_attention.train import verify_checkpoint
from lc_rec.shuffle_v2 import beauty

from . import evaluate, settings as s


def probe(adapter, output):
    import torch
    from lc_rec.beauty_history_attention.inference_probe import b_probe, sample

    config = evaluate.load_config(SimpleNamespace(config=s.EVAL_CONFIG))
    baseline = config["baseline"]
    _, rows, _ = evaluate.read_replay(s.REPLAY, config)
    source = beauty.frozen_dependency(config, Path(baseline["entry"]))
    author = source.author_source(baseline["source-root"])
    index, _, _, _ = source.catalog_and_users(baseline["data-root"])
    sys.path.insert(0, str(author))
    from collator import TestCollator
    from data import SeqRecDataset
    from utils import set_seed

    torch.cuda.set_device(0)
    torch.cuda.reset_peak_memory_stats()
    set_seed(42)
    report = {"adapter": str(adapter), "checkpoint_sha256": sha(adapter / shared.CHECKPOINT)}
    model, tokenizer = shared.load_inference(adapter, report, config, source, author, index)
    args = SimpleNamespace(dataset="Instruments", data_path=baseline["data-root"], max_his_len=20,
                           his_sep=", ", index_file=".index.json", add_prefix=False)
    dataset = SeqRecDataset(args, mode="test", sample_num=-1)
    dataset.set_prompt(0)
    settings, report["generation"] = shared.generation_settings(model)
    case_index = max(range(len(rows)), key=lambda i: rows[i]["visible_history_length"])
    case = sample(dataset, tokenizer, TestCollator(args, tokenizer), rows, case_index)
    report["probe"] = b_probe(model.get_base_model(), model, tokenizer, source,
                              dataset.get_prefix_allowed_tokens_fn(tokenizer), settings, case)
    report.update(status="PASS", row_idx=case_index, peak_reserved_bytes=torch.cuda.max_memory_reserved())
    atomic_json(output, report)


def generate(args):
    training = args.upstream / "training"
    adapter = training / "preflight_adapter"
    loaded = verify_adapter_identity(adapter, scope="PREFLIGHT", mode="bidirectional", profile=s.PROFILE)
    config_sha = sha(s.TRAIN_CONFIG)
    require(loaded["config_sha256"] == config_sha, "preflight training config changed")
    chosen = loaded["checkpoint_source"]
    directory = Path(chosen["path"])
    require(directory.parent == training and sha(directory / "complete.json") == chosen["complete_sha256"],
            "preflight adapter source checkpoint mismatch")
    verify_checkpoint(directory, loaded["run_commit"], config_sha, "bidirectional", s.PROFILE)
    with physical_gpu() as resources:
        atomic_json(args.output / "resources-start.json", resources)
        # Probe in a subprocess so its installed hooks, cache and allocator
        # cannot affect the fresh generation model or its measurements.
        import subprocess
        subprocess.run([sys.executable, "-B", "-m", __spec__.name, "--stage", "probe", "--commit",
                        args.commit, "--output", str(args.output / "probe.json"), "--upstream", str(adapter)],
                       check=True, stdin=subprocess.DEVNULL)
        import torch
        common = dict(adapter=adapter, output=args.output / "generation", max_seconds=480,
                      purpose="preflight", run_commit=args.commit, sample_budget=16, chunk_users=8)
        evaluate.run("generate", **common, stop_after_chunks=1)
        torch.cuda.empty_cache()
        evaluate.run("generate", **common)
        atomic_json(args.output / "resources-end.json", resource_record())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("generation-pilot", "metrics-pilot", "probe"), required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    args = parser.parse_args()
    require(not sys.flags.optimize and s.SNAPSHOT.name == args.commit, "fixed deployment required")
    s.preflight_destination(args.output)
    s.preflight_destination(args.upstream)
    if args.stage == "probe":
        probe(args.upstream, args.output)
        return
    args.output.mkdir(exist_ok=False)
    started = time.monotonic()
    if args.stage == "generation-pilot":
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == s.GPU, "verified GPU must be selected")
        generate(args)
    else:
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU evaluation requires CUDA hidden")
        evaluate.run("metrics", predictions=args.upstream / "generation", output=args.output / "metrics",
                     purpose="preflight", evaluation_commit=args.commit)
        from . import compare

        profile = shared.verify_final(args.upstream / "generation")["history_attention"]
        compare.run(SimpleNamespace(generation=args.upstream / "generation", metrics=args.output / "metrics",
                                    data_root=s.DATA / "Instruments", replay_dir=s.REPLAY, run_commit=args.commit,
                                    checkpoint_commit=profile["run_commit"], purpose="preflight",
                                    historical_export=s.HISTORY_EXPORT, historical_results=s.HISTORY_RESULTS,
                                    beauty_metrics=compare.BEAUTY_METRICS, output=args.output / "comparison"))
    atomic_json(args.output / "complete.json", {"stage": args.stage, "wall_seconds": time.monotonic() - started})


if __name__ == "__main__":
    main()
