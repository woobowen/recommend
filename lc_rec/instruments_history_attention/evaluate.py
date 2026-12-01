"""Instruments bindings for the verified history generation and evaluation runtime."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

from lc_rec.beauty_history_attention import evaluate as shared
from lc_rec.beauty_history_attention.identity import require, sha
from lc_rec.shuffle_v2 import core
from lc_rec.shuffle_v2.evaluate import derive_evaluator

from . import settings as s


def load_config(args):
    require(Path(args.config).resolve() == s.EVAL_CONFIG, "use the frozen Instruments evaluation config")
    overlay = shared.read(s.EVAL_CONFIG)
    config = shared.read(s.A_V2_CONFIG)
    require(overlay["dataset"] == "Instruments" and config["users"] == s.USERS
            and config["vocab_sha256"] == s.PROFILE.vocab_sha256, "Instruments V2 config identity")
    config["dataset"] = overlay["dataset"]
    config["baseline"].update(overlay["baseline"])
    config["gpu_environment"] = s.ENV
    for role, (relative, digest) in overlay["frozen_dependencies"].items():
        path = s.LC / relative
        config[role] = str(path)
        config["files"].append({"path": str(path), "sha256": digest})
    config["files"].append({
        "path": str(Path(config["baseline"]["normal_test_dir"]) / "rank0.json"),
        "sha256": overlay["normal_rank0_sha256"],
    })
    return config


def read_replay(root, config):
    require(root.resolve() == s.REPLAY, "use the original Instruments A Shuffle V2 replay")
    files = {"audit.json": root / "audit.json", "inputs.jsonl": root / "inputs.jsonl", "single_shard": s.SHARD}
    require({name: sha(path) for name, path in files.items()} == s.REPLAY_SHA, "historical replay bytes changed")
    audit, shard = shared.read(files["audit.json"]), shared.read(s.SHARD)
    with files["inputs.jsonl"].open() as stream:
        rows = [json.loads(row) for row in stream]
    require(audit["status"] == "PASS_CPU_V2_FULL" and audit.get("dataset", "Instruments") == "Instruments"
            and audit["items"] == s.PROFILE.items and audit["unique_sids"] == s.PROFILE.distinct_sids
            and audit["history_groups"] == config["groups"]
            and audit["protocol"] == core.PROTOCOL and shard["status"] == "PASS_SINGLE_SHARD_CPU"
            and len(rows) == audit["users"] == shard["users"] == config["users"]
            and audit["user_axis_sha256"] == config["user_axis_sha256"]
            and audit["tokenizer_vocab_sha256"] == config["vocab_sha256"]
            and audit["manifest_sha256"] == shard["manifest_sha256"] == s.REPLAY_SHA["inputs.jsonl"]
            and audit["full_rank_assignment_sha256"] == shard["normal_rank_assignment_sha256"]
            and all(i == row["row_idx"] for i, row in enumerate(rows)), "Instruments V2 replay identity")
    return audit, rows, shard


def assignments(config, users, identities):
    from torch.utils.data.distributed import DistributedSampler

    require({k: v["sha256"] for k, v in identities.items()} == s.PROFILE.assets,
            "generation assets differ from Instruments training")
    def order(rank, world):
        return list(DistributedSampler(range(len(users)), rank=rank, num_replicas=world,
                                       seed=0, shuffle=True, drop_last=True))
    single, ranks = order(0, 1), [order(i, 2) for i in (0, 1)]
    require([single[::2], single[1::2]] == ranks, "historical two-rank interleave changed")
    return single, ranks, None


def generation_guard(args):
    require(args.backend == "eager", "Instruments uses the verified native eager backend")
    if args.purpose == "preflight":
        s.preflight_destination(args.output)
        s.preflight_destination(args.adapter)
        return shared._formal_generation_guard(args)

    from .formal import verify_child, verify_selected_adapter
    plan = verify_child(args, args.run_commit, args.mode)
    require(args.output.resolve() == Path(plan["output_root"]) / "generation"
            and args.sample_budget is None and args.stop_after_chunks is None
            and args.chunk_users == shared.CHUNK_USERS
            and args.max_seconds == plan["budgets"]["generation_seconds"]
            and os.environ.get("CUDA_VISIBLE_DEVICES") == plan["gpu_uuid"],
            "generation differs from the authorized full plan")
    verify_selected_adapter(plan, args.adapter)
    return sha(args.plan)


def metrics_guard(args):
    if args.purpose == "preflight":
        s.preflight_destination(args.predictions)
        s.preflight_destination(args.output)
        return shared._formal_metrics_guard(args)

    from .formal import verify_child
    plan = verify_child(args, args.evaluation_commit, args.mode)
    root = Path(plan["output_root"])
    require(args.predictions.resolve() == root / "generation"
            and args.output.resolve() == root / f"attempt-r{args.attempt}" / "metrics",
            "metrics differ from the authorized attempt")
    return plan


def metrics_selection(args, plan, generation):
    from .formal import verify_selected_adapter
    from lc_rec.beauty_history_attention.formal import read_record

    receipt, _ = read_record(Path(plan["output_root"]) / "training-result.json")
    identity = verify_selected_adapter(plan, Path(receipt["adapter"]))
    binding = generation["prediction_binding"]
    require(generation["history_attention"] == identity
            and generation["checkpoint_manifest_sha256"] == receipt["adapter_manifest_sha256"]
            and generation["backend"] == "eager" and binding["plan_sha256"] == sha(args.plan)
            and binding["evaluation_config_sha256"] == plan["evaluation_config_sha256"],
            "evaluation generation identity differs from the selected Instruments adapter")


def derive_primary(text):
    derived = derive_evaluator(text, "primary")
    anchor = "                candidates = row['candidates']"
    require(derived.count(anchor) == 1, "frozen Instruments row-check anchor changed")
    return derived.replace(anchor, "                args.check_row(row)\n" + anchor)


def bind_primary(source, commit, stage):
    source.RUN = commit
    source.PRED = [(row["bytes"], row["sha256"]) for row in stage["prediction_files"]]


PROFILE = shared.EvaluationProfile(
    s.PROFILE, s.V2_COMMIT, s.REPLAY_SHA, read_replay, assignments, load_config, generation_guard,
    metrics_guard, metrics_selection, derive_primary, bind_primary, verify_bidirectional_runtime=True, paired_config=s.A_V2_CONFIG,
)


def run(phase, **options):
    args = SimpleNamespace(config=s.EVAL_CONFIG, replay_dir=s.REPLAY, backend="eager",
                           mode="bidirectional", plan=None, formal_authorization=None,
                           formal_authorization_sha256=None, attempt=None, sample_budget=None,
                           stop_after_chunks=None, chunk_users=shared.CHUNK_USERS)
    vars(args).update(options)
    (shared.generate if phase == "generate" else shared.metrics)(args, PROFILE)
