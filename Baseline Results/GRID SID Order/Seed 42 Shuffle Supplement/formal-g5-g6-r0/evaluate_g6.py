"""Evaluate the original G6 best checkpoint on selected V2 conditions."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

from shuffle import LEVELS, PROTOCOL, SHUFFLE_SEED, expected_tokens, shifted, source_positions, verify_input

HERE = Path(__file__).resolve().parent
BASELINE = Path(os.environ["GRID_FROZEN_DOWNSTREAM"]).resolve()
sys.path.extend((str(BASELINE), str(BASELINE / "native")))
import run_normal as original
from candidates import rows, score_words, scores
from data_assets import PREPARED, SPLITS, load, sha, write
from evaluate import FP32_TOLERANCE, coverage, native, stable_order, unified

TOTAL_USERS = 24772
TOTAL_ITEMS = 9922
def sequences(path):
    raw = load(path)
    assert set(raw) == {str(uid) for uid in range(TOTAL_USERS)}
    series = [raw[str(uid)] for uid in range(TOTAL_USERS)]
    counts = Counter(item for seq in series for item in seq)
    assert set(counts) == set(range(TOTAL_ITEMS)) and min(counts.values()) == 5
    assert counts.total() == 206153 and min(map(len, series)) == 5
    assert all(len(seq) == len(set(seq)) for seq in series)
    return series


def user_axis(path):
    raw = load(path)
    if "user_to_global_row_idx" in raw:
        raw = raw["user_to_global_row_idx"]
    result = {int(uid): idx for uid, idx in raw.items()}
    assert set(result) == set(result.values()) == set(range(TOTAL_USERS))
    assert all(type(idx) is int for idx in result.values())
    return result


def sid_codes(path):
    import torch
    sid = torch.load(path, map_location="cpu", weights_only=True)
    if sid.shape != (4, TOTAL_ITEMS) or sid.dtype != torch.int64:
        raise ValueError(f"Invalid SID axis or dtype: {sid.shape}, {sid.dtype}")
    if not (int(sid.min()) >= 0 and int(sid.max()) < 256):
        raise ValueError("Code outside the native vocabulary")
    codes = list(map(tuple, sid.T.tolist()))
    if len(set(codes)) != TOTAL_ITEMS:
        raise ValueError("Complete SIDs must be unique")
    counts = Counter(code[:3] for code in codes)
    seen = Counter()
    for code in codes:
        prefix = code[:3]
        seen[prefix] += 1
        if code[3] != (0 if counts[prefix] == 1 else seen[prefix]):
            raise ValueError("Fourth code differs from native ordered disambiguation")
    return codes


def check_binding(args):
    root = args.bound / PREPARED
    binding = load(args.bound / "binding.json")
    assert binding["mode"] == "formal"
    for key, artifact in {
        "sid_sha256": root / "semantic_ids.pt", "gate_sha256": args.sid / "sid_gate.json",
        "interactions_sha256": args.inputs / "Instruments.inter.json",
        "user_axis_sha256": args.inputs / "user_axis.json", "identity_sha256": args.inputs / "item_identity.jsonl",
        "catalog_sha256": root / "catalog.json",
    }.items():
        assert sha(artifact) == binding[key], artifact
    assert sha(args.sid / "semantic_ids.pt") == binding["sid_sha256"]
    assert set(binding["native_readback"]) == {f"data/{split}" for split in SPLITS}
    for folder, record in binding["native_readback"].items():
        assert sha(root / folder / "part-00000.tfrecord.gz") == record["sha256"]
    assert (args.bound / "full_cpu_replay.json").is_file()
    return binding



SOURCE_COMMIT = "b08c63940f5351dce63dc4cb8a0f9c6f1d8ac86e"
BEST = "64817119df777563fc8ca84f246099c96d35854d7de0620e38932d5221192087"
STATE = "6ddd392a517717d51a0a875d2bf35aa2d456553fa9aa32bfff971fc4bce09883"
BINDING = "d3faa51f4335510ba20259070157e4e8789b470bb1d46f26156cd80ea6ab03be"
SID = "e1cc4d2b0fddb7a48d9a26f5e99d338965590657ddaa18ec90fa3814806e948e"
BEST_FILE = "checkpoints/checkpoint_epoch=000_step=005700.ckpt"
CONDITIONS = ("Shuffle2", "Shuffle3b")
BATCH_SIZE = 8


def config(args, output):
    from omegaconf import OmegaConf, open_dict
    cfg, overrides = original.configure(args.bound, output, preflight=False)
    assert cfg.seed == 42 and cfg.model.eval_seed == 2026
    assert cfg.model.top_k_for_generation == 10
    assert cfg.ckpt_path is None and not cfg.model.shuffle_embedding_on_test
    assert cfg.data_loading.test_dataloader_config.dataloader.batch_size_per_device == BATCH_SIZE
    if args.smoke_batches:
        with open_dict(cfg.trainer):
            cfg.trainer.limit_test_batches = args.smoke_batches
        overrides.append(f"bounded: trainer.limit_test_batches={args.smoke_batches}")
    OmegaConf.save(cfg, output / "effective_config.yaml", resolve=True)
    write(output / "overrides.json", overrides)
    return cfg


class EncoderV2:
    """Scope the shared-table prehook to this model's encoder call."""
    def __init__(self, model, series, codes, row_map, condition, detailed):
        self.model = model
        self.series = series
        self.codes = codes
        self.row_map = row_map
        self.condition = condition
        self.detailed = detailed
        self.calls = []

    def forward(self, attention_mask, input_ids, user_id, output_attentions=False):
        import torch
        m = self.model
        assert m.is_testing and not m.training and not m.shuffle_embedding_on_test
        assert not output_attentions and m.num_hierarchies == 4 and m.num_embeddings_per_hierarchy == 256
        user = user_id[:, 0].detach().cpu().tolist()
        inputs = input_ids.detach().cpu().tolist()
        masks = attention_mask.detach().cpu().tolist()
        before, after, orders = [], [], []
        for uid, values, mask in zip(user, inputs, masks, strict=True):
            history = self.series[uid][-21:-1]
            verify_input(values, mask, history, self.codes)
            raw = shifted(values, mask)
            plan = list(source_positions(self.condition, self.row_map[uid], len(history)))
            before.append(raw)
            after.append(expected_tokens(raw, len(history), plan))
            orders.append(plan)
        table = m.get_embedding_table("encoder")
        visited = []
        embeddings = []

        def adapt(module, arguments):
            (native_tokens,) = arguments
            assert native_tokens.detach().cpu().tolist() == before
            visited.append(1)
            if before != after:
                return (native_tokens.new_tensor(after),)
            return None

        def observe_table(module, arguments, output):
            (tokens,) = arguments
            assert tokens.detach().cpu().tolist() == after
            embeddings.append(output)

        def observe_encoder(module, args, kwargs):
            values, mask = kwargs["sequence_embedding"], kwargs["attention_mask"]
            assert len(embeddings) == 1
            assert torch.equal(values.reshape(len(user), 30, 5, -1)[:, :, :4].reshape_as(embeddings[0]),
                               embeddings[0])
            assert torch.equal(values[:, 4::5], m.sep_token.expand_as(values[:, 4::5]))
            reshaped = attention_mask.reshape(len(user), 30, 4)
            assert torch.equal(mask, torch.cat((reshaped, reshaped[:, :, -1:]), dim=2).reshape(len(user), 150))

        with ExitStack() as hooks:
            hooks.enter_context(table.register_forward_pre_hook(adapt))
            if self.detailed:
                hooks.enter_context(table.register_forward_hook(observe_table))
                hooks.enter_context(m.encoder.register_forward_pre_hook(observe_encoder, with_kwargs=True))
            result = self.native_forward(attention_mask=attention_mask, input_ids=input_ids,
                                         user_id=user_id, output_attentions=output_attentions)
        assert visited == [1]
        self.calls.append((user, before, after, orders))
        return result

    def take(self, users):
        assert len(self.calls) == 2 and self.calls[0] == self.calls[1], "Loss/generate encoder interventions differ"
        result = self.calls[0]
        self.calls.clear()
        assert result[0] == users
        return result[1:]


def evaluate_condition(args):
    import lightning as L
    import torch
    from src.utils.launcher_utils import pipeline_launcher

    binding = check_binding(args)
    best = load(args.training / "best.json")
    assert best["mode"] == "formal" and best["best_step"] == 5700
    assert best["file"] == BEST_FILE and best["sha256"] == BEST and best["state_sha256"] == STATE
    assert best["sid_sha256"] == binding["sid_sha256"] == SID
    assert best["binding_sha256"] == sha(args.bound / "binding.json") == BINDING
    path = (args.training / best["file"]).resolve()
    assert path.is_relative_to(args.training.resolve()) and sha(path) == best["sha256"]
    expected = list(range(args.smoke_batches * BATCH_SIZE if args.smoke_batches else TOTAL_USERS))
    series = sequences(args.inputs / "Instruments.inter.json")
    codes = sid_codes(args.bound / PREPARED / "semantic_ids.pt")
    row_map = user_axis(args.inputs / "user_axis.json")
    output = args.output
    output.mkdir(parents=True)
    cfg = config(args, output)
    condition = args.condition

    def testing(run, save):
        model, trainer = run.model, run.trainer
        original.model_identity(model, codes)
        model.strict_loading = True
        saved_load = model.load_state_dict
        loads = []
        ranks = {}
        checks = Counter()
        adapter = EncoderV2(model, series, codes, row_map, condition, detailed=bool(args.smoke_batches))
        adapter.native_forward = model.encoder_forward_pass

        def load_state(values, strict=True, **kwargs):
            assert strict is True and original.state_digest(values) == best["state_sha256"]
            result = saved_load(values, strict=True, **kwargs)
            assert not result.missing_keys and not result.unexpected_keys
            assert original.state_digest(model.state_dict()) == best["state_sha256"]
            loads.append({"strict": True, "keys": len(values), "checkpoint_sha256": best["sha256"],
                          "state_sha256": best["state_sha256"]})
            return result

        def collect_rank(key, value):
            assert key not in ranks
            ranks[key] = value.detach().cpu().tolist()

        seen = []
        started = time.monotonic()
        filename = output / "candidates.jsonl"
        measured = hashlib.sha256()
        with ExitStack() as stack:
            stream = stack.enter_context(filename.open("xb")) if save else None

            def capture(inputs, labels, ids, probabilities):
                user_ids = inputs.transformed_sequences["user_id"][:, 0].detach().cpu().tolist()
                values = inputs.transformed_sequences["sequence_data"].detach().cpu().tolist()
                masks = inputs.mask.detach().cpu().tolist()
                target = labels.labels["sequence_data"].reshape(-1, 4).detach().cpu().tolist()
                assert probabilities.dtype == torch.float32
                assert list(ids.shape) == [len(user_ids), 10, 4]
                assert list(probabilities.shape) == [len(user_ids), 10]
                assert set(ranks) == {"recall@5", "recall@10", "ndcg@5", "ndcg@10"}
                histories = [series[uid][-21:-1] for uid in user_ids]
                before, after, orders = adapter.take(user_ids)
                for i, (uid, sid_list, score_list) in enumerate(zip(user_ids, ids.cpu().tolist(), probabilities.cpu().tolist())):
                    hist, target_item = histories[i], series[uid][-1]
                    verify_input(values[i], masks[i], hist, codes)
                    assert target[i] == list(codes[target_item])
                    checks["history_groups"] += len(hist)
                    checks["nonidentity_draws"] += sum(index != 0 for _, index, _ in orders[i])
                    checks["changed_token_groups"] += sum(
                        before[i][j:j+4] != after[i][j:j+4] for j in range(0, 4 * len(hist), 4))
                    record = {"user_id": str(uid), "global_row": row_map[uid], "mode": condition,
                              "target_item_id": target_item, "target_sid": target[i],
                              "history_item_ids": hist, "input_ids": values[i], "input_mask": masks[i],
                              "offset_ids_before": before[i], "offset_ids_after": after[i],
                              "draws": orders[i], "ids": sid_list, "scores_f32le": score_words(score_list),
                              "native_topk": {key: index[i] for key, index in ranks.items()}}
                    line = json.dumps(record, separators=(",", ":"), allow_nan=False).encode() + b"\n"
                    measured.update(line)
                    if stream is not None:
                        stream.write(line)
                seen.extend(user_ids)
                checks[f"batch_size_{len(user_ids)}"] += 1
                if save and (len(seen) % 800 == 0 or len(seen) == len(expected)):
                    stream.flush()
                    temporary = output / "progress.tmp"
                    write(temporary, {"done": len(seen), "total": len(expected),
                                      "condition": condition, "elapsed_seconds": time.monotonic() - started})
                    temporary.replace(output / "progress.json")
                ranks.clear()

            stack.enter_context(patch.object(model, "normal_candidate_sink", capture, create=True))
            for key, metric in model.evaluator.metrics.items():
                stack.enter_context(patch.object(metric, "normal_rank_sink",
                                                lambda value, key=key: collect_rank(key, value), create=True))
            stack.enter_context(patch.object(model, "encoder_forward_pass", adapter.forward))
            stack.enter_context(patch.object(model, "load_state_dict", load_state))
            L.seed_everything(original.EVAL_SEED, workers=True)
            metrics, = trainer.test(model, datamodule=run.datamodule, ckpt_path=str(path))
        assert len(loads) == 1 and not model.shuffle_calls and not adapter.calls
        assert all(math.isfinite(v) for v in metrics.values())
        coverage(seen, expected)
        assert checks["batch_size_8"] == len(expected) // BATCH_SIZE
        assert checks["batch_size_4"] == (0 if args.smoke_batches else 1)
        assert not save or sha(filename) == measured.hexdigest()
        return {"metrics": metrics, "seconds": time.monotonic() - started, "checks": dict(checks),
                "reload": loads[0], "candidate_sha256": measured.hexdigest(),
                "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
                "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved()}

    with pipeline_launcher(cfg) as run:
        receipt = testing(run, save=True)
    if args.smoke_batches:
        with pipeline_launcher(cfg) as run:
            shadow = testing(run, save=False)
        assert shadow["metrics"] == receipt["metrics"]
        assert shadow["candidate_sha256"] == receipt["candidate_sha256"], "Candidate capture changed evaluation"
        receipt["persistence_disabled_comparison"] = shadow
    receipt["job_mode"] = "bounded" if args.smoke_batches else "formal"
    receipt["execution_source_origin"] = SOURCE_COMMIT
    receipt["history_shuffle_protocol"] = PROTOCOL
    receipt["history_shuffle_seed"] = SHUFFLE_SEED
    receipt["active_positions_1_based"] = [i + 1 for i in LEVELS[condition]]
    receipt["effective_config_sha256"] = sha(output / "effective_config.yaml")
    receipt["binding_sha256"] = BINDING
    receipt["eval_seed"] = original.EVAL_SEED
    receipt["sid_sha256"] = binding["sid_sha256"]
    write(output / "native_evaluation.json", receipt)
    with (output / "per_user_metrics.jsonl").open("x", encoding="utf-8") as stream:
        result = replay_candidates(output / "candidates.jsonl", condition, series, codes, row_map,
                                   expected, receipt["metrics"], stream)
    write(output / "offline_evaluation.json", result)


def replay_candidates(path, condition, series, codes, row_map, uids, native_metrics, stream=None):
    sizes = Counter(codes)
    result_rows = list(rows(path))
    coverage([int(row["user_id"]) for row in result_rows], uids)
    populations = {"native": [], "unified": []}
    checks = Counter()
    for record, uid in zip(result_rows, uids, strict=True):
        hist = series[uid][-21:-1]
        target = codes[series[uid][-1]]
        assert record["mode"] == condition and record["global_row"] == row_map[uid]
        assert record["target_item_id"] == series[uid][-1] and record["target_sid"] == list(target)
        assert record["history_item_ids"] == hist
        verify_input(record["input_ids"], record["input_mask"], hist, codes)
        before = shifted(record["input_ids"], record["input_mask"])
        plans = list(source_positions(condition, row_map[uid], len(hist)))
        assert record["draws"] == json.loads(json.dumps(plans))
        assert record["offset_ids_before"] == before
        assert record["offset_ids_after"] == expected_tokens(before, len(hist), plans)
        values = scores(record)
        assert all(math.isfinite(v) and 0 <= v <= 1 for v in values)
        sids = [tuple(sid) for sid in record["ids"]]
        assert len(sids) == 10 and all(len(sid) == 4 and all(type(v) is int and 0 <= v < 256 for v in sid) for sid in sids)
        order = stable_order(values)
        nat = native(record, values)
        uni, first = unified([sids[i] for i in order], target, sizes)
        populations["native"].append(nat)
        populations["unified"].append(uni)
        if stream is not None:
            stream.write(json.dumps({"global_row": row_map[uid], "user_id": str(uid), "unified_order": order,
                                     "first_sid_rank": first, "native": nat, **uni}, allow_nan=False) + "\n")
        checks.update(candidates=10, out_of_catalog=sum(sid not in sizes for sid in sids),
                      duplicate_sids=10 - len(set(sids)), tied_score_rows=len(set(values)) != 10,
                      native_stable_order_differences=any(v != order[:len(v)] for v in record["native_topk"].values()),
                      collision_target_rows=sizes[target] > 1)
    averages = {group: {key: math.fsum(row[key] for row in population) / len(uids)
                        for key in population[0]} for group, population in populations.items()}
    differences = {key: abs(val - native_metrics["test/" + key]) for key, val in averages["native"].items()}
    assert max(differences.values()) <= FP32_TOLERANCE
    assert checks["candidates"] == 10 * len(uids)
    return {"coverage": len(uids), "counts": dict(checks), "metrics": averages, "native_abs_delta": differences}



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", required=True, choices=CONDITIONS)
    for name in ("inputs", "sid", "bound", "training", "output"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke-batches", type=int, choices=range(1, 5))
    mode.add_argument("--formal", action="store_true")
    args = parser.parse_args()
    os.environ.update(OMP_NUM_THREADS="4", TF_CPP_MIN_LOG_LEVEL="3", TF_NUM_INTRAOP_THREADS="2",
                      TF_NUM_INTEROP_THREADS="2", CUBLAS_WORKSPACE_CONFIG=":4096:8", HYDRA_FULL_ERROR="1",
                      PROJECT_ROOT=str(original.NATIVE_ROOT))
    import torch
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.set_float32_matmul_precision("medium")
    assert torch.cuda.device_count() == 1
    assert original.verify_sources()
    dependency_receipt = load(HERE / "frozen-source-check.json")
    for source in dependency_receipt:
        relative = Path(source["path"])
        if relative.parent.name == "letter_instruments_grid_normal":
            if relative.name == "run_normal.py":
                frozen = BASELINE / "run_normal.original"
                assert sha(frozen) == source["sha256"], relative
                previous = b"                value = value.replace(old, new)"
                migrated = b"                if old in value:\n                    return value.replace(old, new)"
                assert frozen.read_bytes().count(previous) == 1
                assert (BASELINE / relative.name).read_bytes() == frozen.read_bytes().replace(previous, migrated)
            else:
                assert sha(BASELINE / relative.name) == source["sha256"], relative
    evaluate_condition(args)


if __name__ == "__main__":
    main()
