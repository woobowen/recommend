"""Audit the fixed Instruments sample flow and all five historical evaluation inputs."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import sys
from types import SimpleNamespace

from lc_rec.a0_beauty.single_gpu_training import (
    audit_serial_epoch, build_serial_sampler, execution_schedule,
)
from lc_rec.beauty_history_attention.attention import allowed_edges
from lc_rec.beauty_history_attention.historical_replay import sampler_replay
from lc_rec.beauty_history_attention.identity import (
    atomic_json, require, sha, source_identity, tokenizer_identity, verify_assets, verify_base_model,
)
from lc_rec.beauty_history_attention.inputs import HistoryCollator
from lc_rec.beauty_history_attention.train import VENDOR, VENDOR_HASHES, load_config
from lc_rec.shuffle.core import canonical_sha256, transform as verify_history
from lc_rec.shuffle_v2 import core

from .settings import (
    A_COMMIT, DATA, EPOCH_STEPS, HISTORY_EXPORT, MODEL, PROFILE, REPLAY, REPLAY_SHA, SHARD, TRAIN_CONFIG,
    USERS, preflight_destination,
)

HISTORY_TRAIN = Path("/data/bwwu/lc-rec/a0-normal-20261111/formal_seed42/training")
MODES = ("normal", *core.MODES)


def read(path):
    return json.loads(path.read_bytes())


def digest(value):
    return hashlib.sha256(value).hexdigest()


def tensor_digest(tensor):
    return digest(tensor.numpy().tobytes())


def row_axis_sha(rows):
    return digest(json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode())


def sequences():
    folder = DATA / PROFILE.dataset
    index, inter, items = (read(folder / f"Instruments.{kind}.json") for kind in ("index", "inter", "item"))
    id_axis = set(index)
    require(len(inter) == USERS and set(items) == id_axis, "Instruments item or user axis mismatch")
    require(all(str(item) in id_axis for seq in inter.values() for item in seq), "unmapped interaction")
    summary = {
        "users": len(inter), "items": len(index), "interactions": sum(map(len, inter.values())),
        "user_axis_sha256": row_axis_sha(list(inter)),
        "interactions_per_user": dict(sorted(Counter(map(len, inter.values())).items())),
        "distinct_full_sid": PROFILE.distinct_sids,
        "full_sid_multiplicity": dict(sorted(Counter(Counter(map(tuple, index.values())).values()).items())),
        "layer_token_counts": [len({sid[i] for sid in index.values()}) for i in range(4)],
        "declared_train_rows": sum(max(0, len(seq) - 3) for seq in inter.values()),
        "validation_targets": len(inter), "test_targets": len(inter),
    }
    require(summary["declared_train_rows"] == PROFILE.train_rows, "raw train split size mismatch")
    return index, inter, summary


def history_and_labels(batch, rows, sid_ids, eos):
    """Use author row identities to check all input SID IDs, labels and history bits."""
    for ids, valid, labels, history, row in zip(
        batch["input_ids"].tolist(), batch["attention_mask"].tolist(),
        batch["labels"].tolist(), batch["history_sid_mask"].tolist(), rows, strict=True,
    ):
        history_ids = [sid_ids[item] for item in row["inters"].split(", ")]
        history_ids = [token for item in history_ids for token in item]
        target = sid_ids[row["item"]]
        ids_used = sum(valid)
        require(valid == [1] * ids_used + [0] * (len(ids) - ids_used), "unexpected right padding")
        require(all(token == 0 for token in ids[ids_used:]), "padding token mismatch")
        sid_positions = [i for i, token in enumerate(ids[:ids_used]) if token >= 32000]
        require([ids[i] for i in sid_positions] == history_ids + target, "canonical history/target IDs differ")
        history_positions = {i for i in sid_positions[:len(history_ids)]}
        require(history == [i in history_positions for i in range(len(ids))], "history mask includes another token")
        supervised = [(i, label) for i, label in enumerate(labels) if label != -100]
        require(supervised == list(zip([*sid_positions[-4:], ids_used - 1], [*target, eos], strict=True)),
                "response-only target or EOS supervision mismatch")


def mask_boundaries(collator, sample, row, sid_ids, eos):
    import torch
    full = collator([sample])
    history_and_labels(full, [row], sid_ids, eos)
    history = full["history_sid_mask"]
    positions = history[0].nonzero().flatten().tolist()
    require(len(positions) >= 8, "need multiple history items for visibility check")
    valid = full["attention_mask"].bool()
    b = allowed_edges(valid, history, valid.shape[1], "bidirectional")
    a = allowed_edges(valid, history, valid.shape[1], "causal")
    expected_new_edges = torch.triu(history[:, :, None] & history[:, None, :], diagonal=1)
    require(torch.equal(b & ~a, expected_new_edges) and not (a & ~b).any(),
            "attention acquired edges outside the history SID block")
    require(b[0, positions[0], positions[4]] and not a[0, positions[0], positions[4]],
            "cross-item bidirectional edge absent")
    token_limit = positions[-3] + 1
    tokenizer = collator.tokenizer
    max_length = tokenizer.model_max_length
    try:
        tokenizer.model_max_length = token_limit
        truncated = collator([sample])
    finally:
        tokenizer.model_max_length = max_length
    require(torch.equal(truncated["input_ids"], full["input_ids"][:, :token_limit])
            and torch.equal(truncated["history_sid_mask"], history[:, :token_limit])
            and torch.all(truncated["labels"] == -100), "right truncation lost history/target boundary")
    return {
        "full_length": valid.shape[1], "real_history_sid_tokens": len(positions),
        "new_bidirectional_edges": int(expected_new_edges.sum()), "forced_right_truncation_length": token_limit,
        "forced_truncation_kept_history_sid_tokens": int(truncated["history_sid_mask"].sum()),
    }


def archived_batches(rank, schedule):
    path = HISTORY_TRAIN / f"events.rank{rank}.jsonl"
    windows = {}
    ends = []
    for raw in path.read_bytes().splitlines():
        event = json.loads(raw)
        if event["event"] == "batch":
            key = (event["step"] // EPOCH_STEPS[0] + 1, event["loader_yielded"])
            require(key not in windows and 1 <= key[1] <= schedule["full_epoch_microbatches"] // 2,
                    "historical batch window is ambiguous or out of range")
            windows[key] = event
        elif event["event"] == "epoch_end":
            ends.append(event["step"])
    require(tuple(ends) == EPOCH_STEPS, "historical update boundaries differ")
    return windows, {"path": str(path), "sha256": sha(path), "batches": len(windows)}


def checkpoint_rng(rank, epoch):
    import torch
    folder = HISTORY_TRAIN / f"checkpoint-{EPOCH_STEPS[epoch - 1]}"
    index = read(folder / "complete.json")
    path = folder / f"loader_state_{rank}.pth"
    entry = next(entry for entry in index["files"] if entry["path"] == path.name)
    require(index["run_commit"] == A_COMMIT and index["global_step"] == EPOCH_STEPS[epoch - 1]
            and path.stat().st_size == entry["bytes"] and sha(path) == entry["sha256"],
            "archived loader RNG identity mismatch")
    state = torch.load(path, map_location="cpu", weights_only=False)
    require(state["epoch_index"] == epoch - 1 and state["yielded"] == 8240
            and state["resume_epoch"] == epoch, "archived loader completion mismatch")
    return state


def sample_flow(train, collator, sid_ids, templates):
    import torch
    from accelerate.data_loader import BatchSamplerShard

    config_seed = 42
    training = train.datasets[0]
    schedule = execution_schedule(len(train))
    require(tuple(schedule["epoch_steps"]) == EPOCH_STEPS and schedule["tail_repeat_rows"] == 3,
            "Instruments training update plan mismatch")
    reference_generator = torch.Generator()
    active_generator = torch.Generator()
    sampler = build_serial_sampler(train, generator=active_generator)
    logs = [archived_batches(rank, schedule) for rank in (0, 1)]
    prompt_states = [random.Random(config_seed).getstate()] * 2
    result = {"schedule": schedule, "warmup_updates": math.ceil(.01 * schedule["max_steps"]),
              "optimizer_examples": 64, "sampler_initial_seed": int(active_generator.initial_seed()),
              "historical_logs": [source for _, source in logs], "epochs": []}
    probe_row = max(training.inter_data, key=lambda row: len(row["inters"]))
    prompt, answer = training._get_text_data(probe_row, templates[0])
    result["attention_and_truncation"] = mask_boundaries(
        collator, {"input_ids": prompt, "labels": answer}, probe_row, sid_ids, collator.tokenizer.eos_token_id,
    )
    result["historical_batch_tokenization_scope"] = (
        "Every training row in the first full epoch and each archived input/label hash window in all four epochs"
    )
    result["full_schedule_prompt_rng_scope"] = (
        "All scheduled per-rank rows and template draws, including native tail repeats and checkpoint RNG"
    )

    for epoch in range(1, 5):
        generator_begin = reference_generator.get_state()
        wanted = sampler_replay(torch, BatchSamplerShard, len(train), reference_generator, torch.utils.data)
        audit = audit_serial_epoch(list(sampler), len(train))
        logical_rows = audit.pop("historical_logical_rank_rows")
        require(wanted == logical_rows and torch.equal(reference_generator.get_state(), active_generator.get_state()),
                "serialized loader differs from native two-shard order or RNG")
        audit.update(epoch=epoch, rank_order_sha256=[row_axis_sha(rows) for rows in logical_rows],
                     training_execution_verified_microbatches=[])
        checks = []
        for rank, rows in enumerate(logical_rows):
            random.setstate(prompt_states[rank])
            python_begin = random.getstate()
            expected = random.Random()
            expected.setstate(python_begin)
            windows, _ = logs[rank]
            matched = []
            draws = Counter()
            verified_batches = 0
            for offset in range(0, len(rows), 8):
                key = (epoch, offset // 8 + 1)
                template_indices = [expected.randrange(len(templates)) for _ in range(8)]
                draws.update(template_indices)
                if epoch != 1 and key not in windows:
                    for _ in template_indices:
                        random.randint(0, len(templates) - 1)
                    continue
                ids = rows[offset:offset + 8]
                samples = [train[i] for i in ids]
                original_rows = [training.inter_data[i] for i in ids]
                rendered = [training._get_text_data(row, templates[tid])
                            for row, tid in zip(original_rows, template_indices, strict=True)]
                require([(item["input_ids"], item["labels"]) for item in samples] == rendered, "template draw drift")
                batch = collator(samples)
                history_and_labels(batch, original_rows, sid_ids, collator.tokenizer.eos_token_id)
                verified_batches += 1
                if key in windows:
                    payload = {"batch": key[1], "input_sha256": tensor_digest(batch["input_ids"]),
                               "label_sha256": tensor_digest(batch["labels"]), "shape": list(batch["labels"].shape)}
                    event = windows[key]
                    require(all(payload[k] == event[k] for k in ("input_sha256", "label_sha256", "shape")),
                            f"archived batch input, label, or shape drift at rank {rank} epoch {epoch} batch {key[1]}")
                    matched.append(payload)
            prompt_states[rank] = random.getstate()
            require(prompt_states[rank] == expected.getstate() and set(draws) == set(range(len(templates))),
                    "native Python prompt stream mismatch or missing template coverage")
            audit["training_execution_verified_microbatches"].append(verified_batches)
            check = {"rank": rank, "template_draw_counts": dict(sorted(draws.items())), "archived_batch_checks": matched}
            if epoch in (3, 4):
                state = checkpoint_rng(rank, epoch)
                require(python_begin == state["epoch_start"]["python"]
                        and prompt_states[rank] == state["checkpoint_rng"]["python"]
                        and torch.equal(generator_begin, state["epoch_start"]["loader_generator"])
                        and torch.equal(reference_generator.get_state(), state["checkpoint_rng"]["loader_generator"]),
                        f"historical checkpoint Python/sampler RNG drift at rank {rank} epoch {epoch}")
                check["archived_checkpoint_rng_begin_and_end_equal"] = True
            checks.append(check)
        audit["logical_rank_checks"] = checks
        result["epochs"].append(audit)
        print(f"epoch={epoch} schedule and archived train input checks complete", flush=True)

    for rank, (windows, _) in enumerate(logs):
        quantity = sum(len(e["logical_rank_checks"][rank]["archived_batch_checks"]) for e in result["epochs"])
        require(quantity == len(windows), "archived training windows not fully covered")
    return result


def validation_flow(dataset, collator, sid_ids, templates):
    import numpy as np
    from accelerate.data_loader import BatchSamplerShard
    from torch.utils.data import BatchSampler

    rng = np.random.RandomState(42)
    choices = [rng.choice(range(len(templates)), 2, replace=False).tolist() for _ in dataset.inter_data]
    require(len(dataset) == PROFILE.valid_rows and len(choices) * 2 == len(dataset), "validation cardinality mismatch")
    counts = Counter()
    hashes = hashlib.sha256()
    for start in range(0, len(dataset), 8):
        samples, source_rows = [], []
        for i in range(start, min(start + 8, len(dataset))):
            source_row = dataset.inter_data[i // 2]
            template = choices[i // 2][i % 2]
            prompt, answer = dataset._get_text_data(source_row, templates[template])
            actual = dataset[i]
            require(actual == {"input_ids": prompt, "labels": answer}, "fixed NumPy validation prompt drift")
            samples.append(actual)
            source_rows.append(source_row)
            counts[template] += 1
        batch = collator(samples)
        history_and_labels(batch, source_rows, sid_ids, collator.tokenizer.eos_token_id)
        hashes.update(batch["input_ids"].numpy().tobytes())
        hashes.update(batch["labels"].numpy().tobytes())
    batch_size = 8
    batch_sampler = BatchSampler(range(len(dataset)), batch_size=batch_size, drop_last=False)
    tails = [list(BatchSamplerShard(batch_sampler, num_processes=2, process_index=rank, split_batches=False,
                                   even_batches=True))[-1] for rank in (0, 1)]
    require(tails == [list(range(len(dataset) - batch_size, len(dataset))), list(range(batch_size))],
            "native two-rank validation tail mismatch")
    return {"examples": len(dataset), "template_counts": dict(sorted(counts.items())),
            "batch_input_and_label_stream_sha256": hashes.hexdigest(),
            "historical_rank_last_batches": tails, "historical_final_gather_keeps": batch_size,
            "historical_final_gather_drops": batch_size, "single_rank_last_batch_needs_padding": False}


def test_flow(index, inter, tokenizer, cfg, sid_mapping):
    import numpy as np
    from collator import TestCollator
    from data import SeqRecDataset

    replay_sha = {name: sha(REPLAY / name) for name in ("inputs.jsonl", "audit.json")}
    replay_sha["single_shard"] = sha(SHARD)
    require(replay_sha == REPLAY_SHA, "historical replay/assignment identity mismatch")
    audit = read(REPLAY / "audit.json")
    manifest = read(HISTORY_EXPORT / "review_export_manifest.json")
    require(tuple(manifest["conditions_axis"]) == MODES and manifest["user_axis_sha256"] == row_axis_sha(list(inter))
            and audit["token_ids"] == sid_mapping, "historical inference vocabulary or axis drift")
    members = ["input_token_ids.npy", "input_nonpadding_tokens.npy"]
    for filename in members:
        require(sha(HISTORY_EXPORT / filename) == manifest["array_files"][filename]["sha256"],
                f"historical actual input source {filename} mismatch")
    actual, lengths = [np.load(HISTORY_EXPORT / filename, allow_pickle=False, mmap_mode="r") for filename in members]
    testing = SeqRecDataset(cfg, mode="test", sample_num=-1)
    testing.set_prompt(cfg.test_prompt)
    collate = TestCollator(cfg, tokenizer)
    group_count = 0
    hist_vocab = set(sid_mapping.values())
    permutations = {mode: Counter() for mode in core.MODES}
    unchanged = Counter()
    output_hashes = {mode: hashlib.sha256() for mode in MODES}
    with (REPLAY / "inputs.jsonl").open() as stream:
        for i, (line, (uid, sequence)) in enumerate(zip(stream, inter.items(), strict=True)):
            info = json.loads(line)
            inputs, targets = collate([testing[i]])
            ids = inputs["input_ids"][0].tolist()
            mask = inputs["attention_mask"][0].tolist()
            visible = sequence[:-1][-cfg.max_his_len:]
            groups = [[sid_mapping[symbol] for symbol in index[str(item)]] for item in visible]
            require(info["row_idx"] == i and info["user_id"] == uid and info["target"] == targets[0]
                    and targets[0] == "".join(index[str(sequence[-1])])
                    and info["visible_history_length"] == len(groups)
                    and len(ids) == info["encoded_length"], "historical test identity/target drift")
            raw, sites = verify_history(ids, mask, groups, hist_vocab, 0, i)
            require(raw == ids and sites["original_sha256"] == info["original_sha256"]
                    and sites["attention_mask_sha256"] == info["attention_mask_sha256"], "Normal replay drift")
            group_count += len(groups)
            generated_ids = {"normal": raw}
            for mode in core.MODES:
                result, metadata = core.transform(ids, mask, groups, hist_vocab, mode, i)
                permutation_ids = [group["permutation_id"] for group in metadata["groups"]]
                expected = info["conditions"][mode]
                require(metadata["shuffled_sha256"] == expected["input_sha256"]
                        and metadata["input_changed"] == expected["input_changed"]
                        and permutation_ids == expected["permutation_ids"], "historical Shuffle V2 row drift")
                permutations[mode].update(permutation_ids)
                unchanged[mode] += not metadata["input_changed"]
                generated_ids[mode] = result
            require(info["conditions"]["shuffle3a"]["permutation_ids"] == info["conditions"]["shuffle3b"]["permutation_ids"],
                    "Shuffle3a/3b pairing drift")
            for condition, mode in enumerate(MODES):
                produced = generated_ids[mode]
                count = int(lengths[condition, i])
                require(len(produced) == count and produced == actual[condition, i, :count].tolist(),
                        f"actual historical token sequence drift at {mode} row {i}")
                output_hashes[mode].update(canonical_sha256(produced).encode())
    require(group_count == audit["history_groups"] == 172929, "historical test history coverage mismatch")
    return {"users_per_condition": len(testing), "visible_item_groups_per_condition": group_count,
            "actual_historical_input_sequences_equal": len(testing) * len(MODES),
            "canonical_token_hashes_in_user_axis": {mode: h.hexdigest() for mode, h in output_hashes.items()},
            "identity_groups": {mode: values[0] for mode, values in permutations.items()},
            "unchanged_users": dict(unchanged), "full_replay_sha256": replay_sha,
            "actual_token_projection_sha256": {filename: manifest["array_files"][filename]["sha256"] for filename in members}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    preflight_destination(args.output)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not sys.flags.optimize,
            "CPU audit requires CUDA hidden and assertions enabled")
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"status": "RUNNING", "python": sys.executable, "argv": sys.argv, "cwd": os.getcwd(),
              "started_utc": datetime.now(timezone.utc).isoformat(),
              "source_identity": source_identity([__file__, VENDOR / "data.py", VENDOR / "collator.py",
                                                  VENDOR / "prompt.py", TRAIN_CONFIG])}
    atomic_json(args.output / "audit.json", report)
    current_assets = verify_assets(DATA, PROFILE)
    base = verify_base_model(MODEL)
    for filename, identity in VENDOR_HASHES.items():
        require(sha(VENDOR / filename) == identity, f"frozen vendor source drift {filename}")
    sys.path.insert(0, str(VENDOR))
    from collator import Collator
    from prompt import all_prompt
    from transformers import LlamaTokenizer
    from utils import load_datasets, set_seed

    cfg = SimpleNamespace(**load_config(TRAIN_CONFIG, PROFILE))
    cfg.data_path = str(DATA)
    index, inter, counts = sequences()
    set_seed(cfg.seed)
    train, valid = load_datasets(cfg)
    tokenizer = LlamaTokenizer.from_pretrained(MODEL, model_max_length=cfg.model_max_length, padding_side="right",
                                               local_files_only=True)
    tokenizer.pad_token_id = 0
    tokens = train.datasets[0].get_new_tokens()
    require(tokenizer.add_tokens(tokens) == PROFILE.new_token_count, "SID token registration mismatch")
    token_identity = tokenizer_identity(tokenizer, tokens, PROFILE)
    historical_tok = LlamaTokenizer.from_pretrained(HISTORY_TRAIN / "best_adapter", local_files_only=True)
    require(tokenizer.get_vocab() == historical_tok.get_vocab(), "historical adapter tokenizer mapping mismatch")
    sid_mapping = {symbol: tokenizer.convert_tokens_to_ids(symbol) for symbol in tokens}
    sid_ids = {"".join(symbols): [sid_mapping[symbol] for symbol in symbols] for symbols in index.values()}
    templates = all_prompt["seqrec"]
    require(len(templates) == 17 and len(train) == PROFILE.train_rows and len(valid) == PROFILE.valid_rows,
            "frozen SeqRec template or dataset counts differ")
    history_collator = HistoryCollator(Collator(cfg, tokenizer), tokenizer, tokens)
    report.update(data=current_assets, base_model=base, tokenizer=token_identity, dataset_counts=counts,
                  dependency_versions={name: importlib.metadata.version(name)
                                       for name in ("torch", "accelerate", "transformers", "numpy")})
    # Test collation sets left padding. Restore native training padding before running the other stages.
    report["test"] = test_flow(index, inter, tokenizer, cfg, sid_mapping)
    tokenizer.padding_side = "right"
    atomic_json(args.output / "audit.json", report)
    print("all five conditions and all users match actual historical test inputs", flush=True)
    report["validation"] = validation_flow(valid, history_collator, sid_ids, templates)
    atomic_json(args.output / "audit.json", report)
    print("all validation rows match historical template sampling, labels and SIDs", flush=True)
    report["training"] = sample_flow(train, history_collator, sid_ids, templates)
    report["status"] = "PASS_INSTRUMENTS_CPU_AUDIT"
    report["ended_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_json(args.output / "audit.json", report)


if __name__ == "__main__":
    main()
