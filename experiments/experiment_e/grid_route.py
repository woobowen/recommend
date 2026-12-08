"""Beauty GRID E adapter around the exact five-seed ordinary ED B0."""
from bisect import bisect_right
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
from importlib.metadata import version
from itertools import accumulate, islice, permutations
import json
from math import isqrt
from pathlib import Path
import random
import struct
import sys
from types import SimpleNamespace

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

NATIVE = Path(__file__).resolve().parent / "grid_native"
sys.path.insert(0, str(NATIVE))

from codex.plan_v1_1.protocol import ShuffleModel
from src.data.loading.components.collate_functions import collate_fn_train
from src.data.loading.components.iterators import tf
from src.data.loading.components.label_function import NextKTokenMasking
from src.data.loading.utils import assign_files_to_workers
from src.utils.file_utils import list_files

SOURCE_COMMIT = "a614d9f13871a90c7f4629bf1bf1f7cecfecdee2"
SOURCE_SIGNATURE = "34057c896494feb596c98236916014c02438298d34b91b06727f9c2b7c0beaca"
SUFFIX_COMMIT = "cdd8d1b63da95978cfee26d6f52cc251b91adc1c"
CONDITIONS = {
    "Normal": (0, None),
    "S2": (2, 2),
    "S3a": (3, None),
    "S3b": (3, 1),
    "S4": (4, None),
}
SPLITS = {"train": "training", "validation": "evaluation", "test": "testing"}
CONTEXT_TOKENS = 120
WINDOW_ITEMS = CONTEXT_TOKENS // 4
LABELS = {"sequence_data": SimpleNamespace(transform=NextKTokenMasking(next_k=4))}


@dataclass(frozen=True, slots=True)
class TrainingRow:
    uid: int
    history: tuple[int, ...]
    item: int


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"Identity mismatch {path}: {actual} != {expected}")
    return actual


def state_digest(model):
    """Hash each named state tensor in the same order and raw dtype."""
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(json.dumps([name, list(tensor.shape), str(tensor.dtype)]).encode())
        data = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
        digest.update(data)
    return digest.hexdigest()


def ids_for_asset(root):
    provenance = json.loads((NATIVE / "b0_input_provenance.json").read_text())
    dataset_hashes = {}
    for name, expected in provenance["data_files"].items():
        relative = Path(*Path(name).parts[-2:])
        dataset_hashes[str(relative)] = verify(root / relative, expected)
    return provenance["inputs"]["semantic_ids"]["sha256"], dataset_hashes


def interaction_rows(data, sid_items, split):
    # Same TFRecord framing and Example schema as the frozen reader. Use its
    # synchronous iterator to avoid background TensorFlow thread pools.
    folder = data / SPLITS[split]
    files = list_files(str(folder), suffix="*tfrecord.gz", should_update_prefix=False)
    if split == "train":
        random.Random(0).shuffle(files)
    else:
        files = assign_files_to_workers(files, 1, True, False, False)[0][0]
    options = tf.io.TFRecordOptions(compression_type="GZIP")
    for file in files:
        for raw in tf.compat.v1.io.tf_record_iterator(file, options=options):
            columns = tf.train.Example.FromString(raw).features.feature
            uid = tuple(columns["user_id"].int64_list.value)
            sequence = tuple(columns["sequence_data"].int64_list.value)
            if len(uid) != 1 or any(item < 0 or item >= sid_items for item in sequence):
                raise ValueError(f"Malformed Beauty interaction row: {file}, {uid}")
            yield uid[0], sequence


def validation_rows(data, sid, count):
    return [TrainingRow(uid, sequence[-WINDOW_ITEMS:-1], sequence[-1])
            for uid, sequence in islice(interaction_rows(data, sid.shape[1], "validation"), count)]


def validation_manifest(rows, sid):
    return [{"row_idx": i, "user_id": row.uid, "history_items": list(row.history),
             "target_item": row.item, "target_sid": sid[:, row.item].tolist()}
            for i, row in enumerate(rows)]


def freeze_validation_axis(config):
    data, sid_file = (Path(config["assets"][name]) for name in ("data", "sid"))
    sid_hash, data_hashes = ids_for_asset(data)
    verify(sid_file, sid_hash)
    sid = torch.load(sid_file, map_location="cpu", weights_only=True)
    rows = validation_rows(data, sid, config["validation_rows"])
    return {"unit": "native ordered validation TFRecord interaction row",
            "sid_sha256": sid_hash, "validation_files": {key: value for key, value in data_hashes.items()
                                                        if key.startswith("evaluation/")},
            "rows": validation_manifest(rows, sid)}


def native_windows(source_rows, generator):
    """Reproduce native contiguous-target window membership, cap, and order."""
    ends = list(accumulate(len(sequence) * (len(sequence) - 1) // 2
                           for _, sequence in source_rows))
    total = ends[-1]
    if total > 128:
        chosen = sorted(set(torch.randint(total, (128,), generator=generator).tolist()))
    else:
        chosen = range(total)
    for index in chosen:
        source_index = bisect_right(ends, index)
        offset = index - (ends[source_index - 1] if source_index else 0)
        end = (1 + isqrt(1 + 8 * offset)) // 2 + 1
        start = offset - (end - 1) * (end - 2) // 2
        uid, sequence = source_rows[source_index]
        start = max(start, end - WINDOW_ITEMS)
        yield TrainingRow(uid, sequence[start:end - 1], sequence[end - 1])


def buffer_shuffle(rows, size, generator):
    """Preserve the B0 row-shuffle buffer size with an explicit E-stage seed."""
    buffer = list(islice(rows, size))
    for row in rows:
        index = generator.randrange(len(buffer))
        yield buffer[index]
        buffer[index] = row
    generator.shuffle(buffer)
    yield from buffer


class GridPolicy(ShuffleModel):
    """Use B0's gather. Supply archived suffix keys for S2 and S3b."""

    suffix_start = None

    def permutation(self, uid, num_items, count):
        if self.suffix_start is None:
            return super().permutation(uid, num_items, count)
        prefix = self.suffix_start
        key = (uid, num_items, count)
        if key not in self._permutation_cache:
            orders = tuple(tuple(range(prefix)) + order
                           for order in permutations(range(prefix, 4)))
            rows = []
            for position in range(num_items):
                token = f"{self.eval_seed}|{self.dataset_name}|{uid}|{position}|keep{prefix}_shuffle_suffix"
                choice = int.from_bytes(hashlib.sha256(token.encode()).digest(), "big")
                rows.append(orders[choice % len(orders)])
            self._permutation_cache[key] = torch.tensor(rows, dtype=torch.long)
        return self._permutation_cache[key]


class Route:
    def __init__(self, config):
        self.config = config
        self.seed = int(config["seed"])
        self.shuffle_seed = int(config["shuffle_seed"])
        if self.shuffle_seed != 2026:
            raise ValueError("GRID Beauty B0 protocol uses eval seed 2026")
        self.device = torch.device(config.get("device", "cuda"))
        self.data = Path(config["assets"]["data"])
        checkpoint = Path(config["assets"]["checkpoint"])
        sid = Path(config["assets"]["sid"])

        source_manifest = json.loads((NATIVE / "b0_source_manifest.json").read_text())
        if source_manifest["sha256"] != SOURCE_SIGNATURE:
            raise ValueError("Unexpected GRID native source signature")
        for path, expected in source_manifest["files"].items():
            verify(NATIVE / path, expected)
        stage = json.loads((NATIVE / "b0_stage_result.json").read_text())
        checkpoint_sha = verify(checkpoint, stage["checkpoint_sha256"])
        sid_sha, files = ids_for_asset(self.data)
        verify(sid, sid_sha)
        self.sid = torch.load(sid, map_location="cpu", weights_only=True)
        if self.sid.shape != (4, 12101) or self.sid.dtype != torch.long or self.sid.min() < 0:
            raise ValueError("Malformed Beauty GRID SID table")
        self.sid_on_device = self.sid.to(self.device)
        self.catalog = set(map(tuple, self.sid.T.tolist()))
        if len(self.catalog) != 12101:
            raise ValueError("Unexpected collisions in the Beauty GRID SID table")

        torch.set_float32_matmul_precision("medium")
        native_config = OmegaConf.load(NATIVE / "b0_config.yaml").model
        native_config._target_ = f"{__name__}.GridPolicy"
        native_config.codebooks._args_[0].file_path = str(sid)
        native_config.eval_seed = self.shuffle_seed
        # B0 hash is verified before unpickling its native Lightning container.
        selected = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if selected["global_step"] != 6500:
            raise ValueError("Expected Beauty B0 at optimizer step 6500")
        state = selected["state_dict"]
        self.model = instantiate(native_config)
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device)
        self.model.evaluator.to(self.device)
        self._active = self.model
        self._b0 = instantiate(native_config)
        self._b0.load_state_dict(state, strict=True)
        self._b0_digest = state_digest(self._b0)
        self._b0.requires_grad_(False).to(self.device).eval()
        count = sum(parameter.numel() for parameter in self.model.parameters()
                    if parameter.requires_grad)
        if count != 13_128_064:
            raise ValueError(f"Unexpected GRID trainable parameter count {count}")
        size = self.model.num_embeddings_per_hierarchy
        if size != 256 or self.model.should_check_prefix or self.model.top_k_for_generation != 10:
            raise ValueError("Unexpected native actions or evaluator")
        # Each native head has a 256-code support, including the fourth head.
        self.supports = tuple(torch.arange(size, device=self.device) for _ in range(4))
        self.identity = {
            "dataset": "Beauty",
            "source_commit": SOURCE_COMMIT,
            "source_signature": SOURCE_SIGNATURE,
            "suffix_protocol_commit": SUFFIX_COMMIT,
            "source_path": str(NATIVE),
            "checkpoint": {
                "path": str(checkpoint), "sha256": checkpoint_sha, "step": 6500,
                "bytes": checkpoint.stat().st_size, "strict_keys": len(state),
            },
            "semantic_ids": {
                "path": str(sid), "sha256": sid_sha, "shape": list(self.sid.shape),
                "max_by_position": self.sid.max(dim=1).values.tolist(), "unique": len(self.catalog),
            },
            "data_root": str(self.data), "verified_files": files,
            "trainable_parameters": count,
            "trainable_shapes": {name: list(parameter.shape)
                                 for name, parameter in self.model.named_parameters()
                                 if parameter.requires_grad},
            "reference_trainable_parameters": 0,
            "reference_state_sha256": self._b0_digest,
            "environment": {
                "tensorflow": tf.__version__,
                **{name: version(name) for name in (
                    "torch", "transformers", "lightning", "hydra-core")},
            },
            "shuffle_seed": self.shuffle_seed,
        }

    def _interaction_rows(self, split):
        return interaction_rows(self.data, self.sid.shape[1], split)

    def train_rows(self):
        if hasattr(self, "_train_rows"):
            return self._train_rows
        generator = torch.Generator().manual_seed(self.seed)
        source = buffer_shuffle(self._interaction_rows("train"), 128, random.Random(self.seed))
        rows = []
        users = 0
        while group := list(islice(source, 16)):
            users += len(group)
            if len(group) == 16:  # B0 source batch drop_last
                rows.extend(native_windows(group, generator))
        if not rows:
            raise ValueError("Empty Beauty training window population")
        lengths = [self.history_length(row) for row in rows]
        self.identity["train_population"] = {
            "rows": len(rows), "source_users": users,
            "min_history_items": min(lengths), "max_history_items": max(lengths),
            "row_shuffle_seed": self.seed, "file_shuffle_seed": 0, "collate_seed": self.seed,
            "source_batch": 16, "collate_cap": 128,
        }
        self._train_rows = rows
        return rows

    def history_length(self, row):
        return len(row.history)

    def row_key(self, row):
        return {"user_id": row.uid, "history_items": list(row.history), "target_item": row.item}

    def target(self, row):
        return self.sid[:, row.item].tolist()

    def gold_weight(self, row):
        return 1

    @contextmanager
    def policy(self):
        was_training = self.model.training
        self.model.eval()
        try:
            yield
        finally:
            self.model.train(was_training)

    @contextmanager
    def reference(self):
        previous = self._active
        self._active = self._b0
        try:
            yield
        finally:
            self._active = previous

    def _encode(self, row):
        # Only interactions strictly before the target reach the encoder.
        history = torch.tensor(row.history, dtype=torch.long, device=self.device)
        tokens = self.sid_on_device.T[history].reshape(-1)
        padding = torch.full((CONTEXT_TOKENS - tokens.numel(),), -1, device=self.device)
        input_ids = torch.cat((tokens, padding)).unsqueeze(0)
        mask = input_ids.ne(-1).long()
        uid = torch.tensor([[row.uid]], dtype=torch.long, device=self.device)
        return self._active.encoder_forward_pass(mask, input_ids, uid)

    def _decode(self, encoded, prefix, count):
        states, mask = encoded
        return self._active.decoder_forward_pass(
            future_ids=prefix if prefix.shape[1] else None,
            encoder_output=states.expand(count, -1, -1),
            attention_mask_for_encoder=mask.expand(count, -1),
            use_cache=False,
        )

    def action_logits(self, row, ids):
        prefix = ids[:, :3]
        states = self._decode(self._encode(row), prefix, ids.shape[0])
        return [head(states[:, position])
                for position, head in enumerate(self._active.decoder.decoder_mlp[:states.shape[1]])]

    @torch.no_grad()
    def sample(self, row, groups, generator):
        encoded = self._encode(row)
        ids = torch.empty((groups, 0), dtype=torch.long, device=self.device)
        sampled_logp = []
        for position, head in enumerate(self._active.decoder.decoder_mlp):
            output = self._decode(encoded, ids, groups)
            logits = head(output[:, position])
            logp = logits.float().log_softmax(dim=-1)
            drawn = torch.multinomial(logp.exp(), 1, replacement=True, generator=generator)
            ids = torch.cat((ids, drawn), dim=1)
            sampled_logp.append(logp.gather(1, drawn).squeeze(1))
        return ids, torch.stack(sampled_logp, dim=1)

    def _gold_batch(self, rows):
        examples = []
        for row in rows:
            sequence = torch.tensor((*row.history, row.item), dtype=torch.long)
            examples.append({"sequence_data": self.sid.T[sequence].reshape(-1),
                             "user_id": torch.tensor([row.uid])})
        inputs, labels = collate_fn_train(
            examples, labels=LABELS, sequence_length=CONTEXT_TOKENS,
            masking_token=-1, padding_token=-1,
        )
        inputs.mask = inputs.mask.to(self.device)
        inputs.transformed_sequences = {key: val.to(self.device)
                                        for key, val in inputs.transformed_sequences.items()}
        labels.labels = {key: val.to(self.device) for key, val in labels.labels.items()}
        return inputs, labels

    def gold(self, row):
        inputs, labels = self._gold_batch([row])
        return self.model.model_step(inputs, labels)[1]

    def audit(self):
        digest = state_digest(self._b0)
        trainable = sum(parameter.numel() for parameter in self._b0.parameters()
                        if parameter.requires_grad)
        grad_tensors = sum(parameter.grad is not None for parameter in self._b0.parameters())
        if digest != self._b0_digest or trainable or grad_tensors or self._b0.training:
            raise RuntimeError("GRID B0 reference changed or left frozen evaluation mode")
        return {
            "reference_start_sha256": self._b0_digest,
            "reference_end_sha256": digest,
            "reference_trainable_parameters": trainable,
            "reference_grad_tensors": grad_tensors,
            "reference_eval_mode": True,
        }

    @torch.no_grad()
    def evaluate(self, split, conditions, limit, output):
        if split == "val":
            split = "validation"
        if split not in ("validation", "test"):
            raise ValueError(f"Unsupported GRID evaluation split {split}")
        if split == "validation" and set(conditions) != {"Normal"} and limit is None:
            raise ValueError("Only bounded validation smoke may use Shuffle")
        if split == "validation" and limit is not None:
            rows = validation_rows(self.data, self.sid, limit)
        else:
            records = self._interaction_rows(split)
            if limit is not None:
                records = islice(records, limit)
            rows = [TrainingRow(uid, sequence[-WINDOW_ITEMS:-1], sequence[-1])
                    for uid, sequence in records]
        axis = self.config.get("validation_axis", [])
        if split == "validation" and tuple(conditions) == ("Normal",) and axis:
            if validation_manifest(rows, self.sid) != axis:
                raise ValueError("GRID Normal validation rows differ from frozen axis")
        if not rows or any(not row.history for row in rows):
            raise ValueError(f"Invalid {split} input size or empty history")
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        metrics = {}
        with self.policy():
            for condition in conditions:
                count, suffix = CONDITIONS[condition]
                self.model.is_testing = split == "test" or bool(count)
                self.model.shuffle_embedding_on_test = bool(count)
                self.model.hierarchies_to_shuffle = count or 3
                self.model.suffix_start = suffix
                self.model._permutation_cache.clear()
                try:
                    metrics[condition] = self._evaluate_condition(rows, output / f"{condition}.jsonl")
                finally:
                    self.model.is_testing = False
                    self.model.shuffle_embedding_on_test = False
                    self.model.suffix_start = None
                    self.model._permutation_cache.clear()
        return metrics

    def _evaluate_condition(self, rows, path):
        totals = {name: 0.0 for name in self.model.evaluator.metrics}
        loss_sum = 0.0
        batches = 0
        with path.open("x") as stream:
            for start in range(0, len(rows), 8):
                batch = rows[start:start + 8]
                inputs, labels = self._gold_batch(batch)
                _, loss = self.model.model_step(inputs, labels)
                sid, scores = self.model.generate(
                    attention_mask=inputs.mask, output_attentions=False,
                    input_ids=inputs.transformed_sequences["sequence_data"],
                    user_id=inputs.transformed_sequences["user_id"],
                )
                gold = labels.labels["sequence_data"].reshape(len(batch), 1, 4)
                relevant = sid.eq(gold).all(dim=-1).int()
                per_metric = {name: metric._metric(scores, relevant)
                              for name, metric in self.model.evaluator.metrics.items()}
                for name, values in per_metric.items():
                    totals[name] += float(values.sum())
                topk = {str(k): scores.topk(k).indices.tolist() for k in (5, 10)}
                perms = (self.model.protocol_last_permutation.tolist()
                         if self.model.shuffle_embedding_on_test else None)
                for i, (row, candidates, score, target) in enumerate(
                    zip(batch, sid.tolist(), scores.tolist(), gold[:, 0].tolist())
                ):
                    record = {
                        **self.row_key(row),
                        "target_sid": target, "candidate_sid": candidates, "scores": score,
                        "scores_f32le_hex": [struct.pack("<f", s).hex() for s in score],
                        "catalog_valid": [tuple(candidate) in self.catalog for candidate in candidates],
                        "topk_indices": {k: indexes[i] for k, indexes in topk.items()},
                        "metrics": {key: float(values[i]) for key, values in per_metric.items()},
                        "shuffle_source_positions": perms[i][:len(row.history)] if perms else None,
                    }
                    stream.write(json.dumps(record, allow_nan=False) + "\n")
                loss_sum += float(loss)
                batches += 1
        return {**{k: v / len(rows) for k, v in totals.items()},
                "loss": loss_sum / batches, "users": len(rows)}
