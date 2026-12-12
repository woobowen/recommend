"""GRID IPA adapters for bidirectional ED, token-causal ED and small decoder-only."""

from importlib.metadata import version
import hashlib
from itertools import permutations
import json
from pathlib import Path

from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch

from experiments.experiment_e import grid_route as e_grid
from .grid_sources.native_causal import TokenCausalEncoder
from .grid_sources.native_decoder import GridDecoderOnly


HERE = Path(__file__).resolve().parent


class SuffixPermutation:
    """S2 and S3b use the published fixed-prefix Shuffle hash key."""

    suffix_start = None

    def permutation(self, uid, num_items, count):
        if self.suffix_start is None:
            return super().permutation(uid, num_items, count)
        prefix = self.suffix_start
        key = (uid, num_items, count)
        if key not in self._permutation_cache:
            orders = tuple(tuple(range(prefix)) + suffix
                           for suffix in permutations(range(prefix, 4)))
            rows = []
            for position in range(num_items):
                value = f"{self.eval_seed}|{self.dataset_name}|{uid}|{position}|keep{prefix}_shuffle_suffix"
                choice = int.from_bytes(hashlib.sha256(value.encode()).digest(), "big")
                rows.append(orders[choice % len(orders)])
            self._permutation_cache[key] = torch.tensor(rows, dtype=torch.long)
        return self._permutation_cache[key]


class CausalPolicy(SuffixPermutation, TokenCausalEncoder):
    pass


class DecoderPolicy(SuffixPermutation, GridDecoderOnly):
    pass


MODELS = {"ed": e_grid.GridPolicy, "decoder": DecoderPolicy, "causal-ed": CausalPolicy}


def grid_identity(config):
    assets = config["assets"]
    axes = json.loads((HERE / "grid_axes.json").read_text())
    axis = axes[assets["axis"]]
    if config["dataset"].lower() != assets["axis"]:
        raise ValueError("GRID unit and SID/data axis differ")
    checkpoint = Path(assets["checkpoint"])
    checkpoint_sha = e_grid.verify(checkpoint, assets["checkpoint_sha256"])
    sid = Path(axis["sid"])
    sid_sha = e_grid.verify(sid, axis["sid_sha256"])
    data = Path(axis["data"])
    binding = {}
    if "item_mapping" in axis:
        mapping = Path(axis["item_mapping"])
        binding = {"path": str(mapping), "sha256": e_grid.verify(mapping, axis["item_mapping_sha256"])}
    files = {name: e_grid.verify(data / name, sha) for name, sha in axis["data_files"].items()}
    partitions = {Path(name).parent for name in files}
    present = {str(path.relative_to(data)) for folder in partitions
               for path in (data / folder).glob("*.tfrecord.gz")}
    if present != files.keys():
        raise ValueError(f"Unexpected GRID split members: {sorted(present ^ files.keys())}")
    return checkpoint, checkpoint_sha, sid, sid_sha, data, files, binding, axis["source"]


class Route(e_grid.Route):
    def __init__(self, config):
        self.config = config
        self.seed = int(config["seed"])
        self.shuffle_seed = int(config["shuffle_seed"])
        if self.shuffle_seed != 2026:
            raise ValueError("GRID archived evaluation uses seed 2026")
        self.device = torch.device(config.get("device", "cuda"))
        self.is_decoder_only = config["framework"] == "decoder"
        assets = config["assets"]
        checkpoint, ck_hash, sid_path, sid_hash, self.data, files, binding, axis_source = grid_identity(config)
        self.sid = torch.load(sid_path, map_location="cpu", weights_only=True)
        if self.sid.ndim != 2 or self.sid.shape[0] != 4 or self.sid.dtype != torch.long:
            raise ValueError("GRID SID table must be native integral 4-by-items")
        if self.sid.min() < 0 or self.sid.max() != 255:
            raise ValueError("Unexpected native GRID action support")
        expected_items = {"beauty": 12101, "instruments": 10611, "toys": 11924}
        if self.sid.size(1) != expected_items.get(assets["axis"], self.sid.size(1)):
            raise ValueError("GRID SID item count differs from recorded axis")
        self.sid_on_device = self.sid.to(self.device)
        self.catalog = set(map(tuple, self.sid.T.tolist()))
        if len(self.catalog) != self.sid.size(1):
            raise ValueError("Unexpected complete SID collisions in GRID axis")

        torch.set_float32_matmul_precision("medium")
        config_path = HERE / assets["native_config"]
        native = OmegaConf.load(config_path)
        if native.seed != self.seed or native.sequence_length != e_grid.CONTEXT_TOKENS:
            raise ValueError("GRID B0 seed/context differs from archived config")
        model_config = native.model
        model_class = MODELS[config["framework"]]
        native_target = model_config._target_
        model_config._target_ = f"{model_class.__module__}.{model_class.__qualname__}"
        model_config.codebooks = {"_target_": "torch.load", "f": str(sid_path),
                                  "map_location": "cpu", "weights_only": True}
        if "dataset_name" in model_config and model_config.dataset_name != assets["axis"]:
            raise ValueError("GRID B0 effective config binds a different dataset")
        model_config.dataset_name = assets["axis"]
        model_config.eval_seed = self.shuffle_seed
        model_config.shuffle_embedding_on_test = False
        model_config.setdefault("hierarchies_to_shuffle", 3)
        model_config.setdefault("top_k_for_generation", 10)
        selected = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if selected["global_step"] != assets["checkpoint_step"]:
            raise ValueError("GRID checkpoint global_step differs from released B0")
        state = selected["state_dict"]
        self.model = instantiate(model_config)
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device)
        self.model.evaluator.to(self.device)
        self._active = self.model
        self._b0 = instantiate(model_config)
        self._b0.load_state_dict(state, strict=True)
        self._b0_digest = e_grid.state_digest(self._b0)
        self._b0.requires_grad_(False).to(self.device).eval()
        self.supports = tuple(torch.arange(256, device=self.device) for _ in range(4))
        if (self.model.num_hierarchies != 4 or self.model.num_embeddings_per_hierarchy != 256
                or self.model.should_check_prefix or self.model.top_k_for_generation != 10):
            raise ValueError("GRID archived action support or native A/B evaluator differs")
        parameters = {name: list(p.shape) for name, p in self.model.named_parameters() if p.requires_grad}
        self.identity = {
            "dataset": config["dataset"], "framework": config["framework"], "seed": self.seed,
            "framework_class": type(self.model).__name__, "archived_model_target": native_target,
            "B0_source": assets["source"], "axis_source": axis_source,
            "common_model_source": {"commit": e_grid.SOURCE_COMMIT, "signature": e_grid.SOURCE_SIGNATURE},
            "suffix_protocol_commit": e_grid.SUFFIX_COMMIT,
            "effective_model_config": OmegaConf.to_container(model_config, resolve=True),
            "model_config_sha256": e_grid.sha256(config_path),
            "checkpoint": {"path": str(checkpoint), "sha256": ck_hash, "step": selected["global_step"],
                           "bytes": checkpoint.stat().st_size, "strict_keys": len(state)},
            "semantic_ids": {"path": str(sid_path), "sha256": sid_hash, "shape": list(self.sid.shape),
                             "unique": len(self.catalog), "max_by_position": self.sid.max(dim=1).values.tolist()},
            "data_root": str(self.data), "verified_files": files, "item_mapping": binding,
            "published_test_users": assets.get("test_users"),
            "trainable_parameters": sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            "trainable_shapes": parameters, "reference_trainable_parameters": 0,
            "reference_state_sha256": self._b0_digest, "shuffle_seed": self.shuffle_seed,
            "context_tokens_including_target": e_grid.CONTEXT_TOKENS,
            "environment": {"tensorflow": e_grid.tf.__version__, **{
                name: version(name) for name in ("torch", "transformers", "lightning", "hydra-core")}},
        }

    def _history_inputs(self, row):
        history = torch.tensor(row.history, dtype=torch.long, device=self.device)
        tokens = self.sid_on_device.T[history].reshape(-1)
        padding = torch.full((e_grid.CONTEXT_TOKENS - tokens.numel(),), -1, device=self.device)
        input_ids = torch.cat((tokens, padding)).unsqueeze(0)
        mask = input_ids.ne(-1).long()
        uid = torch.tensor([[row.uid]], dtype=torch.long, device=self.device)
        return mask, input_ids, uid

    def _encode(self, row):
        inputs = self._history_inputs(row)
        if self.is_decoder_only:
            mask, ids, uid = inputs
            return self._active._history(ids, mask, uid)
        return self._active.encoder_forward_pass(*inputs)

    def _decode(self, encoded, prefix, count):
        if not self.is_decoder_only:
            return super()._decode(encoded, prefix, count)
        history, history_mask = encoded
        embeddings, mask, positions = self._active._sequence(
            history.expand(count, -1, -1), history_mask.expand(count, -1),
            target_prefix=prefix if prefix.shape[1] else None,
        )
        hidden = self._active.decoder(inputs_embeds=embeddings, attention_mask=mask, use_cache=False).last_hidden_state
        return hidden.gather(1, positions[..., None].expand(-1, -1, self._active.embedding_dim))

    def _heads(self):
        return self._active.output_heads if self.is_decoder_only else self._active.decoder.decoder_mlp

    def action_logits(self, row, ids):
        if (self.config.get("id") == "grid-instruments-decoder-42-qf"
                and self.is_decoder_only and self.config["method"] == "QF"
                and self.config["mode"] == "ipa-grid-formal"):
            # Score the fixed actions with the same causal lengths as sample().
            # Recompute all 256 logits, independently for current and B0, without drawing.
            if ids.shape != (self.config["group"], 4):
                raise ValueError("Instruments QF replay requires the full candidate group")
            next_logits = self.rollout_step(row)
            return tuple(next_logits(ids[:, :i]) for i in range(4))
        states = self._decode(self._encode(row), ids[:, :3], ids.shape[0])
        return tuple(head(states[:, i]) for i, head in enumerate(self._heads()[:states.shape[1]]))

    def rollout_step(self, row):
        """Reuse the model's own history states within one rollout."""
        encoded = self._encode(row)
        heads = self._heads()

        def next_logits(ids):
            position = ids.shape[1]
            states = self._decode(encoded, ids, ids.shape[0])
            return heads[position](states[:, position])

        return next_logits

    @torch.no_grad()
    def sample(self, row, groups, generator):
        next_logits = self.rollout_step(row)
        ids = self.supports[0].new_empty((groups, 0))
        old = []
        for _ in range(4):
            logp = next_logits(ids).float().log_softmax(-1)
            drawn = torch.multinomial(logp.exp(), 1, replacement=True, generator=generator)
            ids = torch.cat((ids, drawn), dim=1)
            old.append(logp.gather(1, drawn))
        return ids, torch.cat(old, dim=1)
