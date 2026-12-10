"""LETTER Instruments A0 assets, causal actor, native gold loss, and V2 beam inference."""
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
import hashlib
from importlib import metadata
import json
import math
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .llama_native import formal_evaluate as native_eval
from .llama_native import official_cce

NATIVE = Path(__file__).with_name("llama_native")
SID_SIZES = (150, 256, 256, 256)
ADAPTER_NAMES = ("embed_tokens", "lm_head")
LORA_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "down_proj", "up_proj")
MODES = {"normal": None, "s2": "shuffle2", "s3a": "shuffle3a", "s3b": "shuffle3b", "s4": "shuffle4",
         "shuffle2": "shuffle2", "shuffle3a": "shuffle3a", "shuffle3b": "shuffle3b", "shuffle4": "shuffle4"}


@dataclass(frozen=True)
class Row:
    history: str
    target_sid: str
    prompt_number: int


def author_modules():
    # The upstream data.py imports the upstream prompt as a sibling by name.
    source = str(NATIVE / "letter")
    if source not in sys.path:
        sys.path.insert(0, source)
    from .llama_native.letter import collator, data, modeling_letter, prompt
    return collator, data, modeling_letter, prompt


def data_args(root):
    return SimpleNamespace(
        dataset="Instruments", data_path=str(root), max_his_len=20, his_sep=", ",
        index_file=".index.json", add_prefix=False, sample_valid=True,
        valid_prompt_id=0, only_train_response=True)


def fixed_assets(config):
    from transformers import LlamaTokenizer

    assets = config["assets"]
    versions = {name: metadata.version(name) for name in assets["runtime_versions"]}
    if versions != assets["runtime_versions"]:
        raise RuntimeError(f"LETTER runtime version identity differs: {versions}")
    base = Path(assets["base_model"]).resolve(strict=True)
    adapter = Path(assets["adapter"]).resolve(strict=True)
    data_root = Path(assets["data_root"]).resolve(strict=True)
    indices, catalog, users, data_identity = native_eval.catalog_and_users(data_root)
    if base.name != assets["base_model_revision"] or native_eval.sha(base / "config.json") != assets["base_config_sha256"]:
        raise RuntimeError("Fixed LLaMA base revision/config identity differs")
    source_receipt = Path(assets["base_shard_hash_receipt"]).resolve(strict=True)
    receipt = json.loads(source_receipt.read_text())
    if receipt["revision"] != base.name or receipt["model_id"] != "huggyllama/llama-7b":
        raise RuntimeError("Prior full LLaMA base integrity receipt belongs to another revision")
    checked_shards = {Path(item["path"]).name: item for item in receipt["files"]}
    shard_identity = {}
    for filename, expected in assets["base_shards"].items():
        stat = (base / filename).stat()
        prior = checked_shards[filename]
        if (stat.st_size != expected["bytes"] or prior["bytes"] != expected["bytes"]
                or prior["sha256"] != expected["sha256"] or prior["status"] != "PASS"):
            raise RuntimeError(f"Pinned LLaMA shard size differs: {filename}")
        shard_identity[filename] = {**expected, "current_size_verified": True, "mtime_ns": stat.st_mtime_ns}
    adapter_identity = {}
    for name in ("adapter_model.bin", "adapter_config.json", "added_tokens.json", "tokenizer.model",
                 "tokenizer_config.json", "special_tokens_map.json"):
        path = adapter / name
        adapter_identity[name] = {"bytes": path.stat().st_size, "sha256": native_eval.sha(path)}
    if adapter_identity["adapter_model.bin"]["sha256"] != assets["adapter_model_sha256"]:
        raise RuntimeError("B0 A0 best-8240 adapter SHA-256 differs")
    if (adapter / "adapter_model.safetensors").exists():
        raise RuntimeError("Ambiguous A0 adapter payload")
    adapter_cfg = json.loads((adapter / "adapter_config.json").read_text())
    if (adapter_cfg["r"], adapter_cfg["lora_alpha"], adapter_cfg["lora_dropout"], adapter_cfg["bias"]) != (8, 16, .05, "none"):
        raise RuntimeError("B0 LoRA recipe differs")
    if set(adapter_cfg["target_modules"]) != set(LORA_MODULES) or set(adapter_cfg["modules_to_save"]) != set(ADAPTER_NAMES):
        raise RuntimeError("B0 LoRA target modules or active embedding/head differ")

    tokenizer = LlamaTokenizer.from_pretrained(adapter, local_files_only=True)
    original = LlamaTokenizer.from_pretrained(base, local_files_only=True)
    symbols = {symbol for sid in indices.values() for symbol in sid}
    original.add_tokens(sorted(symbols))
    if len(tokenizer) != 32918 or tokenizer.get_vocab() != original.get_vocab():
        raise RuntimeError("A0 tokenizer is not the fixed base plus ordered 918 SID tokens")
    tokenizer.pad_token_id, tokenizer.model_max_length, tokenizer.padding_side = 0, 2048, "right"
    token_ids = {s: tokenizer.convert_tokens_to_ids(s) for s in symbols}
    if any(tokenizer.encode(s, add_special_tokens=False) != [value] for s, value in token_ids.items()):
        raise RuntimeError("An A0 SID symbol is not one atomic added token")
    id_supports = tuple(sorted({token_ids[sid[pos]] for sid in indices.values()}) for pos in range(4))
    if tuple(map(len, id_supports)) != SID_SIZES:
        raise RuntimeError("A0 positional SID support sizes differ")
    identity = {
        "data": data_identity, "base_model": str(base), "base_revision": base.name,
        "base_config_sha256": assets["base_config_sha256"], "base_shards": shard_identity,
        "base_shard_sha_source": {"path": str(source_receipt), "sha256": native_eval.sha(source_receipt)},
        "versions": versions,
        "b0_step": assets["baseline_step"], "b0_adapter": str(adapter), "b0_adapter_files": adapter_identity,
        "b0_execution_commit": assets["baseline_source"], "shuffle_commit": assets["shuffle_source"],
        "catalog_items": len(indices), "distinct_complete_sids": len(catalog),
        "collision_groups": sum(len(items) > 1 for items in catalog.values()),
        "model_vocab": len(tokenizer), "positional_sid_support_sizes": list(SID_SIZES),
    }
    return SimpleNamespace(
        base=base, adapter=adapter, root=data_root, tokenizer=tokenizer, indices=indices, users=users,
        token_ids=token_ids, id_supports=id_supports, identity=identity)


def adapter_parameter_names():
    return {
        key: key.replace(".lora_A.weight", ".lora_A.default.weight").replace(".lora_B.weight", ".lora_B.default.weight")
        .replace(".embed_tokens.weight", ".embed_tokens.modules_to_save.default.weight")
        .replace(".lm_head.weight", ".lm_head.modules_to_save.default.weight")
        for key in native_eval.expected_adapter_shapes()
    }


def build_model(assets, training, state=None):
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_int8_training
    from transformers import LlamaForCausalLM

    _, _, letter, _ = author_modules()
    cls = letter.LETTER if training else LlamaForCausalLM
    # Keep the original Int8 initialization path's HF-selected FP16 load
    # dtype before BnB quantization. The published evaluator loads BF16.
    kwargs = {"load_in_8bit": True} if training else {"torch_dtype": torch.bfloat16}
    model, loading = cls.from_pretrained(
        assets.base, device_map={"": torch.cuda.current_device()},
        local_files_only=True, output_loading_info=True, **kwargs)
    # Transformers 4.31 regenerates the nonparameter rotary frequencies from the fixed config.
    def rotary_frequency(key):
        return key.startswith("model.layers.") and key.endswith(".self_attn.rotary_emb.inv_freq")

    if (any(not rotary_frequency(k) for k in loading["missing_keys"] + loading["unexpected_keys"])
            or loading["mismatched_keys"] or loading["error_msgs"]):
        raise RuntimeError(f"Base frozen tensors failed strict loading: {loading}")
    model.resize_token_embeddings(len(assets.tokenizer))
    if model.config.tie_word_embeddings or model.config.pretraining_tp != 1:
        raise RuntimeError("A0 uses separate full embedding/head and unsharded output projection")
    if training:
        model.set_hyper(.8)
        model = prepare_model_for_int8_training(model)
        from .llama_native.compat import restore_legacy_bnb_state_field
        assets.identity["bnb_compat"] = restore_legacy_bnb_state_field(model)
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=.05, target_modules=list(LORA_MODULES),
        modules_to_save=list(ADAPTER_NAMES), bias="none", task_type=TaskType.CAUSAL_LM,
        inference_mode=False))
    named = dict(model.named_parameters())
    shapes = native_eval.expected_adapter_shapes()
    key_map = adapter_parameter_names()
    expected = set(key_map.values())
    for name, parameter in named.items():
        parameter.requires_grad_(name in expected and training)
    if not expected.issubset(named):
        raise RuntimeError("A0 active parameter inventory differs")
    if sum(named[name].numel() for name in expected) != 289652736 or len(expected) != 450:
        raise RuntimeError("A0 active 450-key parameter shape/count differs")
    if state is None:
        saved = torch.load(assets.adapter / "adapter_model.bin", map_location="cpu", weights_only=True)
        if set(saved) != set(shapes):
            raise RuntimeError("A0 adapter has missing or unexpected saved tensor keys")
        state = {name: saved[key] for key, name in key_map.items()}
    if set(state) != expected:
        raise RuntimeError("E checkpoint complete trainable key set differs")

    decoder = model.get_base_model().model
    head = model.get_base_model().lm_head.modules_to_save.default
    embedding = decoder.embed_tokens.modules_to_save.default
    if head.weight is embedding.weight or head.weight.data_ptr() == embedding.weight.data_ptr():
        raise RuntimeError("A0 active head and embedding unexpectedly share storage")
    for key, name in key_map.items():
        parameter = named[name]
        source = state[name].detach()
        if tuple(source.shape) != shapes[key] or source.shape != parameter.shape:
            raise RuntimeError(f"Strict A0 shape mismatch: {key}")
        # PEFT 0.5 used FP32 LoRA tensors and BF16 active embedding/head
        # for the published evaluator, despite the frozen decoder being BF16.
        dtype = torch.float32 if training or ".lora_" in name else torch.bfloat16
        parameter.data = parameter.data.to(dtype)
        for start in range(0, source.shape[0], 1024):
            part = source[start:start + 1024]
            if not torch.isfinite(part).all():
                raise RuntimeError(f"Nonfinite A0 tensor: {key}")
            destination = parameter.data[start:start + 1024]
            destination.copy_(part)
            if not torch.equal(destination.cpu(), part.to(dtype=destination.dtype, device="cpu")):
                raise RuntimeError(f"Strict A0 parameter value readback mismatch: {key}")

    if training:
        from .llama_native.compat import install_peft05_out_of_place
        from transformers.models.llama.modeling_llama import LlamaRMSNorm
        compat = install_peft05_out_of_place(model)
        if compat["target_count"] != 224:
            raise RuntimeError("A0 Int8 compatibility target count differs")
        # The original BF16 engine cast activations/norms. The new stage keeps FP32
        # trainable masters and applies BF16 operations without duplicating AdamW state.
        for module in decoder.modules():
            if isinstance(module, LlamaRMSNorm):
                module.to(dtype=torch.bfloat16)
        embedding.register_forward_hook(lambda _module, _args, output: output.to(torch.bfloat16))
        model.config.use_cache = False
        assets.identity.update(trainable_tensors=len(expected), trainable_elements=289652736,
                               untied_active_embedding_head=True, strict_load_value_check=True,
                               peft_out_of_place=compat["target_count"])
    else:
        inventory = Counter(str(named[name].dtype) for name in expected)
        if inventory != {"torch.float32": 448, "torch.bfloat16": 2}:
            raise RuntimeError(f"Native BF16/FP32 active tensor dtype split differs: {inventory}")
        model.config.use_cache = True
    return model, decoder, head


class Route:
    selection_metric = "gold_ntp"
    greater_is_better = False

    def __init__(self, config):
        from fastchat.train.llama2_flash_attn_monkey_patch import replace_llama_attn_with_flash_attn
        from .llama_native import formal_attention
        from .llama_native.compat import adapt_fastchat_unpad_arity

        self.config = config
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.assets = fixed_assets(config)
        self.identity = self.assets.identity
        self.tokenizer = self.assets.tokenizer
        self.catalog = {
            tuple(self.assets.token_ids[s] for s in sid) for sid in self.assets.indices.values()
        }
        self.supports = tuple(torch.tensor(ids, device=self.device) for ids in self.assets.id_supports)
        self._policy = False
        self.chunk = config["candidate_chunk"]
        if not 1 <= self.chunk <= 20:
            raise ValueError("LLaMA candidate_chunk must be between 1 and 20")
        replace_llama_attn_with_flash_attn()
        self.identity["fastchat_unpad"] = adapt_fastchat_unpad_arity()
        self.fa2_report = formal_attention.install(
            {"flash_backward_deterministic": True, "recipe_identity": "A0 original deterministic FA2"},
            lambda *_args, **_kwargs: None)
        self.identity["fa2"] = {key: value for key, value in self.fa2_report.items() if key != "calls"}
        self.model, self.decoder, self.head = build_model(self.assets, training=True)
        self.parameters = tuple(p for p in self.model.parameters() if p.requires_grad)
        self._reference = tuple(p.detach().clone() for p in self.parameters)
        self._reference_digest = self._digest_reference()
        self._reference_calls = 0

        self.identity["reference_initial_trainables_sha256"] = self._reference_digest
        self.identity["policy_continuation_width"] = 1
        self.identity["policy_prefix_reuse"] = "exact identical prefixes, restoring candidate multiplicity"

        collator, data, _, prompt = author_modules()
        args = data_args(self.assets.root)
        self.collate = collator.Collator(args, self.tokenizer)
        train = data.SeqRecDataset(args, mode="train")
        if len(train) != 131837:
            raise RuntimeError("A0 training prefix range differs")
        self._prompts = train.prompts
        self._sft = prompt.sft_prompt
        if any("{item" in item["instruction"] or item["response"] != "{item}" for item in self._prompts):
            raise RuntimeError("An A0 SeqRec prompt's response/input boundary differs")
        rng = random.Random(config["seed"])
        self._rows = tuple(Row(d["inters"], d["item"], rng.randrange(len(self._prompts))) for d in train.inter_data)
        rng_state = np.random.get_state()
        try:
            np.random.seed(config["seed"])
            self.valid = data.SeqRecDataset(args, mode="valid", prompt_sample_num=2)
        finally:
            np.random.set_state(rng_state)
        if len(self.valid) != 49544:
            raise RuntimeError("A0 validation response range differs")
        self._preflight_inputs()

    def train_rows(self):
        return self._rows

    def history_length(self, row):
        return row.history.count(", ") + 1

    def target(self, row):
        result = self.tokenizer.encode(row.target_sid, add_special_tokens=False)
        if tuple(result) not in self.catalog:
            raise RuntimeError("A0 training target differs from the canonical item catalog")
        return result

    def _prompt(self, row):
        instruction = self._prompts[row.prompt_number]["instruction"].format(inters=row.history)
        return self._sft.format(instruction=instruction, response="")

    def _gold_row(self, row):
        prompt = self._prompt(row)
        return {"input_ids": prompt, "labels": prompt + row.target_sid}

    def _preflight_inputs(self):
        shortest = self._rows[0]
        longest = next(row for row in self._rows if self.history_length(row) == 20)
        evidence = []
        for row in (shortest, longest):
            prompt = self._prompt(row)
            prompt_ids = self.tokenizer.encode(prompt)
            item = self._gold_row(row)
            gold = self.collate([item])
            targets = [*self.target(row), self.tokenizer.eos_token_id]
            if (gold.input_ids[0].tolist() != prompt_ids + targets
                    or gold.labels[0].tolist() != [-100] * len(prompt_ids) + targets
                    or prompt_ids[0] != self.tokenizer.bos_token_id
                    or not gold.attention_mask.all()):
                raise RuntimeError("A0 prompt, gold four-token target, or EOS alignment differs from native collator")
            evidence.append({"history_items": self.history_length(row), "prompt_tokens": len(prompt_ids),
                             "target_positions": 4, "response_eos": self.tokenizer.eos_token_id,
                             "gold_supervised_tokens": len(targets), "prompt_masks_exact": True})
        self.identity["native_input_check"] = evidence

    @contextmanager
    def policy(self):
        previous = self.model.training
        previous_checkpointing = self.decoder.gradient_checkpointing
        previous_policy = self._policy
        self.model.eval()  # Includes every LoRA Dropout module.
        self.decoder.gradient_checkpointing = False  # Actor uses differentiable KV with explicit checkpoint().
        self._policy = True
        try:
            yield
        finally:
            self._policy = previous_policy
            self.decoder.gradient_checkpointing = previous_checkpointing
            self.model.train(previous)

    def _digest_reference(self):
        digest = hashlib.sha256()
        for parameter in self._reference:
            for part in parameter.split(1024):
                digest.update(part.cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    def audit(self):
        current = self._digest_reference()
        if current != self._reference_digest:
            raise RuntimeError("Frozen B0 adapter, embedding or head was modified")
        with torch.no_grad(), self.policy():
            longest = next(row for row in self._rows if self.history_length(row) == 20)
            example = torch.stack(tuple(level[:2] for level in self.supports[:3]), dim=1)
            solo = self.action_logits(longest, example[:1])
            joined = self.action_logits(longest, torch.cat((example, example[:1]), dim=0))
            equal = all(torch.equal(x[0], y[0]) and torch.equal(y[0], y[2])
                        for x, y in zip(solo, joined, strict=True))
        if not equal:
            raise RuntimeError("Identical policy prefix produces different distributions with other candidates present")
        calls = dict(self.fa2_report["calls"])
        if calls["native_dense"] != calls["extension_dense"] or calls["native_varlen"] != calls["extension_varlen"]:
            raise RuntimeError("A0 deterministic FA2 backward boundary counts differ")
        return {"reference_calls": self._reference_calls, "reference_initial_sha256": self._reference_digest,
                "reference_final_sha256": current, "a0_fa2_calls": calls,
                "candidate_companion_check": {"history_items": 20, "positions": 4,
                                              "singleton_and_joint_duplicates_equal": equal}}

    @contextmanager
    def reference(self):
        # Swap only before building a live graph. The optimizer's Parameter
        # objects remain unchanged. LoRA and both full B0 matrices are active.
        if torch.is_grad_enabled():
            raise RuntimeError("LLaMA reference requires an outer no_grad context")
        current = tuple(parameter.data for parameter in self.parameters)
        self._reference_calls += 1
        try:
            for parameter, b0 in zip(self.parameters, self._reference, strict=True):
                parameter.data = b0
            with self.policy():
                yield
        finally:
            for parameter, value in zip(self.parameters, current, strict=True):
                parameter.data = value

    def _decode(self, ids, past=None):
        if ids.ndim != 2 or ids.shape[0] != 1:
            raise RuntimeError("Int8 policy decode must isolate each complete prefix at batch width one")
        mask = torch.ones_like(ids)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = self.decoder(input_ids=ids, attention_mask=mask, past_key_values=past,
                                  use_cache=True, return_dict=True)
        return result.last_hidden_state[:, -1, :], result.past_key_values

    def _actor_decode(self, ids, past=None):
        if torch.is_grad_enabled():
            return checkpoint(self._decode, ids, past, use_reentrant=False, preserve_rng_state=False)
        return self._decode(ids, past)

    def _logits(self, hidden, pos):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = F.linear(hidden, self.head.weight.index_select(0, self.supports[pos]))
        return result.float()

    def _prefill(self, row):
        if not self._policy:
            raise RuntimeError("LLaMA actor probabilities require the deterministic policy context")
        input_ids = self.tokenizer(self._prompt(row), return_tensors="pt").input_ids.to(self.device)
        if input_ids.shape[1] + 4 > self.tokenizer.model_max_length:
            raise RuntimeError("Complete SID exceeds the native prompt length budget")
        return self._actor_decode(input_ids)

    def _next_actions(self, prefixes, parents, pos):
        # BitsAndBytes Int8 unions outlier columns across activations within
        # its batch. Width one keeps candidate siblings independent. Identical
        # prefixes may share their computed state and retain every occurrence.
        next_states, scores = {}, {}
        for prefix in prefixes:
            if prefix not in next_states:
                token = torch.tensor([[prefix[-1]]], dtype=torch.long, device=self.device)
                hidden, next_states[prefix] = self._actor_decode(token, parents[prefix[:-1]])
                scores[prefix] = self._logits(hidden, pos)
        return torch.cat([scores[prefix] for prefix in prefixes]), next_states

    def action_logits(self, row, ids):
        if ids.ndim != 2 or not 0 <= ids.shape[1] <= 4 or not ids.shape[0]:
            raise ValueError("LLaMA candidate prefix must have shape [candidates, 0..4]")
        hidden, past = self._prefill(row)
        out = [self._logits(hidden, 0).expand(ids.shape[0], -1)]
        states = {(): past}
        sequences = ids[:, :3].tolist()
        for pos in range(1, min(4, ids.shape[1] + 1)):
            prefixes = [tuple(t[:pos]) for t in sequences]
            logits, states = self._next_actions(prefixes, states, pos)
            out.append(logits)
        return out

    @torch.no_grad()
    def sample(self, row, G, generator):
        hidden, past = self._prefill(row)
        logits = self._logits(hidden, 0).expand(G, -1)
        prefixes = [()] * G
        states = {(): past}
        tokens, logps = [], []
        for pos in range(4):
            if pos:
                logits, states = self._next_actions(prefixes, states, pos)
            logp = logits.log_softmax(-1)
            sampled = torch.multinomial(logp.exp(), 1, replacement=True, generator=generator)
            token = self.supports[pos][sampled]
            tokens.append(token)
            logps.append(logp.gather(1, sampled))
            prefixes = [prefix + (value,) for prefix, (value,) in zip(prefixes, token.tolist(), strict=True)]
        return torch.cat(tokens, dim=1), torch.cat(logps, dim=1)

    def gold_weight(self, row):
        self.target(row)
        return 5

    def gold(self, row):
        # No mode switch with a live graph. The trainer runs actor backward in its
        # policy scope, then calls this original separate supervised path.
        if self._policy or not self.model.training:
            raise RuntimeError("Gold LLaMA NTP requires native training mode outside actor scope")
        self.decoder.gradient_checkpointing = True
        encoded = self.collate([self._gold_row(row)]).to(self.device)
        # Transformers 4.31 calls the checkpoint API directly and has no
        # per-model kwargs. Scope the API override to this single synchronous
        # forward; recomputation and dropout RNG restoration belong to the
        # resulting non-reentrant graph, including autograd.grad diagnostics.
        native_checkpoint = torch.utils.checkpoint.checkpoint
        torch.utils.checkpoint.checkpoint = partial(native_checkpoint, use_reentrant=False, preserve_rng_state=True)
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self.model(**encoded).loss
        finally:
            torch.utils.checkpoint.checkpoint = native_checkpoint

    @torch.no_grad()
    def evaluate(self, split, conditions, limit, output):
        if split not in {"valid", "validation"} or any(MODES[c.lower()] is not None for c in conditions):
            raise ValueError("Run evaluate_checkpoint in a fresh process for five-condition native BF16 beam.")
        count = len(self.valid) if not limit else min(limit, len(self.valid))
        indexes = [i * len(self.valid) // count for i in range(count)]
        started = time.monotonic()
        path = Path(output)
        path.mkdir(parents=True, exist_ok=True)
        losses = []
        with self.policy(), (path / "gold_ntp.jsonl").open("x") as stream:
            for index in indexes:
                encoded = self.collate([self.valid[index]]).to(self.device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = self.model(**encoded, use_cache=False).loss.item()
                if not math.isfinite(loss) or int((encoded.labels != -100).sum()) != 5:
                    raise RuntimeError(f"Invalid native gold validation row {index}")
                stream.write(json.dumps({"row_idx": index, "gold_ntp": loss, "supervised_tokens": 5}) + "\n")
                losses.append(loss)
        return {conditions[0]: {"gold_ntp": math.fsum(losses) / count, "rows": count,
                                "seconds": time.monotonic() - started}}


def beam_inputs(assets, split):
    collator, data_module, _, _ = author_modules()
    args = data_args(assets.root)
    data = data_module.SeqRecDataset(args, mode="test", prompt_id=0, sample_num=-1)
    offset = 1 if split == "test" else 2
    if offset == 2:
        args.sample_valid = False
        validation = data_module.SeqRecDataset(args, mode="valid", prompt_sample_num=1)
        data.inter_data = validation.inter_data
    if len(data) != 24772 or list(data.inters) != [row["user_id"] for row in assets.users]:
        raise RuntimeError("Native beam evaluator user axis differs")
    return data, offset, collator.TestCollator(args, assets.tokenizer)


def beam_row(assets, data, offset, index):
    user = assets.users[index]["user_id"]
    seq = data.inters[user]
    target_item = str(seq[-offset])
    return {"row_idx": index, "user_id": user, "target_item_id": target_item,
            "history_item_ids": list(map(str, seq[-offset - 20:-offset])),
            "target": "".join(data.indices[target_item])}


def beam_indices(data, limit):
    count = len(data) if limit is None else min(limit, len(data))
    if count <= 0:
        raise ValueError("Evaluation must have at least one input")
    return [i * len(data) // count for i in range(count)]


def freeze_validation_axis(config):
    assets = fixed_assets(config)
    data, offset, collator = beam_inputs(assets, "validation")
    rows = []
    for index in beam_indices(data, config["validation_rows"]):
        item = beam_row(assets, data, offset, index)
        inputs, targets = collator([data[index]])
        if targets != [item["target"]]:
            raise ValueError("Native validation prompt target differs from canonical target")
        item["input_token_ids"] = inputs.input_ids[0].tolist()
        rows.append(item)
    return {"unit": "one native validation user, history and target at offset -2",
            "prompt_id": 0, "available_users": len(data),
            "data": assets.identity["data"], "rows": rows}


def evaluate_checkpoint(config, state, split, conditions, limit, output, *, measurement=None):
    """Run immutable A0's 20-beam BF16 protocol after the train process exits."""
    from transformers.models.llama.modeling_llama import LlamaAttention

    if LlamaAttention.forward.__module__ != "transformers.models.llama.modeling_llama":
        raise RuntimeError("Native beam requires a fresh process with unpatched LLaMA eager attention")
    if split not in {"validation", "valid", "test"}:
        raise ValueError("LLaMA evaluation split must be validation or test")
    if config["shuffle_seed"] != 42 or not conditions:
        raise ValueError("Published A0 V2 uses fixed Shuffle seed 42 and at least one condition")
    native_root = str(NATIVE)
    if native_root not in sys.path:
        sys.path.insert(0, native_root)
    from lc_rec.shuffle_v2 import core
    from lc_rec.shuffle.core import transform as validate_off
    if Path(core.__file__).resolve() != NATIVE / "lc_rec/shuffle_v2/core.py":
        raise RuntimeError("LLaMA evaluator must import the bundled published V2 Shuffle source")

    total_start = time.monotonic()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    assets = fixed_assets(config)
    checkpoint_identity = config["checkpoint_identity"]
    if any(checkpoint_identity.get(key) != value for key, value in assets.identity.items()):
        raise RuntimeError("Native beam assets differ from the E checkpoint's training binding")
    model, _, _ = build_model(assets, training=False, state=state)
    model.eval()
    torch.cuda.synchronize()
    load_seconds = time.monotonic() - total_start
    if measurement is not None:
        measurement["model_loaded_monotonic_ns"] = time.monotonic_ns()
    config_receipt = {
        "split": split, "requested_limit": limit, "dtype": "bfloat16",
        "quantized": False, "attention": "native eager", "adapter": "strict named E checkpoint",
        "adapter_dtypes": {"lora": "448 torch.float32", "embed_tokens_and_lm_head": "2 torch.bfloat16"},
        "num_beams": 20, "num_return_sequences": 20, "max_new_tokens": 10, "early_stopping": True,
        "prompt_id": 0, "max_history_items": 20, "filter_items": False, "shuffle_seed": 42,
        "load_seconds": load_seconds, "data_identity": assets.identity,
        "evaluation_source_sha256": {p.name: native_eval.sha(p) for p in (
            NATIVE / "letter/evaluate.py", NATIVE / "official_cce.py", Path(core.__file__))},
    }
    with (output / "effective_eval.json").open("x") as stream:
        json.dump(config_receipt, stream, allow_nan=False, indent=2)

    data, offset, test_collator = beam_inputs(assets, split)
    tokenizer = assets.tokenizer
    allowed = data.get_prefix_allowed_tokens_fn(tokenizer)
    author = native_eval.load_evaluator(NATIVE / "letter")
    groupsizes = official_cce.build_sid_to_group_size(data.indices)
    unresolved = set(assets.token_ids.values())
    indexes = beam_indices(data, limit)
    count = len(indexes)
    axis = config.get("validation_axis", []) if offset == 2 and tuple(conditions) == ("Normal",) else []
    if axis and [row["row_idx"] for row in axis] != indexes:
        raise ValueError("LLaMA Normal validation indices differ from frozen axis")
    results = {}
    if measurement is not None:
        measurement["start_monotonic_ns"] = time.monotonic_ns()
    with torch.no_grad():
        for condition in conditions:
            mode = MODES[condition.lower()]
            scope = output / condition
            scope.mkdir(exist_ok=False)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            sums = {}
            times = []
            anomalies = Counter()
            started = time.monotonic()
            with (scope / "predictions.jsonl").open("x") as stream:
                for position, index in enumerate(indexes):
                    item = beam_row(assets, data, offset, index)
                    target = item["target"]
                    groups = [[assets.token_ids[token] for token in data.indices[history_item]]
                              for history_item in item["history_item_ids"]]
                    inputs, targets = test_collator([data[index]])
                    if targets != [target]:
                        raise RuntimeError("Beam gold item, SID, and canonical user index differ")
                    original = inputs.input_ids[0].tolist()
                    if axis and {**item, "input_token_ids": original} != axis[position]:
                        raise ValueError(f"LLaMA validation sample differs from frozen row {index}")
                    mask = inputs.attention_mask[0].tolist()
                    if mode:
                        tokens, shuffle = core.transform(original, mask, groups, unresolved, mode, index)
                    else:
                        tokens, shuffle = validate_off(original, mask, groups, unresolved, 0, index)
                    mask_cuda = torch.tensor([mask], device="cuda")
                    tokens_cuda = torch.tensor([tokens], device="cuda")
                    tick = time.monotonic()
                    generated = model.generate(
                        input_ids=tokens_cuda, attention_mask=mask_cuda, max_new_tokens=10,
                        prefix_allowed_tokens_fn=allowed, num_beams=20, num_return_sequences=20,
                        output_scores=True, return_dict_in_generate=True, early_stopping=True)
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - tick
                    # Preserve native HF sequence scores (FP32); write JSON double
                    # precision numeric representations exactly representing them.
                    times.append(elapsed)
                    sequences = generated.sequences.cpu().tolist()
                    scores = generated.sequences_scores.float().cpu().tolist()
                    decoded = tokenizer.batch_decode(generated.sequences, skip_special_tokens=True)
                    if len(sequences) != 20 or not all(map(math.isfinite, scores)):
                        raise RuntimeError("Native beam must return twenty finite sequence scores")
                    predictions, suffixes = [], []
                    for sequence, response in zip(sequences, decoded, strict=True):
                        suffix = sequence[len(tokens):]
                        if (sequence[:len(tokens)] != tokens or tokenizer.eos_token_id not in suffix):
                            raise RuntimeError("Native beam sequence lost its prompt or terminal EOS")
                        eos = suffix.index(tokenizer.eos_token_id)
                        if eos != 4 or any(token not in data.allowed_tokens[i] for i, token in enumerate(suffix[:eos + 1])):
                            raise RuntimeError("Native beam generated a token outside its original positional support")
                        if any(token not in {tokenizer.eos_token_id, tokenizer.pad_token_id} for token in suffix[eos + 1:]):
                            raise RuntimeError("Unexpected token after native beam EOS")
                        suffixes.append(suffix)
                        predictions.append(native_eval.normalized_prediction(response))
                    order = sorted(range(20), key=scores.__getitem__, reverse=True)
                    ordered = [predictions[i] for i in order]
                    relevance = author.get_topk_results(decoded, list(scores), [target], 20, all_items=None)[0]
                    if relevance != [int(sid == target) for sid in ordered]:
                        raise RuntimeError("Native metric sorting/decoded SID demarcation differs")
                    values = author.get_metrics_results(
                        [relevance], [f"hit@{k}" for k in (1, 5, 10, 20)] + [f"ndcg@{k}" for k in (5, 10, 20)])
                    first = relevance.index(1) + 1 if any(relevance) else 0
                    values.update({f"mrr@{k}": 1 / first if 0 < first <= k else 0.0 for k in (5, 10, 20)})
                    values.update(official_cce.compute_cce_metrics(ordered, target, groupsizes, [5, 10, 20]))
                    anomalies["invalid_complete_sid_candidates"] += sum(sid not in groupsizes for sid in ordered)
                    anomalies["duplicate_candidate_occurrences"] += 20 - len(set(ordered))
                    anomalies["colliding_sid_candidate_occurrences"] += sum(groupsizes.get(sid, 0) > 1 for sid in ordered)
                    anomalies["targets_with_colliding_sid"] += int(groupsizes[target] > 1)
                    record = {
                        **item, "target_group_size": groupsizes[target],
                        "input_token_ids": tokens, "attention_mask": mask,
                        "candidates": [{"generation_order": i, "sid": predictions[i], "sequence_score": scores[i],
                                        "generated_token_ids": suffixes[i], "raw_decoded": decoded[i]}
                                       for i in range(20)],
                        "sorted_generation_order": order, "relevance": relevance, "metrics": values,
                        "shuffle": shuffle if limit else {k: v for k, v in shuffle.items() if k != "groups"},
                        "generation_seconds": elapsed,
                    }
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    for key, value in values.items():
                        sums.setdefault(key, []).append(value)
            metrics = {key: math.fsum(value) / count for key, value in sums.items()}
            results[condition] = {
                **metrics, "users": count, "candidates": count * 20, "anomalies": dict(anomalies),
                "seconds": time.monotonic() - started, "generation_seconds": math.fsum(times),
                "allocator_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "allocator_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            }
            with (scope / "metrics.json").open("x") as stream:
                json.dump(results[condition], stream, indent=2, allow_nan=False)
    if measurement is not None:
        measurement["end_monotonic_ns"] = time.monotonic_ns()
    return results
