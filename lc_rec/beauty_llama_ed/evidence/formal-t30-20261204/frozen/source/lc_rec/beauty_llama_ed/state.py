"""Pinned model construction and strict trainable-state serialization."""

import hashlib
import importlib.metadata
import os
from pathlib import Path
import random
from uuid import uuid4

import numpy as np
import torch

from lc_rec.beauty_history_attention.identity import require, verify_base_model
from lc_rec.beauty_history_attention.prediction_store import fsync_dir
from lc_rec.beauty_history_attention.train import HISTORICAL_VERSIONS
from lc_rec.letter.scripts.compat import install_peft05_out_of_place, restore_legacy_bnb_state_field
from .model import EncoderDecoder


def build(config, tokenizer, *, quantized):
    from peft import LoraConfig, get_peft_model, prepare_model_for_int8_training
    from transformers import LlamaForCausalLM

    versions = {k: importlib.metadata.version(k) for k in HISTORICAL_VERSIONS}
    require(all(versions[k].split("+")[0] == v for k, v in HISTORICAL_VERSIONS.items()),
            "runtime packages differ from A-prime/B")
    identity = verify_base_model(config["model"])
    recipe = config["recipe"]
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(recipe["seed"])
        options = dict(local_files_only=True, device_map={"": 0}, torch_dtype=torch.bfloat16)
        if quantized:
            options["load_in_8bit"] = True
        base = LlamaForCausalLM.from_pretrained(config["model"], **options)
        cfg = base.config
        require((cfg.hidden_size, cfg.num_attention_heads, cfg.num_hidden_layers,
                 cfg.vocab_size, cfg.bos_token_id, cfg.eos_token_id) == (4096, 32, 32, 32000, 1, 2),
                "wrong fixed LLaMA architecture")
        # Initialize appended rows in FP32 from the original seed and retain the whole matrices.
        base.model.embed_tokens.float()
        base.lm_head.float()
        base.resize_token_embeddings(len(tokenizer))
        if quantized:
            prepare_model_for_int8_training(base, use_gradient_checkpointing=False)
            restore_legacy_bnb_state_field(base)
        peft = get_peft_model(base, LoraConfig(
            r=recipe["lora_r"], lora_alpha=recipe["lora_alpha"], lora_dropout=recipe["lora_dropout"],
            target_modules=recipe["lora_target_modules"].split(","), bias="none", inference_mode=False))
        compat = install_peft05_out_of_place(peft) if quantized else None
        for name, parameter in base.named_parameters():
            if "lora_" in name or name in {"model.embed_tokens.weight", "lm_head.weight"}:
                require(parameter.requires_grad or "lora_" not in name, "PEFT LoRA unexpectedly frozen")
                parameter.requires_grad_(True)
                parameter.data = parameter.data.float()
        # PEFT int8 preparation promoted norm scales. Restore their existing BF16 forward precision.
        for layer in base.model.layers:
            layer.input_layernorm.to(torch.bfloat16)
            layer.post_attention_layernorm.to(torch.bfloat16)
        base.model.norm.to(torch.bfloat16)
    model = EncoderDecoder(base, config["cross_layers"], config["cross_width"],
                           config["cross_seed"], recipe["temperature"])
    model.cross.to("cuda:0")
    trainable = trainable_state(model)
    intended = {name for name, _ in model.named_parameters() if
                name.startswith("cross.") or ".lora_" in name or name in
                {"backbone.model.embed_tokens.weight", "backbone.lm_head.weight"}}
    require(set(trainable) == intended and len(intended) == 450 + len(model.cross) * 5,
            "unexpected state/parameter identity")
    require(all(p.dtype == torch.float32 for p in trainable.values()), "expected FP32 optimizer parameters")
    require(len({id(p) for p in model.parameters()}) == len(list(model.named_parameters())),
            "unexpected duplicate parameter ownership")
    return model, dict(versions=versions, base=identity, quantized=quantized, bnb=compat,
                       parameters={n: dict(shape=list(p.shape), dtype=str(p.dtype), trainable=p.requires_grad)
                                   for n, p in model.named_parameters()})


def trainable_state(model):
    return {name: value for name, value in model.named_parameters() if value.requires_grad}


@torch.no_grad()
def load_exact(model, state):
    expected = trainable_state(model)
    require(expected.keys() == state.keys(), "checkpoint missing or extra trainable parameter keys")
    for name, value in state.items():
        dest = expected[name]
        require(dest.shape == value.shape and dest.dtype == value.dtype, f"checkpoint tensor mismatch: {name}")
        dest.copy_(value)


def digest(value):
    array = value.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(memoryview(array)).hexdigest()


def digests(model, *, trainable):
    return {name: digest(p) for name, p in model.named_parameters() if p.requires_grad == trainable}


def rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state())


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state(state["cuda"])


def atomic_save(path, payload):
    path = Path(path)
    pending = path.with_name(f".{path.name}.{uuid4().hex}")
    with pending.open("xb") as stream:
        torch.save(payload, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)
    fsync_dir(path.parent)


def cpu_state(model):
    return {name: p.detach().cpu() for name, p in trainable_state(model).items()}
