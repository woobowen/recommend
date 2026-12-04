"""Independent read-only fixed-prefix operator trace; never trains or submits jobs.

Reference FP32 replays upcast the currently loaded BF16 base numerical weights
and retain loaded FP32 LoRA values. They are not original FP32 checkpoint loads.
Run with a frozen repository on PYTHONPATH using the installed LETTER env.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from lc_rec.beauty_llama_ed.data import Data
from lc_rec.beauty_llama_ed.generate import padded
from lc_rec.beauty_llama_ed.state import build, load_exact
from lc_rec.beauty_llama_ed.train_config import CONFIG, config_at
from lc_rec.beauty_llama_ed import model as implementation


def tensor(value):
    if isinstance(value, (tuple, list)):
        value = value[0]
    return value.detach().cpu().clone()


def delta(a, b):
    a, b = a.double(), b.double()
    diff = (a-b).abs()
    return dict(exact=torch.equal(a, b), max_abs=float(diff.max()),
                rms=float(diff.square().mean().sqrt()),
                relative_l2=float(diff.norm()/a.norm().clamp_min(1e-30)))


@torch.no_grad()
def linear_reference(module, value):
    """Independent linear + active eval LoRA, no autocast, no TF32."""
    device = module.weight.device
    value = value.to(device).float()
    with torch.autocast(device.type, enabled=False):
        bias = None if getattr(module, "bias", None) is None else module.bias.float()
        result = F.linear(value, module.weight.float(), bias)
        if hasattr(module, "lora_A") and not getattr(module, "disable_adapters", False):
            active = module.active_adapter
            if active in module.lora_A:
                result += F.linear(F.linear(value, module.lora_A[active].weight.float()),
                                   module.lora_B[active].weight.float()) * module.scaling[active]
    return result.cpu()


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--training", type=Path, required=True)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--user", type=int, default=0)
    p.add_argument("--candidate-group", type=int, default=0)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.monotonic()
    config = config_at(args.config)
    data = Data(config)
    training = json.loads((args.training / "complete.json").read_text())
    payload = torch.load(args.training / training["selected_file"], map_location="cpu", weights_only=True)
    model, record = build(config, data.tokenizer, quantized=False)
    load_exact(model, payload["trainable"])
    del payload
    model.eval()
    groups = json.loads(args.candidates.read_text())["cached_batched"]
    selected = groups[args.candidate_group]
    targets = torch.tensor([ids for ids, _ in selected], device="cuda")
    ids = torch.cat((torch.ones_like(targets[:, :1]), targets[:, :4]), 1)
    source = data.tokenizer(data.test[args.user]["input_ids"])["input_ids"]
    source_ids, source_mask = padded([source])
    with torch.autocast("cuda", torch.bfloat16):
        memory = model.encode(source_ids, source_mask)
        projected = {name: tuple(x.expand(20, -1, -1, -1).contiguous() for x in kv)
                     for name, kv in model.project_memory(memory).items()}
    memory = memory.expand(20, -1, -1)
    source_mask = source_mask.expand(20, -1)
    traces = defaultdict(list)
    modules = {}
    mode = ["full"]
    hooks = []
    sequence = []
    current_attention = [None]
    rope_traces = defaultdict(list)
    original_rope = implementation.apply_rotary_pos_emb

    def rope_observer(q, k, cos, sin, positions):
        rotated_q, rotated_k = original_rope(q, k, cos, sin, positions)
        rope_traces[(mode[0], current_attention[0])].append(dict(
            q_before=tensor(q), k_before=tensor(k), q_after=tensor(rotated_q), k_after=tensor(rotated_k),
            positions=tensor(positions), cos=tensor(cos), sin=tensor(sin)))
        return rotated_q, rotated_k

    implementation.apply_rotary_pos_emb = rope_observer

    def install(name, module):
        modules[name] = module
        if name.endswith(".self"):
            def pre_hook(mod, inputs, kwargs):
                current_attention[0] = name
            hooks.append(module.register_forward_pre_hook(pre_hook, with_kwargs=True))
        def hook(mod, inputs, kwargs, output):
            value = output[0] if isinstance(output, tuple) else output
            if not isinstance(value, torch.Tensor) or value.ndim != 3:
                return
            hidden = inputs[0] if inputs else kwargs["hidden_states"]
            if mode[0] == "full":
                sequence.append(name)
            entry = dict(input=tensor(hidden), output=tensor(value),
                input_shape=list(hidden.shape), output_shape=list(value.shape),
                input_stride=list(hidden.stride()), output_stride=list(value.stride()),
                input_dtype=str(hidden.dtype), output_dtype=str(value.dtype))
            if name.endswith(".self"):
                entry["mask"] = tensor(kwargs["attention_mask"])
                entry["positions"] = tensor(kwargs["position_ids"])
                entry["cache_k"], entry["cache_v"] = map(tensor, output[2])
            traces[(mode[0], name)].append(entry)
        hooks.append(module.register_forward_hook(hook, with_kwargs=True))

    install("embedding", model.backbone.model.embed_tokens)
    for i, layer in enumerate(model.backbone.model.layers):
        install(f"layer.{i}.input_norm", layer.input_layernorm)
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            install(f"layer.{i}.self.{name}", getattr(layer.self_attn, name))
        install(f"layer.{i}.self", layer.self_attn)
        install(f"layer.{i}.post_norm", layer.post_attention_layernorm)
        for name in ("gate_proj", "up_proj", "down_proj"):
            install(f"layer.{i}.mlp.{name}", getattr(layer.mlp, name))
        install(f"layer.{i}.mlp", layer.mlp)
        install(f"layer.{i}.block", layer)
        if str(i) in model.cross:
            install(f"layer.{i}.cross", model.cross[str(i)])
    install("final_norm", model.backbone.model.norm)
    install("head", model.backbone.lm_head)
    with torch.autocast("cuda", torch.bfloat16):
        full, _ = model.decode(ids, memory, source_mask, projected=projected, cache=True)
        mode[0] = "incremental"
        past = None
        pieces = []
        for i in range(5):
            value, past = model.decode(ids[:, i:i+1], memory, source_mask,
                                      projected=projected, past=past, cache=True)
            pieces.append(value)
        incremental = torch.cat(pieces, 1)
    for hook in hooks:
        hook.remove()
    implementation.apply_rotary_pos_emb = original_rope
    results = []
    first = None
    witnesses = {}
    for name in sequence:
        left = traces[("full", name)][0]
        right_parts = traces[("incremental", name)]
        right = {key: torch.cat([entry[key] for entry in right_parts], 1) for key in ("input", "output")}
        large_keys = ("input", "output", "cache_k", "cache_v", "mask", "positions")
        item = dict(name=name, input_delta=delta(left["input"], right["input"]),
                    output_delta=delta(left["output"], right["output"]),
                    full_metadata={k:v for k,v in left.items() if k not in large_keys},
                    incremental_metadata=[{k:v for k,v in entry.items() if k not in large_keys}
                                          for entry in right_parts])
        if name.endswith(".self"):
            ropes = rope_traces[("full", name)][0]
            incremental_ropes = rope_traces[("incremental", name)]
            item["rope_and_cache"] = {key: delta(ropes[key], torch.cat([x[key] for x in incremental_ropes], 2))
                                      for key in ("q_before", "k_before", "q_after", "k_after")}
            for key in ("cache_k", "cache_v"):
                item["rope_and_cache"][key] = delta(left[key], torch.cat([x[key][:, :, -1:] for x in right_parts], 2))
            item["decoder_positions"] = left["positions"].tolist()
            item["incremental_decoder_positions"] = [x["positions"].tolist() for x in right_parts]
            item["mask_rows"] = [x["mask"].tolist() for x in right_parts]
            if name == "layer.0.self":
                witnesses[name+":full_rope"] = ropes
                witnesses[name+":incremental_rope"] = incremental_ropes
                witnesses[name+":full_self"] = {k:left[k] for k in ("cache_k", "cache_v", "mask", "positions")}
                witnesses[name+":incremental_self"] = [{k:x[k] for k in ("cache_k", "cache_v", "mask", "positions")} for x in right_parts]
        module = modules[name]
        if first is None and not item["output_delta"]["exact"]:
            first = name
            witnesses.update({f"{name}:full:{key}": left[key] for key in ("input", "output")})
            witnesses.update({f"{name}:incremental:{key}": right[key] for key in ("input", "output")})
        # Replay all seven projections of the first layer, and any later
        # projection with identical inputs and unequal outputs.
        if hasattr(module, "weight") and module.weight.ndim == 2 and (
                name.startswith("layer.0.") or
                (item["input_delta"]["exact"] and not item["output_delta"]["exact"])):
            fp_full = linear_reference(module, left["input"])
            fp_rows = torch.cat([linear_reference(module, x["input"]) for x in right_parts], 1)
            item["fp32_replay"] = dict(shape_delta=delta(fp_full, fp_rows),
                full_bf16_vs_fp32=delta(fp_full, left["output"]),
                incremental_bf16_vs_fp32=delta(fp_rows, right["output"]),
                note="Current loaded BF16 base values upcast; checkpoint FP32 LoRA; no original higher precision reload")
            if name == first:
                witnesses[f"{name}:fp32_full"] = fp_full
                witnesses[f"{name}:fp32_incremental"] = fp_rows
        results.append(item)
    logp_full, logp_inc = full.double().log_softmax(-1), incremental.double().log_softmax(-1)
    chosen_full = logp_full.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    chosen_inc = logp_inc.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    summary = dict(status="DIAGNOSTIC_ONLY", user=args.user, length=len(source),
        ids=ids.cpu().tolist(), first_output_divergence=first,
        logits=delta(full, incremental), logprob=delta(logp_full, logp_inc),
        selected_logprob=delta(chosen_full, chosen_inc),
        normalized_score=delta(chosen_full.sum(1)/5, chosen_inc.sum(1)/5),
        per_token_full=chosen_full.cpu().tolist(), per_token_incremental=chosen_inc.cpu().tolist(),
        modules=results, torch_version=torch.__version__, elapsed=time.monotonic()-started,
        peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved())
    torch.save(witnesses, args.output / "first-divergence-witness.pt")
    (args.output / "operator-trace.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps({k:v for k,v in summary.items() if k not in ("modules", "ids", "per_token_full", "per_token_incremental")}))


if __name__ == "__main__":
    main()
