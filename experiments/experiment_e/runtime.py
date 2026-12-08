"""Runtime measurements and atomic training-state persistence."""

import json
import random

import numpy as np
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path

import torch


def json_file(path, obj):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def append_json(path, obj):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")


def proc_read(name, keys):
    lines = Path(name).read_text().splitlines()
    return {line.split(":")[0]: line.split(":", 1)[1].strip()
            for line in lines if line.partition(":")[0] in keys}


class Stages:
    def __init__(self, output, enabled=True):
        self.out = output
        self.enabled = enabled
        self.update = 0

    @contextmanager
    def stage(self, name):
        if not self.enabled:
            yield
            return
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.time()
        ok = False
        try:
            yield
            torch.cuda.synchronize()
            ok = True
        finally:
            append_json(self.out / "stages.jsonl", {
                "stage": name, "step": self.update, "pid": os.getpid(),
                "start_unix": start, "wall_sec": time.time() - start, "ok": ok,
                "peak_allocated_B": torch.cuda.max_memory_allocated(),
                "peak_reserved_B": torch.cuda.max_memory_reserved(),
                "allocated_end_B": torch.cuda.memory_allocated(),
                "reserved_end_B": torch.cuda.memory_reserved(),
                "self": proc_read("/proc/self/status", {"VmRSS", "VmHWM", "Threads"}),
                "io": proc_read("/proc/self/io", {"read_bytes", "write_bytes"}),
                "host": proc_read("/proc/meminfo", {"MemAvailable", "SwapFree"}),
            })


def require_disk(path, minimum_gib):
    free = shutil.disk_usage(path).free
    if free < minimum_gib * 1024**3:
        raise RuntimeError(f"free output disk {free} B below {minimum_gib} GiB")


def save(path, route, params, optimizer, generator, step, config, best, continuation=None):
    payload = {
        "format": 1, "mode": config["mode"], "step": step, "config": config,
        "identity": route.identity, "best": best,
        "parameters": {name: value.detach().cpu() for name, value in params.items()},
        "optimizer": optimizer.state_dict(), "cuda_rng": torch.cuda.get_rng_state(),
        "cpu_rng": torch.get_rng_state(), "candidate_rng": generator.get_state(),
        "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
    }
    if continuation is not None:
        payload["continuation"] = continuation
    if hasattr(route, "checkpoint_buffers"):
        payload["buffers"] = route.checkpoint_buffers()
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def restore_parameters(route, params, state, config, strict_identity=True):
    if state["format"] != 1 or state["mode"] != config["mode"]:
        raise ValueError("checkpoint format or run mode mismatch")
    if strict_identity and state["identity"] != route.identity:
        raise ValueError("checkpoint asset identities differ")
    saved = state["parameters"]
    if set(saved) != set(params):
        raise ValueError(f"trainable parameter keys changed: {set(saved) ^ set(params)}")
    with torch.no_grad():
        for name, current in params.items():
            value = saved[name]
            if value.shape != current.shape or value.dtype != current.dtype:
                raise ValueError(f"shape or dtype mismatch on restore: {name}")
            current.copy_(value)
    if "buffers" in state:
        route.restore_buffers(state["buffers"])


def restore(path, route, params, optimizer, generator, config, continuation=None, audit=False):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["config"] != config:
        raise ValueError("checkpoint effective configuration changed")
    if continuation is not None and state.get("continuation") != continuation:
        raise ValueError("Checkpoint run identity, data schedule or cursor changed")
    restore_parameters(route, params, state, config)
    optimizer.load_state_dict(state["optimizer"])
    torch.cuda.set_rng_state(state["cuda_rng"])
    torch.set_rng_state(state["cpu_rng"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    generator.set_state(state["candidate_rng"])
    if audit:
        current = optimizer.state_dict()
        if current["param_groups"] != state["optimizer"]["param_groups"]:
            raise ValueError("Restored optimizer groups or LR differ")
        if not all(torch.equal(value.detach().cpu(), state["parameters"][name])
                   for name, value in params.items()):
            raise ValueError("Restored parameter values differ")
        saved_opt = state["optimizer"]["state"]
        if current["state"].keys() != saved_opt.keys() or not all(
            fields.keys() == saved_opt[key].keys() and all(
                torch.equal(value.cpu(), saved_opt[key][name]) for name, value in fields.items())
            for key, fields in current["state"].items()
        ):
            raise ValueError("Restored optimizer tensors differ")
        restored_np = np.random.get_state()
        saved_np = state["numpy_rng"]
        if (not torch.equal(generator.get_state(), state["candidate_rng"])
                or not torch.equal(torch.cuda.get_rng_state(), state["cuda_rng"])
                or not torch.equal(torch.get_rng_state(), state["cpu_rng"])
                or random.getstate() != state["python_rng"]
                or restored_np[0] != saved_np[0] or restored_np[2:] != saved_np[2:]
                or not np.array_equal(restored_np[1], saved_np[1])):
            raise ValueError("Restored candidate, Torch CPU/CUDA, Python or NumPy RNG differs")
    return state["step"], state["best"]
