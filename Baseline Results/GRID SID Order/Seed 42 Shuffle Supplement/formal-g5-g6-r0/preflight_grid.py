"""Run a bounded GRID supplement preflight using a verified frozen configuration."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

from grid_capture import Capture
from grid_suffix import adapted_model
from test_identity import load_test_axis

MODES = {"N": 0, "S2": 2, "S3a": 3, "S3b": 3, "S4": 4}
TARGETS = {"G1": ("S2", "S3b"), "G2": ("S2", "S3b"), "G3": ("S2", "S3b"),
           "G4": ("S2", "S3b"), "G5": ("S2", "S3a", "S3b", "S4")}


def digest(path):
    with open(path, "rb") as file:
        value = hashlib.sha256()
        for block in iter(lambda: file.read(8 * 1024 * 1024), b""):
            value.update(block)
        return value.hexdigest()


def write(path, body):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(body, indent=2) + "\n", encoding="utf8")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binding", type=Path)
    parser.add_argument("condition", choices=MODES)
    parser.add_argument("output", type=Path)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--formal", action="store_true")
    args = parser.parse_args()
    binding = json.loads(args.binding.read_text(encoding="utf-8-sig"))
    mode = args.condition
    if mode not in (*TARGETS[binding["id"]], "N"):
        raise ValueError("Condition is outside this model's approved matrix")
    if args.formal and (not args.capture or mode == "N"):
        parser.error("Formal mode requires candidate recording and a new condition")
    snapshot = Path(binding["snapshot"])
    for path, expected in binding["files"].items():
        if digest(path) != expected:
            raise ValueError(f"Frozen input mismatch: {path}")
    if "source_manifest" in binding:
        manifest = binding["source_manifest"]
        if digest(manifest["path"]) != manifest["sha256"]:
            raise ValueError("Frozen source manifest differs")
        source = json.loads(Path(manifest["path"]).read_text(encoding="utf8"))
        for relative, expected in source.get("files", source).items():
            if digest(snapshot / relative) != expected:
                raise ValueError(f"Frozen source mismatch: {relative}")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(snapshot))
    os.chdir(binding["project"])
    os.environ.update(PROJECT_ROOT=binding["project"], OMP_NUM_THREADS="4",
                      TF_CPP_MIN_LOG_LEVEL="3", TF_NUM_INTRAOP_THREADS="2",
                      TF_NUM_INTEROP_THREADS="2", CUBLAS_WORKSPACE_CONFIG=":4096:8")
    for key in ("METADATA_DIR", "LOCAL_RANK", "RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        os.environ.pop(key, None)

    import lightning as L
    from lightning.pytorch.callbacks import Callback
    from hydra.utils import get_class
    from omegaconf import OmegaConf, open_dict
    import torch
    import src.utils.custom_hydra_resolvers
    from src.utils.launcher_utils import pipeline_launcher

    cfg = OmegaConf.load(binding["config"])
    if cfg.seed != 42 or cfg.model.eval_seed != 2026 or cfg.model.num_hierarchies != 4:
        raise ValueError("Unexpected frozen GRID settings")
    original_target = cfg.model._target_
    checkpoint = binding["checkpoint"]
    count = MODES[mode]
    globals()["Supplement"] = adapted_model(get_class(original_target), mode)
    with open_dict(cfg):
        cfg.model._target_ = "__main__.Supplement"
        cfg.model.shuffle_embedding_on_test = bool(count)
        cfg.model.hierarchies_to_shuffle = count or 3
        cfg.train = False
        cfg.test = True
        cfg.ckpt_path = checkpoint
        if args.formal:
            if cfg.trainer.get("limit_test_batches", 1.0) != 1.0:
                raise ValueError("Frozen configuration limits formal coverage")
        else:
            cfg.trainer.limit_test_batches = 2
        for key, path in {"root_dir": snapshot, "output_dir": out, "log_dir": out / "logs",
                          "profile_dir": out / "profile_output", "metadata_dir": out / "metadata"}.items():
            cfg.paths[key] = str(path)
        cfg.trainer.default_root_dir = str(out)
        cfg.callbacks.model_checkpoint.dirpath = str(out / "checkpoints")
        cfg.logger.csv.save_dir = str(out)
    OmegaConf.save(cfg, out / "effective_config.yaml", resolve=True)
    write(out / "binding.json", binding)
    torch.use_deterministic_algorithms(cfg.trainer.deterministic)
    torch.set_float32_matmul_precision("medium")

    class Progress(Callback):
        users = 0
        batches = 0
        inference_started = None
        inference_ended = None

        def on_test_batch_start(self, trainer, model, batch, index):
            if model.training:
                raise ValueError("Native evaluator entered with the model in training mode")
            if self.inference_started is None:
                self.inference_started = time.monotonic()

        def on_test_batch_end(self, trainer, model, outputs, batch, index):
            self.inference_ended = time.monotonic()
            self.batches += 1
            self.users += batch[0].mask.size(0)
            if self.batches == 1 or self.batches % 25 == 0:
                write(out / "progress.json", {"users": self.users, "batches": self.batches,
                                                "expected_users": binding["expected_users"]})

    progress = Progress()
    test_axis = load_test_axis(binding, torch)
    capture = Capture(torch, out / "candidates.jsonl.gz" if args.capture else None, test_axis)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    try:
        with pipeline_launcher(cfg) as pipe:
            pipe.trainer.callbacks.append(progress)
            pipe.model.strict_loading = True
            if capture is not None:
                original_step = pipe.model.test_step
                pipe.model.test_step = lambda batch, batch_idx: capture.run_step(
                    pipe.model, original_step, batch, batch_idx)
            L.seed_everything(cfg.model.eval_seed, workers=True)
            metrics, = pipe.trainer.test(pipe.model, datamodule=pipe.datamodule, ckpt_path=checkpoint)
            calls = pipe.model.shuffle_calls
    finally:
        if capture is not None:
            capture.close()

    if calls != (progress.batches * 2 if count else 0):
        raise ValueError(f"Unexpected shuffle calls: {calls}")
    if progress.users <= 0 or not all(map(math.isfinite, metrics.values())):
        raise ValueError("Missing users or nonfinite native metric")
    if capture is not None and capture.row != progress.users:
        raise ValueError("Candidate output does not cover the preflight users")
    if args.formal and capture.users != test_axis.keys():
        raise ValueError("Formal observations do not cover the complete frozen user axis")
    write(out / "preflight.json", {
        "model": binding["id"], "condition": mode, "native_class": original_target,
        "checkpoint_sha256": binding["files"][checkpoint], "train_seed": 42, "eval_seed": 2026,
        "candidate_identity_sha256": capture.identity.hexdigest(), "full_test": args.formal,
        "users": progress.users, "batches": progress.batches,
        "shuffle_calls": calls, "metrics": metrics, "candidate_capture": args.capture,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "batch_window_seconds": progress.inference_ended - progress.inference_started,
        "elapsed_seconds": time.monotonic() - start,
    })


if __name__ == "__main__":
    main()
