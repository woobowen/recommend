"""Train one Instruments decoder-only checkpoint and evaluate three history orders."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--checked-preflight", type=Path)
    args = parser.parse_args()
    runtime = Path(__file__).resolve().parent
    snapshot = runtime / "source_snapshot"
    root = args.project.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True)
    os.environ.update(
        CUDA_VISIBLE_DEVICES=args.gpu, OMP_NUM_THREADS="4", TF_CPP_MIN_LOG_LEVEL="3",
        TF_NUM_INTRAOP_THREADS="2", TF_NUM_INTEROP_THREADS="2",
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    for key in ("PROJECT_ROOT", "METADATA_DIR", "LOCAL_RANK", "RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        os.environ.pop(key, None)
    os.environ["PROJECT_ROOT"] = str(root)
    sys.path.insert(0, str(snapshot))
    os.chdir(root)
    import lightning as L
    from lightning.pytorch.callbacks import Callback
    from omegaconf import OmegaConf
    import torch
    import transformers
    import src.utils.custom_hydra_resolvers
    from src.utils.launcher_utils import pipeline_launcher

    files = sorted(p for p in snapshot.rglob("*") if p.suffix in {".py", ".yaml", ".yml"})
    files += [runtime / name for name in ("decoder_only.py", "run.py", "launch.py", "baseline.yaml", "baseline_inputs.json")]
    manifest = {str(p.relative_to(runtime)): sha(p) for p in files}
    write(out / "source_manifest.json", manifest)
    if not args.preflight:
        checked = args.checked_preflight
        assert checked and json.loads((checked / "stage_result.json").read_text())["completed"]
        assert all(json.loads((checked / "generation_checks.json").read_text()).values())
        assert json.loads((checked / "source_manifest.json").read_text()) == manifest

    provenance = json.loads((runtime / "baseline_inputs.json").read_text())
    cfg = OmegaConf.load(runtime / "baseline.yaml")
    sid = Path(cfg.semantic_id_path)
    sid_hash = sha(sid)
    assert sid == Path(provenance["sid_path"]) and sid_hash == provenance["sid_sha256"]
    raw_hashes = {}
    for split, identity in provenance["splits"].items():
        files = sorted((Path(cfg.data_dir) / split).glob("*.tfrecord.gz"))
        assert len(files) == 1 and sha(files[0]) == identity["sha256"], split
        raw_hashes[str(files[0])] = identity["sha256"]
    expected_users = provenance["splits"]["testing"]["users"]
    write(out / "inputs.json", {"semantic_ids": str(sid), "sha256": sid_hash,
                               "data_files": raw_hashes, "test_users": expected_users})

    cfg.id = out.parent.name + "/" + out.name
    cfg.paths.root_dir = str(snapshot)
    cfg.paths.work_dir = str(root)
    cfg.paths.output_dir = str(out)
    cfg.paths.log_dir = str(out / "logs")
    cfg.paths.profile_dir = str(out / "profile_output")
    cfg.paths.metadata_dir = str(out / "metadata")
    cfg.trainer.default_root_dir = str(out)
    cfg.callbacks.model_checkpoint.dirpath = str(out / "checkpoints")
    cfg.logger.csv.save_dir = str(out)
    cfg.trainer.deterministic = True
    cfg.callbacks.model_summary = None
    cfg.model._target_ = "decoder_only.GridDecoderOnly"
    decoder_config = OmegaConf.to_container(cfg.model.decoder.config, resolve=True)
    decoder_config.pop("_target_")
    del cfg.model.decoder
    decoder_config["num_layers"] += cfg.model.pop("huggingface_model").config.num_layers
    cfg.model.decoder_config = decoder_config
    cfg.model.dataset_name = "instruments"
    cfg.model.eval_seed = 2026
    cfg.model.top_k_for_generation = 10
    cfg.model.shuffle_embedding_on_test = False
    cfg.model.hierarchies_to_shuffle = 3
    if args.preflight:
        cfg.trainer.max_steps = 2
        cfg.trainer.max_epochs = 1
        cfg.trainer.val_check_interval = 32
        cfg.trainer.limit_train_batches = 32
        cfg.trainer.limit_val_batches = 2
        cfg.trainer.limit_test_batches = 2
    OmegaConf.save(cfg, out / "config.yaml", resolve=True)
    assert cfg.seed == 42 and cfg.model.eval_seed == 2026
    assert not cfg.model.shuffle_embedding_on_test and cfg.ckpt_path is None
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("medium")

    class Progress(Callback):
        mode = None
        last = 0
        users = 0

        def emit(self, trainer, state, **fields):
            event = dict(state=state, step=trainer.global_step, epoch=trainer.current_epoch,
                         mode=self.mode, time=time.time(), **fields)
            write(out / "progress.json", event)
            with (out / "events.jsonl").open("a") as log:
                log.write(json.dumps(event) + "\n")

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            if time.monotonic() - self.last >= 30:
                loss = float(outputs["loss"].detach())
                assert math.isfinite(loss)
                self.emit(trainer, "training", batch=batch_idx, loss=loss,
                          peak_gpu_bytes=torch.cuda.max_memory_allocated())
                self.last = time.monotonic()

        def on_validation_start(self, trainer, module):
            self.emit(trainer, "validating")

        def on_validation_end(self, trainer, module):
            self.emit(trainer, "validated", metrics={k: float(v) for k, v in trainer.callback_metrics.items()})

        def on_test_start(self, trainer, module):
            self.users = 0
            self.emit(trainer, "testing")

        def on_test_batch_end(self, trainer, module, outputs, batch, batch_idx):
            self.users += batch[0].mask.size(0)
            if batch_idx % 200 == 0:
                self.emit(trainer, "testing", users=self.users)

    progress = Progress()
    with pipeline_launcher(cfg) as p:
        p.trainer.callbacks.append(progress)
        write(out / "model.json", dict(class_name=type(p.model).__name__,
              parameters=sum(param.numel() for param in p.model.parameters()),
              encoder=p.model.encoder is not None, decoder_layers=len(p.model.decoder.block),
              attention="causal", valid_prefix_constraint=p.model.should_check_prefix,
              beam=p.model.top_k_for_generation, torch=torch.__version__,
              transformers=transformers.__version__, gpu=torch.cuda.get_device_name()))
        p.trainer.fit(p.model, datamodule=p.datamodule, ckpt_path=None)
        assert p.model.shuffle_calls == 0
        best = Path(p.trainer.checkpoint_callback.best_model_path).resolve()
        assert best.is_relative_to(out) and best.is_file()
        checkpoint_sha = sha(best)
        result = dict(dataset=cfg.model.dataset_name, upstream="Qwen SID", model="GRID decoder-only",
                      seed=42, eval_seed=2026, preflight=args.preflight,
                      checkpoint=str(best), checkpoint_sha256=checkpoint_sha,
                      best_validation_recall5=float(p.trainer.checkpoint_callback.best_model_score),
                      train_steps=p.trainer.global_step, test_metrics={}, completed=False)
        write(out / "stage_result.json", result)

        if args.preflight:
            verify_generation(p.model, p.datamodule, out)

        for mode, count in (("unshuffle", 0), ("shuffle3", 3), ("shuffle4", 4)):
            progress.mode = mode
            L.seed_everything(2026, workers=True)
            p.model.shuffle_embedding_on_test = count > 0
            p.model.hierarchies_to_shuffle = count or 3
            before = p.model.shuffle_calls
            metrics, = p.trainer.test(p.model, datamodule=p.datamodule, ckpt_path=str(best))
            calls = p.model.shuffle_calls - before
            assert bool(calls) == bool(count) and progress.users > 0
            if not args.preflight:
                assert progress.users == expected_users, (mode, progress.users, expected_users)
            assert all(math.isfinite(value) for value in metrics.values())
            assert sha(best) == checkpoint_sha
            row = dict(mode=mode, full_test=not args.preflight, users=progress.users,
                       checkpoint_sha256=checkpoint_sha, shuffle_calls=calls, metrics=metrics)
            write(out / f"test_{mode}.json", row)
            result["test_metrics"][mode] = row
            write(out / "stage_result.json", result)
        assert len({row["users"] for row in result["test_metrics"].values()}) == 1
        result["completed"] = True
        write(out / "stage_result.json", result)
        progress.emit(p.trainer, "completed")


def verify_generation(model, datamodule, out):
    import torch

    model.cuda().eval()
    datamodule.setup("test")
    loader, = datamodule.test_dataloader()
    inputs, labels = next(iter(loader))
    fields = {model.feature_to_model_input_map.get(k, k): v.cuda()
              for k, v in inputs.transformed_sequences.items()}
    attention_mask = inputs.mask.cuda()
    targets = next(iter(labels.labels.values())).reshape(
        attention_mask.size(0), model.num_hierarchies,
    ).cuda()
    kwargs = dict(attention_mask=attention_mask, **fields)
    assert attention_mask.sum(1).unique().numel() > 1
    with torch.inference_mode():
        ids, scores = model.generate(**kwargs)
        uncached_ids, uncached_scores = model.generate(**kwargs, use_cache=False)
        assert torch.equal(ids, uncached_ids)
        torch.testing.assert_close(scores, uncached_scores, rtol=1e-4, atol=1e-6)
        hidden = model(**kwargs, future_ids=targets)
        changed = targets.clone()
        changed[:, 1:3] = (changed[:, 1:3] + 1) % model.num_embeddings_per_hierarchy
        changed_hidden = model(**kwargs, future_ids=changed)
        torch.testing.assert_close(hidden[:, :2], changed_hidden[:, :2])
        for row in range(min(3, attention_mask.size(0))):
            single = {key: value[row:row + 1] for key, value in kwargs.items()}
            single_hidden = model(**single, future_ids=targets[row:row + 1])
            torch.testing.assert_close(hidden[row:row + 1], single_hidden, rtol=1e-4, atol=1e-5)
    write(out / "generation_checks.json", dict(cache_matches_uncached=True,
          target_causality=True, mixed_length_batch_matches_single=True))


if __name__ == "__main__":
    main()
