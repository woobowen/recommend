"""Train GRID with token-causal encoder attention and evaluate three history orders."""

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
    parser.add_argument("--dataset", choices=("beauty", "instruments"), required=True)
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
    from hydra.utils import instantiate
    from lightning.pytorch.callbacks import Callback
    from omegaconf import OmegaConf
    import torch
    import transformers
    import src.utils.custom_hydra_resolvers
    from src.utils.launcher_utils import pipeline_launcher

    files = sorted(p for p in snapshot.rglob("*") if p.suffix in {".py", ".yaml", ".yml"})
    dataset = args.dataset
    files += [runtime / name for name in ("causal_encoder.py", "run.py", "launch.py",
                                         f"{dataset}.yaml", f"{dataset}_inputs.json")]
    manifest = {str(p.relative_to(runtime)): sha(p) for p in files}
    write(out / "source_manifest.json", manifest)
    if not args.preflight:
        checked = args.checked_preflight
        assert checked and json.loads((checked / "stage_result.json").read_text())["completed"]
        assert all(json.loads((checked / "attention_checks.json").read_text()).values())
        assert json.loads((checked / "source_manifest.json").read_text()) == manifest

    provenance = json.loads((runtime / f"{dataset}_inputs.json").read_text())
    cfg = OmegaConf.load(runtime / f"{dataset}.yaml")
    sid = Path(cfg.semantic_id_path)
    sid_hash = sha(sid)
    data = Path(cfg.data_dir)
    data_files = sorted(path for path in data.rglob("*.tfrecord.gz") if path.is_file())
    raw_hashes = {path.relative_to(root).as_posix(): sha(path) for path in data_files}
    if dataset == "beauty":
        assert sid == Path(provenance["inputs"]["semantic_ids"]["path"])
        assert sid_hash == provenance["inputs"]["semantic_ids"]["sha256"]
        assert raw_hashes == provenance["data_files"]
        expected_users = 22363
    else:
        assert sid == Path(provenance["sid_path"]) and sid_hash == provenance["sid_sha256"]
        assert raw_hashes == {
            (data / split / "part-00000.tfrecord.gz").relative_to(root).as_posix(): identity["sha256"]
            for split, identity in provenance["splits"].items()
        }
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
    cfg.callbacks.model_summary = None
    cfg.model._target_ = "causal_encoder.TokenCausalEncoder"
    cfg.model.dataset_name = dataset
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
    torch.use_deterministic_algorithms(cfg.trainer.deterministic)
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

    def evaluate(p, model, checkpoint, result, directory, reload_checkpoint=True):
        checkpoint_sha = sha(checkpoint)
        for mode, count in (("unshuffle", 0), ("shuffle3", 3), ("shuffle4", 4)):
            progress.mode = f"{result['encoder_attention']}/{mode}"
            L.seed_everything(2026, workers=True)
            model.shuffle_embedding_on_test = count > 0
            model.hierarchies_to_shuffle = count or 3
            before = model.shuffle_calls
            metrics, = p.trainer.test(
                model, datamodule=p.datamodule, ckpt_path=str(checkpoint) if reload_checkpoint else None,
            )
            calls = model.shuffle_calls - before
            assert bool(calls) == bool(count) and progress.users > 0
            if not args.preflight:
                assert progress.users == expected_users, (mode, progress.users, expected_users)
            assert all(math.isfinite(value) for value in metrics.values())
            assert sha(checkpoint) == checkpoint_sha
            row = dict(mode=mode, full_test=not args.preflight, users=progress.users,
                       checkpoint_sha256=checkpoint_sha, shuffle_calls=calls, metrics=metrics)
            write(directory / f"test_{mode}.json", row)
            result["test_metrics"][mode] = row
            write(directory / "stage_result.json", result)
        assert len({row["users"] for row in result["test_metrics"].values()}) == 1
        result["completed"] = True
        write(directory / "stage_result.json", result)

    with pipeline_launcher(cfg) as p:
        p.trainer.callbacks.append(progress)
        write(out / "model.json", dict(class_name=type(p.model).__name__,
              parameters=sum(param.numel() for param in p.model.parameters()),
              encoder_layers=len(p.model.encoder.encoder.encoder.block),
              decoder_layers=len(p.model.decoder.decoder.block),
              encoder_attention="token_causal", valid_prefix_constraint=p.model.should_check_prefix,
              beam=p.model.top_k_for_generation, torch=torch.__version__,
              transformers=transformers.__version__, gpu=torch.cuda.get_device_name()))
        L.seed_everything(cfg.seed, workers=True)
        p.trainer.fit(p.model, datamodule=p.datamodule, ckpt_path=None)
        assert p.model.shuffle_calls == 0
        best = Path(p.trainer.checkpoint_callback.best_model_path).resolve()
        assert best.is_relative_to(out) and best.is_file()
        result = dict(dataset=dataset, upstream="Qwen SID", model="GRID encoder-decoder",
                      encoder_attention="token_causal", seed=42, eval_seed=2026,
                      preflight=args.preflight, checkpoint=str(best), checkpoint_sha256=sha(best),
                      best_validation_recall5=float(p.trainer.checkpoint_callback.best_model_score),
                      train_steps=p.trainer.global_step, test_metrics={}, completed=False)
        write(out / "stage_result.json", result)

        if args.preflight:
            verify_attention(p.model, p.datamodule, out)
        evaluate(p, p.model, best, result, out)

        if dataset == "instruments":
            directory = out / "bidirectional_control"
            directory.mkdir()
            original = data.parent / "formal"
            historical = json.loads((original / "stage_result.json").read_text())
            checkpoint = Path(historical["checkpoint"])
            checkpoint_hash = sha(checkpoint)
            assert checkpoint_hash == "1464233a0787734a76fb1cd756c5ac3faac2c1c285d1baeda7f356aab4b85d37"
            control_cfg = cfg.copy()
            control_cfg.model._target_ = "codex.plan_v1_1.protocol.ShuffleModel"
            OmegaConf.save(control_cfg, directory / "config.yaml", resolve=True)
            control_model = instantiate(control_cfg.model)
            assert set(control_model.state_dict()) == set(p.model.state_dict())
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)
            control_model.load_state_dict(state["state_dict"], strict=True)
            control = dict(dataset=dataset, upstream="Qwen SID", model="GRID encoder-decoder",
                           encoder_attention="bidirectional", seed=42, eval_seed=2026,
                           preflight=args.preflight, checkpoint=str(checkpoint),
                           checkpoint_sha256=checkpoint_hash, trained_in_this_job=False,
                           test_metrics={}, completed=False)
            evaluate(p, control_model, checkpoint, control, directory, reload_checkpoint=False)
            if not args.preflight:
                replay = control["test_metrics"]["unshuffle"]["metrics"]
                reference = historical["test_metrics"][0]
                assert all(math.isclose(replay[key], value, rel_tol=2e-6, abs_tol=1e-7)
                           for key, value in reference.items()), (replay, reference)
            result["bidirectional_control"] = control
            write(out / "stage_result.json", result)
        progress.emit(p.trainer, "completed")


def verify_attention(model, datamodule, out):
    import torch

    model.cuda().eval()
    datamodule.setup("test")
    loader, = datamodule.test_dataloader()
    inputs, _ = next(iter(loader))
    fields = {model.feature_to_model_input_map.get(k, k): v.cuda()
              for k, v in inputs.transformed_sequences.items()}
    attention_mask = inputs.mask.cuda()
    kwargs = dict(attention_mask=attention_mask, **fields)
    with torch.inference_mode():
        hidden, padding, encoder_attn = model.encoder_forward_pass(**kwargs, output_attentions=True)
        assert padding.ndim == 2 and padding.shape == hidden.shape[:2]
        assert (~padding.bool()).any()
        valid = padding[:, None, :, None].bool()
        blocked = valid & ((~padding[:, None, None, :].bool()) |
                           torch.ones(padding.size(1), padding.size(1), device=padding.device,
                                      dtype=torch.bool).triu(1))
        for layer in encoder_attn:
            assert torch.count_nonzero(layer.masked_select(blocked)) == 0
            assert (layer[:, :, 1, 0] > 0).all()
        changed = fields["input_ids"].clone()
        changed[:, 1] = (changed[:, 1] + 1) % model.num_embeddings_per_hierarchy
        changed_hidden, _ = model.encoder_forward_pass(**dict(kwargs, input_ids=changed))
        torch.testing.assert_close(hidden[:, 0], changed_hidden[:, 0])
        _, _, cross_attn = model.decoder_forward_pass(
            encoder_output=hidden, attention_mask_for_encoder=padding, output_attentions=True,
        )
        keys = padding[:, None, None, :].bool()
        for layer in cross_attn:
            assert (layer.masked_select(keys) > 0).all()
            assert torch.count_nonzero(layer.masked_select(~keys)) == 0
    write(out / "attention_checks.json", dict(all_encoder_layers_block_future=True,
          same_item_future_sid_intervention=True, decoder_cross_attention_keeps_all_valid_keys=True))


if __name__ == "__main__":
    main()
