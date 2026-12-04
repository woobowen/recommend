"""Fit one GRID architecture in original order and run the four paired test modes."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

from prepare import read, sha, write

MODES = ("unshuffle", "shuffle3", "shuffle4", "keep2_shuffle_suffix")


def keep_two_model(original):
    import torch

    class KeepTwo(original):
        shuffle_mode = "unshuffle"

        def permutation(self, uid, num_items, count):
            if self.shuffle_mode != "keep2_shuffle_suffix":
                return super().permutation(uid, num_items, count)
            assert count == 2 and self.num_hierarchies == 4
            key = (uid, num_items, self.shuffle_mode)
            if key not in self._permutation_cache:
                rows = []
                for position in range(num_items):
                    token = f"{self.eval_seed}|{self.dataset_name}|{uid}|{position}|keep2_shuffle_suffix"
                    swap = hashlib.sha256(token.encode()).digest()[-1] % 2
                    rows.append([0, 1, 2 + swap, 3 - swap])
                self._permutation_cache[key] = torch.tensor(rows, dtype=torch.long)
            return self._permutation_cache[key]

        def _shuffle_hierarchical_embeddings(self, id_embeddings, attention_mask, num_hierarchies=4,
                                             hierarchies_to_shuffle=3):
            result = super()._shuffle_hierarchical_embeddings(
                id_embeddings, attention_mask, num_hierarchies, hierarchies_to_shuffle,
            )
            if self.shuffle_mode == "keep2_shuffle_suffix":
                orders = self.protocol_last_permutation
                valid = attention_mask.detach().cpu().reshape(orders.shape).any(-1)
                identity = torch.arange(4)
                assert (orders[..., :2] == identity[:2]).all()
                assert (orders[~valid] == identity).all()
                selected = orders[valid]
                assert (selected.sort(dim=-1).values == identity).all()
                self.order_counts.update({"1234": int((selected[:, 2] == 2).sum()),
                                          "1243": int((selected[:, 2] == 3).sum())})
            return result

    return KeepTwo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--dataset", choices=("instruments", "toys"), required=True)
    parser.add_argument("--architecture", choices=("causal", "decoder"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--output", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--checked-preflight", type=Path)
    args = parser.parse_args()
    root, out = args.project.resolve(), args.output.resolve()
    runtime = Path(__file__).resolve().parent
    ref = runtime / "reference"
    original = ref / args.architecture
    snapshot = original / "source_snapshot"
    out.mkdir(parents=True, exist_ok=False)
    os.environ.update(
        CUDA_VISIBLE_DEVICES=args.gpu, PROJECT_ROOT=str(root),
        OMP_NUM_THREADS="4", TF_CPP_MIN_LOG_LEVEL="3", TF_NUM_INTRAOP_THREADS="2",
        TF_NUM_INTEROP_THREADS="2", CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    for key in ("METADATA_DIR", "LOCAL_RANK", "RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        os.environ.pop(key, None)
    sys.path[:0] = [str(snapshot), str(original)]
    os.chdir(root)

    manifest = read(runtime / "runtime_manifest.json")
    for path, digest in manifest.items():
        assert sha(runtime / path) == digest, path
    write(out / "source_manifest.json", manifest)
    identity = dict(dataset=args.dataset, architecture=args.architecture, seed=args.seed, eval_seed=2026)
    if not args.preflight:
        checked = args.checked_preflight.resolve()
        smoke = read(checked / "stage_result.json")
        assert smoke["completed"] and smoke["preflight"] and set(smoke["test_metrics"]) == set(MODES)
        assert all(smoke[key] == val for key, val in identity.items())
        assert read(checked / "source_manifest.json") == manifest
        checks_file = "attention_checks.json" if args.architecture == "causal" else "generation_checks.json"
        assert all(read(checked / checks_file).values())

    import lightning as L
    from hydra.utils import get_class
    from lightning.pytorch.callbacks import Callback
    from omegaconf import OmegaConf
    import torch
    import transformers
    import src.utils.custom_hydra_resolvers
    from src.utils.launcher_utils import pipeline_launcher
    if args.architecture == "causal":
        from original_run import verify_attention as verify_model
    else:
        from original_run import verify_generation as verify_model

    input_root = ref if args.dataset == "toys" else original
    inputs = read(input_root / f"{args.dataset}_inputs.json")
    cfg = OmegaConf.load(input_root / f"{args.dataset}.yaml")
    assert str(cfg.semantic_id_path) == inputs["semantic_ids"]
    assert sha(Path(inputs["semantic_ids"])) == inputs["sha256"]
    data_dir = Path(cfg.data_dir).resolve()
    expected_files = {root / path: digest for path, digest in inputs["data_files"].items()}
    actual_files = set(data_dir.rglob("*.tfrecord.gz"))
    assert actual_files == set(expected_files), (
        sorted(actual_files - expected_files.keys()), sorted(expected_files.keys() - actual_files),
    )
    for path, digest in expected_files.items():
        assert sha(path) == digest, path
    write(out / "inputs.json", inputs)
    expected_users = inputs["test_users"]

    if args.dataset == "toys":
        if args.architecture == "causal":
            cfg.model._target_ = "causal_encoder.TokenCausalEncoder"
        else:
            cfg.model._target_ = "decoder_only.GridDecoderOnly"
            decoder_config = OmegaConf.to_container(cfg.model.decoder.config, resolve=True)
            decoder_config.pop("_target_")
            del cfg.model.decoder
            decoder_config["num_layers"] += cfg.model.pop("huggingface_model").config.num_layers
            cfg.model.decoder_config = decoder_config
            # The decoder-only protocol hard-disables attention export internally.
            for field in ("save_attentions_on_test", "save_attentions_on_predict"):
                assert cfg.model.pop(field, False) is False
        cfg.callbacks.model_summary = None
    historical_target = cfg.model._target_
    assert cfg.model.dataset_name == args.dataset and cfg.model.eval_seed == identity["eval_seed"]
    assert cfg.num_hierarchies == 4 and cfg.model.top_k_for_generation == 10
    assert not cfg.model.shuffle_embedding_on_test and cfg.ckpt_path is None and cfg.train and cfg.test

    cfg.seed = args.seed
    cfg.id = f"{out.parent.parent.name}/{out.parent.name}"
    for key, path in {"root_dir": snapshot, "work_dir": root, "output_dir": out,
                      "log_dir": out / "logs", "profile_dir": out / "profile_output",
                      "metadata_dir": out / "metadata"}.items():
        cfg.paths[key] = str(path)
    cfg.trainer.default_root_dir = str(out)
    cfg.callbacks.model_checkpoint.dirpath = str(out / "checkpoints")
    cfg.logger.csv.save_dir = str(out)
    if args.preflight:
        cfg.trainer.max_steps = 2
        cfg.trainer.max_epochs = 1
        cfg.trainer.val_check_interval = 32
        cfg.trainer.limit_train_batches = 32
        cfg.trainer.limit_val_batches = 2
        cfg.trainer.limit_test_batches = 2
    OmegaConf.save(cfg, out / "config.yaml", resolve=True)
    write(out / "evaluation_protocol.json", dict(identity, modes=MODES, suffix_orders=["1234", "1243"],
                                               suffix_hash="seed|dataset|uid|position|keep2_shuffle_suffix",
                                               shuffle_only_during_test=True))
    torch.use_deterministic_algorithms(cfg.trainer.deterministic)
    torch.set_float32_matmul_precision("medium")

    class Progress(Callback):
        mode = None
        users = batches = 0
        last = -math.inf

        def emit(self, trainer, state, **fields):
            event = dict(state=state, step=trainer.global_step, epoch=trainer.current_epoch,
                         mode=self.mode, time=time.time(), **fields)
            write(out / "progress.json", event)
            with (out / "events.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(event) + "\n")

        def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
            if time.monotonic() - self.last >= 30:
                loss = float(outputs["loss"].detach())
                assert math.isfinite(loss)
                self.emit(trainer, "training", batch=batch_idx,
                          batches_per_epoch=trainer.num_training_batches, loss=loss,
                          peak_gpu_bytes=torch.cuda.max_memory_allocated())
                self.last = time.monotonic()

        def on_validation_start(self, trainer, module):
            self.emit(trainer, "validating")

        def on_validation_end(self, trainer, module):
            self.emit(trainer, "validated", metrics={k: float(v) for k, v in trainer.callback_metrics.items()})

        def on_test_start(self, trainer, module):
            self.users = self.batches = 0
            self.emit(trainer, "testing", users=0, expected_users=expected_users)

        def on_test_batch_end(self, trainer, module, outputs, batch, batch_idx):
            self.users += batch[0].mask.size(0)
            self.batches += 1
            if batch_idx % 100 == 0:
                self.emit(trainer, "testing", users=self.users, expected_users=expected_users)

    progress = Progress()
    with pipeline_launcher(cfg) as pipeline:
        pipeline.trainer.callbacks.append(progress)
        model = pipeline.model
        class_definition = get_class(historical_target)
        assert type(model) is class_definition
        encoder_layers = len(model.encoder.encoder.encoder.block) if args.architecture == "causal" else 0
        decoder_layers = len(model.decoder.decoder.block) if encoder_layers else len(model.decoder.block)
        assert (encoder_layers, decoder_layers) == ((4, 4) if args.architecture == "causal" else (0, 8))
        write(out / "model.json", dict(class_name=type(model).__name__,
              parameters=sum(param.numel() for param in model.parameters()),
              encoder_layers=encoder_layers, decoder_layers=decoder_layers,
              valid_prefix_constraint=model.should_check_prefix, beam=model.top_k_for_generation,
              deterministic=cfg.trainer.deterministic, torch=torch.__version__,
              transformers=transformers.__version__, gpu=torch.cuda.get_device_name()))
        pipeline.trainer.fit(model, datamodule=pipeline.datamodule, ckpt_path=None)
        assert model.shuffle_calls == 0
        best = Path(pipeline.trainer.checkpoint_callback.best_model_path).resolve()
        assert best.is_relative_to(out) and best.is_file()
        checkpoint_sha = sha(best)
        result = dict(identity, upstream="Qwen SID", model=historical_target, preflight=args.preflight,
                      checkpoint=str(best), checkpoint_sha256=checkpoint_sha,
                      best_validation_recall5=float(pipeline.trainer.checkpoint_callback.best_model_score),
                      train_steps=pipeline.trainer.global_step, test_metrics={}, completed=False)
        write(out / "stage_result.json", result)

        if args.preflight:
            verify_model(model, pipeline.datamodule, out)

        # The original model stays in place for fit and all three historical test modes.
        for mode, count in zip(MODES, (0, 3, 4, 2)):
            progress.mode = mode
            L.seed_everything(cfg.model.eval_seed, workers=True)
            if mode == MODES[-1]:
                model.__class__ = keep_two_model(class_definition)
                model.shuffle_mode = mode
                model.order_counts = Counter()
            model._permutation_cache.clear()
            model.shuffle_embedding_on_test = count > 0
            model.hierarchies_to_shuffle = count or 3
            before = model.shuffle_calls
            metrics, = pipeline.trainer.test(model, datamodule=pipeline.datamodule, ckpt_path=str(best))
            calls = model.shuffle_calls - before
            assert calls == (2 * progress.batches if count else 0)
            assert progress.users > 0 and (args.preflight or progress.users == expected_users)
            assert all(math.isfinite(v) for v in metrics.values()) and sha(best) == checkpoint_sha
            row = dict(mode=mode, full_test=not args.preflight, users=progress.users,
                       batches=progress.batches, shuffle_calls=calls, checkpoint_sha256=checkpoint_sha,
                       metrics=metrics)
            if mode == MODES[-1]:
                assert set(model.order_counts) == {"1234", "1243"} and all(model.order_counts.values())
                row.update(prefix_length=2, permutation_applications=dict(model.order_counts))
            write(out / f"test_{mode}.json", row)
            result["test_metrics"][mode] = row
            write(out / "stage_result.json", result)
            progress.emit(pipeline.trainer, "mode_completed", users=progress.users, expected_users=expected_users)
        assert len({r["users"] for r in result["test_metrics"].values()}) == 1
        result["completed"] = True
        write(out / "stage_result.json", result)
        progress.emit(pipeline.trainer, "completed", users=progress.users, expected_users=expected_users)


if __name__ == "__main__":
    main()
