"""Evaluate two suffix permutations with a finished GRID model and its original test pipeline."""

import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time

from export_records import RUNS, sha


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def permutations_for(prefix):
    return tuple(tuple(range(prefix)) + order
                 for order in itertools.permutations(range(prefix, 4)))


def model_for(original):
    import torch

    class SuffixShuffle(original):
        def select_suffix(self, prefix):
            self.prefix = prefix
            self.orders = permutations_for(prefix)
            self._permutation_cache.clear()
            self.order_counts = Counter()

        def permutation(self, uid, num_items, count):
            assert count == 4 - self.prefix and self.num_hierarchies == 4
            key = (uid, num_items)
            if key not in self._permutation_cache:
                rows = []
                for pos in range(num_items):
                    token = f"{self.eval_seed}|{self.dataset_name}|{uid}|{pos}|keep{self.prefix}_shuffle_suffix"
                    number = int.from_bytes(hashlib.sha256(token.encode()).digest(), "big")
                    rows.append(self.orders[number % len(self.orders)])
                self._permutation_cache[key] = torch.tensor(rows, dtype=torch.long)
            return self._permutation_cache[key]

        def _shuffle_hierarchical_embeddings(self, id_embeddings, attention_mask, num_hierarchies=4,
                                             hierarchies_to_shuffle=3):
            shuffled = super()._shuffle_hierarchical_embeddings(
                id_embeddings, attention_mask, num_hierarchies, hierarchies_to_shuffle,
            )
            orders = self.protocol_last_permutation
            valid = attention_mask.detach().cpu().reshape(*orders.shape).any(-1)
            selected = orders[valid]
            assert (orders[..., :self.prefix] == torch.arange(self.prefix)).all()
            assert (orders[~valid] == torch.arange(4)).all()
            assert (selected.sort(dim=-1).values == torch.arange(4)).all()
            # Encode each valid tuple in base 4, aggregating batch counts on the CPU.
            codes = (selected * torch.tensor([64, 16, 4, 1])).sum(-1)
            for order in self.orders:
                code = sum(value * 4 ** (3 - i) for i, value in enumerate(order))
                self.order_counts[order] += int((codes == code).sum())
            return shuffled

    return SuffixShuffle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--run-key", choices=RUNS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--original-three", action="store_true",
                        help="Re-evaluate the published unshuffle, shuffle3 and shuffle4 modes")
    parser.add_argument("--archived-formal", type=Path)
    parser.add_argument("--archived-runtime", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    root, out = args.project.resolve(), args.output.resolve()
    folder, prefix, version, _ = RUNS[args.run_key]
    original = root / "experiments" / folder
    formal = original / (prefix + "formal_v1") / "run"
    runtime = original / version
    if args.archived_formal:
        formal = args.archived_formal.resolve()
        runtime = args.archived_runtime.resolve()
    snapshot = runtime / "source_snapshot"
    out.mkdir(parents=True, exist_ok=False)
    os.environ.update(CUDA_VISIBLE_DEVICES=args.gpu, OMP_NUM_THREADS="4",
                      TF_CPP_MIN_LOG_LEVEL="3", TF_NUM_INTRAOP_THREADS="2",
                      TF_NUM_INTEROP_THREADS="2", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                      PROJECT_ROOT=str(root))
    for key in ("METADATA_DIR", "LOCAL_RANK", "RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        os.environ.pop(key, None)
    sys.path[:0] = [str(snapshot), str(runtime)]
    os.chdir(root)

    stage = read(formal / "stage_result.json")
    inputs = read(formal / "inputs.json")
    baseline = stage["test_metrics"]["unshuffle"]
    expected_users = baseline["users"]
    assert baseline["full_test"] and inputs.get("test_users", expected_users) == expected_users
    manifest = read(formal / "source_manifest.json")
    assert stage["completed"] and not stage["preflight"]
    checkpoint = args.checkpoint.resolve() if args.checkpoint else Path(stage["checkpoint"])
    assert sha(checkpoint) == stage["checkpoint_sha256"]
    for relative, digest in manifest.items():
        assert sha(runtime / relative) == digest, relative
    def project_path(path):
        path = Path(path)
        if path.is_absolute():
            from export_records import ROOT
            path = path.relative_to(ROOT)
        return root / path

    assert sha(project_path(inputs["semantic_ids"])) == inputs["sha256"]
    for filename, digest in inputs["data_files"].items():
        assert sha(project_path(filename)) == digest, filename
    write(out / "inputs.json", inputs)
    write(out / "source_manifest.json", {
        "historical_runtime": str(runtime), "historical_files": manifest,
        "historical_config_sha256": sha(formal / "config.yaml"),
        "evaluation_files": {p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
    })

    import lightning as L
    from hydra.utils import get_class
    from lightning.pytorch.callbacks import Callback
    from omegaconf import OmegaConf
    import torch
    import src.utils.custom_hydra_resolvers
    from src.utils.launcher_utils import pipeline_launcher

    if args.archived_formal:
        from export_records import ROOT
        cfg = OmegaConf.create((formal / "config.yaml").read_text().replace(str(ROOT), str(root)))
    else:
        cfg = OmegaConf.load(formal / "config.yaml")
    assert cfg.model.eval_seed == 2026 and cfg.seed == 42
    historical_target = cfg.model._target_
    if not args.original_three:
        globals()["SuffixShuffle"] = model_for(get_class(historical_target))
        cfg.model._target_ = "__main__.SuffixShuffle"
    cfg.train = False
    cfg.ckpt_path = str(checkpoint)
    cfg.id = args.run_key + "/" + out.parent.name
    cfg.paths.root_dir = str(snapshot)
    for key, path in {"output_dir": out, "log_dir": out / "logs",
                      "profile_dir": out / "profile_output", "metadata_dir": out / "metadata"}.items():
        cfg.paths[key] = str(path)
    cfg.trainer.default_root_dir = str(out)
    cfg.callbacks.model_checkpoint.dirpath = str(out / "checkpoints")
    cfg.logger.csv.save_dir = str(out)
    if args.smoke:
        cfg.trainer.limit_test_batches = 2
    OmegaConf.save(cfg, out / "config.yaml", resolve=True)
    torch.use_deterministic_algorithms(cfg.trainer.deterministic)
    torch.set_float32_matmul_precision("medium")

    class Progress(Callback):
        def emit(self, state):
            event = dict(state=state, mode=self.mode, batches=self.batches,
                         users=self.users, full_test_users=expected_users, time=time.time())
            write(out / "progress.json", event)
            with (out / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event) + "\n")

        def on_test_start(self, trainer, pl_module):
            self.users = self.batches = 0
            self.emit("testing")

        def on_test_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            self.users += batch[0].mask.size(0)
            self.batches += 1
            if batch_idx % 100 == 0:
                self.emit("testing")

    progress = Progress()
    result = dict(run_key=args.run_key, dataset=stage["dataset"], model=stage["model"],
                  historical_model_target=historical_target, original_stage=str(formal / "stage_result.json"),
                  checkpoint=str(checkpoint), checkpoint_sha256=stage["checkpoint_sha256"],
                  eval_seed=2026, smoke=args.smoke, test_metrics={}, completed=False)
    write(out / "stage_result.json", result)
    with pipeline_launcher(cfg) as p:
        p.trainer.callbacks.append(progress)
        conditions = (
            (("unshuffle", 0), ("shuffle3", 3), ("shuffle4", 4)) if args.original_three
            else (("keep1_shuffle_suffix", 3), ("keep2_shuffle_suffix", 2))
        )
        for mode, count in conditions:
            progress.mode = mode
            L.seed_everything(cfg.model.eval_seed, workers=True)
            if not args.original_three:
                p.model.select_suffix(4 - count)
            p.model.shuffle_embedding_on_test = count > 0
            p.model.hierarchies_to_shuffle = count or 3
            before = p.model.shuffle_calls
            metrics, = p.trainer.test(p.model, datamodule=p.datamodule, ckpt_path=str(checkpoint))
            calls = p.model.shuffle_calls - before
            assert calls == (2 * progress.batches if count else 0)
            assert progress.users > 0 and (args.smoke or progress.users == expected_users)
            assert all(math.isfinite(value) for value in metrics.values())
            assert sha(checkpoint) == stage["checkpoint_sha256"]
            row = dict(mode=mode, full_test=not args.smoke, users=progress.users,
                       batches=progress.batches, shuffle_calls=calls,
                       checkpoint_sha256=stage["checkpoint_sha256"], metrics=metrics)
            if not args.original_three:
                assert all(p.model.order_counts[order] > 0 for order in p.model.orders)
                row.update(prefix_length=4 - count, permutation_applications={
                    "".join(str(i + 1) for i in order): n
                    for order, n in p.model.order_counts.items()
                })
            write(out / f"test_{mode}.json", row)
            result["test_metrics"][mode] = row
            write(out / "stage_result.json", result)
            progress.emit("mode_completed")
    result["completed"] = True
    write(out / "stage_result.json", result)
    progress.emit("completed")


if __name__ == "__main__":
    main()
