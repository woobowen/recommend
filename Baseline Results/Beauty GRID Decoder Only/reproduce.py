"""Relocate the frozen Beauty experiment and run the selected stage."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
OLD_ROOT = "/home/jcy/GRID_wmh_Qwen_TIGER_20261009"


def relocate(config, project, output):
    historical = OLD_ROOT + "/experiments/grid_decoder_only_20261128/formal_v1/run"
    return config.replace(historical, str(output)).replace(OLD_ROOT, str(project))


def evaluate(project, output, gpu):
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu, PROJECT_ROOT=str(project),
                      CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="4")
    sys.path[:0] = [str(HERE / "runtime_v3"), str(HERE / "runtime_v3/source_snapshot")]
    os.chdir(project)
    import lightning as L
    from omegaconf import OmegaConf
    import torch
    from run import sha, write
    from src.utils.launcher_utils import pipeline_launcher

    original = HERE / "formal_v1/run"
    result = json.loads((original / "stage_result.json").read_text())
    weight = original / "checkpoints" / Path(result["checkpoint"]).name
    assert sha(weight) == result["checkpoint_sha256"]
    inputs = json.loads((original / "inputs.json").read_text())
    assert sha(project / Path(inputs["semantic_ids"]).relative_to(OLD_ROOT)) == inputs["sha256"]
    for path, digest in inputs["data_files"].items():
        if "/testing/" in path:
            assert sha(project / path) == digest, path
    output.mkdir()
    cfg = OmegaConf.create(relocate((original / "config.yaml").read_text(), project, output))
    OmegaConf.save(cfg, output / "config.yaml")
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("medium")
    with pipeline_launcher(cfg) as pipeline:
        for mode, count in (("unshuffle", 0), ("shuffle3", 3), ("shuffle4", 4)):
            L.seed_everything(2026, workers=True)
            pipeline.model.shuffle_embedding_on_test = count > 0
            pipeline.model.hierarchies_to_shuffle = count or 3
            metrics, = pipeline.trainer.test(pipeline.model, datamodule=pipeline.datamodule,
                                             ckpt_path=str(weight))
            write(output / f"test_{mode}.json", {"metrics": metrics,
                  "checkpoint_sha256": result["checkpoint_sha256"], "mode": mode})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("preflight", "fit", "eval"))
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--checked-preflight", type=Path)
    args = parser.parse_args()
    project, output = args.project.resolve(strict=True), args.output.resolve()
    if output.exists():
        parser.error("--output must be a new directory")
    if args.stage == "eval":
        evaluate(project, output, args.gpu)
        return
    if args.stage == "fit" and args.checked_preflight is None:
        parser.error("fit requires --checked-preflight")
    # Preserve the historical runtime and relocate only the baseline template.
    runtime = output.with_name(output.name + "_runtime")
    shutil.copytree(HERE / "runtime_v3", runtime, ignore=shutil.ignore_patterns("__pycache__"))
    template = runtime / "baseline.yaml"
    template.write_text(template.read_text().replace(OLD_ROOT, str(project)), encoding="utf-8")
    command = [sys.executable, "-u", str(runtime / "run.py"), "--project", str(project),
               "--gpu", args.gpu, "--output", str(output)]
    if args.stage == "preflight":
        command.append("--preflight")
    else:
        command.extend(("--checked-preflight", str(args.checked_preflight.resolve())))
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
