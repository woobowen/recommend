"""Collect immutable records for the GRID architecture and suffix experiment publication."""

import hashlib
import json
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path("/home/jcy/GRID_wmh_Qwen_TIGER_20261009")
EXPERIMENTS = ROOT / "experiments"
NEW = EXPERIMENTS / "grid_architecture_second_seed_20261203"
OLD = EXPERIMENTS / "grid_suffix_shuffle_20261202"
OLD_RUNTIME = ROOT / "codex/grid_architecture_delivery_20261203"
TAG = "grid-sid-order-followup-20261204"
MODES = {"unshuffle", "shuffle3", "shuffle4", "keep2_shuffle_suffix"}
SUFFIX = {"keep1_shuffle_suffix", "keep2_shuffle_suffix"}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def check_run(job, modes):
    status = read(job / "status.json")
    stage = read(job / "run/stage_result.json")
    assert status["state"] == "completed" and status["exit_code"] == 0 and stage["completed"]
    assert set(stage["test_metrics"]) == modes
    for mode, test in stage["test_metrics"].items():
        assert test == read(job / f"run/test_{mode}.json")
        assert test["full_test"] and test["checkpoint_sha256"] == stage["checkpoint_sha256"]
        users = {"beauty": 22363, "instruments": 27530, "toys": 19412}[stage["dataset"]]
        assert test["users"] == users
        if mode in SUFFIX:
            permutations = test["permutation_applications"]
            assert len(permutations) == (6 if test["prefix_length"] == 1 else 2)
            assert permutations["1234"] > 0 and all(permutations.values())
    return stage


def eligible(path):
    return (path.is_file() and "__pycache__" not in path.parts and
            path.suffix in {".py", ".json", ".jsonl", ".yaml", ".yml", ".log", ".csv"})


def main():
    archive = Path(sys.argv[1]).resolve()
    assets = []
    hash_cache = {}
    identities = {}
    for group in sorted(NEW.glob("*-seed*")):
        formal = group / "formal_v1"
        stage = check_run(formal, MODES)
        suffix = check_run(group / "keep1_formal_v1", {"keep1_shuffle_suffix"})
        assert stage["checkpoint_sha256"] == suffix["checkpoint_sha256"]
        weight = Path(stage["checkpoint"])
        assert sha(weight) == stage["checkpoint_sha256"]
        name = group.name + "-step" + weight.stem.split("step=")[-1] + ".ckpt"
        assets.append(dict(run=group.name, original_path=str(weight), name=name,
                           bytes=weight.stat().st_size, sha256=stage["checkpoint_sha256"],
                           url=f"https://github.com/woobowen/recommend/releases/download/{TAG}/{name}"))
        payload = read(formal / "run/inputs.json")
        expected = {ROOT / p: v for p, v in payload["data_files"].items()}
        expected[Path(payload["semantic_ids"])] = payload["sha256"]
        for path, digest in expected.items():
            if path not in hash_cache:
                hash_cache[path] = sha(path)
            assert hash_cache[path] == digest
        prior_stage = group / "keep1_formal_v1/run/source_manifest.json"
        assert read(prior_stage)["historical_config_sha256"] == sha(formal / "run/config.yaml")
        identities[group.name] = len(expected)
    for group in sorted(OLD.iterdir()):
        stage = check_run(group / "formal_v1", SUFFIX)
        assert sha(Path(stage["checkpoint"])) == stage["checkpoint_sha256"]
        manifest = read(group / "formal_v1/run/source_manifest.json")
        snapshot = Path(manifest["historical_runtime"])
        assert all(sha(snapshot / p) == h for p, h in manifest["historical_files"].items())
    for runtime in sorted(NEW.glob("runtime_v*")):
        manifest = read(runtime / "runtime_manifest.json")
        assert all(sha(runtime / name) == digest for name, digest in manifest.items())
    for parent in (OLD, NEW):
        for manifest_file in parent.glob("*/*/run/source_manifest.json"):
            manifest = read(manifest_file)
            if "evaluation_files" in manifest:
                status = read(manifest_file.parents[1] / "status.json")
                runtime = Path(status["argv"][2]).parent
                assert all(sha(runtime / p) == h for p, h in manifest["evaluation_files"].items())
    metadata = archive.parent
    write(metadata / "assets.json", assets)
    write(metadata / "export_receipt.json", dict(
        time_beijing=datetime.now().astimezone().isoformat(), new_tests=20, historical_suffix_tests=8,
        checked_new_input_files_by_run=identities, unique_new_input_files=len(hash_cache),
        checkpoint_files_rehashed=8, scope="CPU validation of saved full tests, checkpoint and source bytes",
    ))
    with (metadata / "environment.txt").open("w") as stream:
        subprocess.run([str(ROOT / "environments/grid/bin/python"), "-m", "pip", "freeze"],
                       stdout=stream, check=True)
    with tarfile.open(archive, "x:gz") as bundle:
        for directory, target in ((NEW, "followup"), (OLD, "prior_suffix"),
                                  (OLD_RUNTIME / "eval_runtime_v1", "prior_suffix/runtime_v1"),
                                  (OLD_RUNTIME / "eval_runtime_v2", "prior_suffix/runtime_v2")):
            for path in sorted(directory.rglob("*")):
                if eligible(path):
                    bundle.add(path, arcname=f"{target}/{path.relative_to(directory)}", recursive=False)
        for name in ("assets.json", "export_receipt.json", "environment.txt"):
            bundle.add(metadata / name, arcname=name)
    print(f"{archive} | new tests 20, prior suffix tests 8", flush=True)


if __name__ == "__main__":
    main()
