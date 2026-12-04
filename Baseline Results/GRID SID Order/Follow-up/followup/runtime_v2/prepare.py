"""Freeze known GRID configurations and input identities for this round."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

INSTRUMENTS = {
    "causal": ("grid_token_causal_encoder_20261130", "instruments_formal_v1", "runtime_v1"),
    "decoder": ("grid_decoder_only_20261130_instruments", "formal_v1", "runtime_v1"),
}
TOYS = "sid_order_5seed_v1/toys/shuffle/seed_42"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main(root):
    runtime = Path(__file__).resolve().parent
    frozen = runtime / "reference"
    frozen.mkdir()
    base = root / "experiments"
    toys = base / TOYS
    provenance = read(toys / "input_provenance.json")
    sid = provenance["inputs"]["semantic_ids"]
    assert sid["sha256"] == "c6d516be6b65708137e8eea078736b24f88fd50b45c132ac376947dd71c132ed"
    toys_inputs = dict(semantic_ids=sid["path"], sha256=sid["sha256"], data_files=provenance["data_files"],
                       test_users=read(toys / "sample_manifest.json")["valid_unique_users"])
    assert toys_inputs["test_users"] == 19412
    shutil.copyfile(toys / ".hydra/config.yaml", frozen / "toys.yaml")
    write(frozen / "toys_inputs.json", toys_inputs)
    references = {"toys": {"config": str(toys / ".hydra/config.yaml"),
                           "provenance": str(toys / "input_provenance.json"),
                           "sample_manifest": str(toys / "sample_manifest.json")}}
    for architecture, (experiment, job, version) in INSTRUMENTS.items():
        original = base / experiment
        formal = original / job / "run"
        historical = original / version
        manifest = read(formal / "source_manifest.json")
        folder = frozen / architecture
        folder.mkdir()
        for path, digest in manifest.items():
            assert sha(historical / path) == digest, (architecture, path)
            if path.startswith("source_snapshot/") or path in ("causal_encoder.py", "decoder_only.py", "run.py"):
                source = historical / path
                destination = folder / ("original_run.py" if path == "run.py" else path)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
        config = formal / "config.yaml"
        shutil.copyfile(config, folder / "instruments.yaml")
        shutil.copyfile(formal / "inputs.json", folder / "instruments_inputs.json")
        references[architecture] = {"historical_runtime": str(historical),
                                    "historical_formal": str(formal),
                                    "verified_runtime_entries": len(manifest),
                                    "original_config_sha256": sha(config)}
    write(frozen / "references.json", references)
    files = sorted(p for p in runtime.rglob("*") if p.suffix in (".py",".yaml",".yml",".json"))
    write(runtime / "runtime_manifest.json", {str(p.relative_to(runtime)): sha(p) for p in files})


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
