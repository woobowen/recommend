"""Export CPU-only evidence of the exact Beauty data axis and saved states."""
import hashlib
import json
import os
from itertools import islice
from pathlib import Path
import random
import sys

assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
release = Path("/data/bwwu/experiment-e-prep/releases/7fee441bcebc86be64caefa5a2699420b30611c7")
job = Path("/home/bwwu/grid-audits/sid-extensions-p0/jobs/e-formal-20261208-01/output/grid")
sys.path.insert(0, str(release / "experiments"))
import torch
from experiment_e.grid_route import (
    buffer_shuffle, interaction_rows, native_windows, validation_rows, validation_manifest,
)

torch.set_num_threads(1)
effective = json.loads((job / "train/effective.json").read_bytes())
identity = json.loads((job / "train/identity.json").read_bytes())
assets = effective["assets"]

def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def export(kind, value):
    print(json.dumps({"kind": kind, "value": value}, separators=(",", ":")), flush=False)

sid_sha = digest(assets["sid"])
assert sid_sha == identity["assets"]["semantic_ids"]["sha256"]
sid = torch.load(assets["sid"], map_location="cpu", weights_only=True)
catalog = sid.T.tolist()
export("catalog", {"sha256": sid_sha, "item_to_sid": catalog})
root = Path(assets["data"])
all_hashes = identity["assets"]["verified_files"]
for rel, expected in all_hashes.items():
    assert digest(root / rel) == expected, rel
export("data_sources", all_hashes)
frozen_val = validation_manifest(validation_rows(root, sid, 512), sid)
assert frozen_val == effective["validation_axis"]
export("validation", frozen_val)
for uid, sequence in interaction_rows(root, len(catalog), "test"):
    export("test", [uid, list(sequence[-30:-1]), sequence[-1]])
rows = buffer_shuffle(interaction_rows(root, len(catalog), "train"), 128, random.Random(42))
window_generator = torch.Generator().manual_seed(42)
schedule = identity["schedule"]
need = set(schedule)
seen = 0
while batch := list(islice(rows, 16)):
    if len(batch) != 16:
        break
    for row in native_windows(batch, window_generator):
        if seen in need:
            export("train", [seen, row.uid, list(row.history), row.item])
        seen += 1
assert seen == identity["train_rows"]
assert torch.randperm(seen, generator=torch.Generator().manual_seed(42))[:len(schedule)].tolist() == schedule

b0_path = assets["checkpoint"]
assert digest(b0_path) == identity["assets"]["checkpoint"]["sha256"]
b0 = torch.load(b0_path, map_location="cpu", weights_only=False)
assert b0["global_step"] == 6500
for relative, expected_step in (("best-000200.pt", 200), ("last.pt", 600)):
    path = job / "train" / relative
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    assert ckpt["step"] == expected_step and ckpt["config"] == effective
    assert ckpt["identity"] == identity["assets"]
    assert set(ckpt["parameters"]) == set(identity["trainable"])
    changed = 0
    for name, tensor in ckpt["parameters"].items():
        assert tensor.dtype == torch.float32 and torch.isfinite(tensor).all()
        assert list(tensor.shape) == identity["trainable"][name]["shape"]
        changed += int(not torch.equal(tensor, b0["state_dict"][name]))
    steps = {float(s["step"].item()) for s in ckpt["optimizer"]["state"].values()}
    assert steps == {expected_step}
    export("checkpoint", {"path": str(path), "sha256": digest(path), "step": expected_step,
        "trainable_tensors": len(ckpt["parameters"]), "changed_tensors_from_B0": changed,
        "optimizer_step_set": sorted(steps), "optimizer_tensor_states": len(ckpt["optimizer"]["state"]),
        "b0_sha256": identity["assets"]["checkpoint"]["sha256"],
        "best": ckpt["best"]})
