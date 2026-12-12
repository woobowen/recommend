"""Export the three frozen GRID item-to-SID catalogs losslessly on CPU."""
import hashlib
import json
from pathlib import Path
import sys

import torch

release = Path("/data/bwwu/ipa-eight-20261209/releases/e73fd021ef48fcf033692c18a43312c65c304713")
torch.set_num_threads(1)
result = {}
for name in ("beauty", "toys", "instruments"):
    axis = json.loads((release / "experiments/ipa_eight/formal_grid_axes" / f"{name}.json").read_bytes())
    source = Path(axis["sid"])
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if sha != axis["sid_sha256"]:
        raise ValueError(f"Wrong SID payload for {name}")
    tensor = torch.load(source, map_location="cpu", weights_only=True)
    if tensor.ndim != 2 or tensor.shape[0] != 4:
        raise ValueError(f"Unexpected SID tensor shape for {name}: {tensor.shape}")
    result[name] = {"path": str(source), "sha256": sha, "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype), "catalog": tensor.T.tolist()}
json.dump(result, sys.stdout, separators=(",", ":"))
