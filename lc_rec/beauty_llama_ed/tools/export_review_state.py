"""Retain all new module tensors and bind them to the strictly reloaded state."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def digest(block):
    return hashlib.sha256(memoryview(block.contiguous().view(torch.uint8).numpy())).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("train", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    record = json.loads((args.train / "complete.json").read_bytes())
    checkpoint = args.train / record["selected_file"]
    identity = hashlib.sha256()
    with checkpoint.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            identity.update(block)
    file_hash = identity.hexdigest()
    if file_hash != record["selected_sha256"] or record["scope"] != "preflight":
        raise ValueError("selected preflight file identity")
    payload = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if payload["selection"] != record["best"] or payload["binding"] != record["binding"]:
        raise ValueError("selected validation or source binding")
    new_state = {name: p for name, p in payload["trainable"].items()
                 if name.startswith("cross.") or ".lora_" in name}
    group = set(payload["trainable"]) - set(new_state)
    if len(new_state) != 468 or group != {"backbone.model.embed_tokens.weight", "backbone.lm_head.weight"}:
        raise ValueError("unexpected retained parameter groups")
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "selected-cross-and-lora.pt").open("xb") as stream:
        torch.save(new_state, stream)
    manifest = dict(selected_path=str(checkpoint), selected_sha256=file_hash, selected_bytes=checkpoint.stat().st_size,
                    selection=payload["selection"], binding=payload["binding"],
                    tensors={name: dict(shape=list(p.shape), dtype=str(p.dtype), sha256=digest(p),
                                        in_review_extract=name in new_state)
                             for name, p in payload["trainable"].items()})
    with (args.output / "selected-tensors.json").open("x") as stream:
        json.dump(manifest, stream, allow_nan=False, indent=2)


if __name__ == "__main__":
    main()
