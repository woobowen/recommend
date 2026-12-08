import hashlib
import json
import os
import stat
from pathlib import Path

jobs = Path("/home/bwwu/grid-audits/sid-extensions-p0/jobs")
fixed_job = jobs / "grid-letter-instruments-normal-20261124-formal-r0/output/run"
refit_job = jobs / "grid-letter-rerun-20261125-formal-r0/output/run"
suffix = "codex/letter_official_downstream_20261116/inputs/instruments"
fixed = Path("/data/bwwu/grid-letter-instruments-normal-20261124/assets") / suffix
refit = refit_job / "bound" / suffix
llama = Path("/data/bwwu/lc-rec/assets/llama-7b/4782ad278652c7c71b72204d462d6d01eaaf7549")
a0 = Path("/data/bwwu/lc-rec/a0-normal-20261111/formal_seed42/training/best_adapter")
b = Path("/data/bwwu/lc-rec/instruments-history-attention-20261201/formal-b-letter-instruments-20261201")
vendor = Path("/home/bwwu/lc-rec/letter-a0-normal-det-20261112/releases/4c6a83d9ba42dc2fe737792759e410ef1874da76/lc_rec/letter/vendor/LETTER/data/Instruments")
targets = {
    "grid_5200_checkpoint": fixed_job / "checkpoints/checkpoint_epoch=000_step=005200.ckpt",
    "grid_5700_checkpoint": refit_job / "training/checkpoints/checkpoint_epoch=000_step=005700.ckpt",
    "grid_5700_quantizer": refit_job / "upstream/quantizer_train/checkpoints/checkpoint_000_000030.ckpt",
    "grid_5700_asin_aligned_sid": refit_job / "upstream/item_sids.jsonl",
    "grid_5700_binding": refit_job / "bound/binding.json",
}
for label, root in (("grid_5200", fixed), ("grid_5700", refit)):
    targets[label + "_sid"] = root / "semantic_ids.pt"
    if label == "grid_5700":
        targets[label + "_catalog"] = root / "catalog.json"
    for split in ("training", "evaluation", "testing"):
        targets[label + "_" + split] = root / "data" / split / "part-00000.tfrecord.gz"
for basename in ("config.json", "model-00001-of-00002.safetensors",
                 "model-00002-of-00002.safetensors", "model.safetensors.index.json", "tokenizer.model"):
    targets["llama_base/" + basename] = llama / basename
for label, root in (("llama_a0", a0), ("llama_b", b / "training-r1/best_adapter")):
    for basename in ("adapter_model.bin", "adapter_config.json", "added_tokens.json",
                     "tokenizer.model", "special_tokens_map.json", "tokenizer_config.json"):
        targets[label + "/" + basename] = root / basename
for name in ("index", "inter", "item"):
    targets["letter_vendor/" + name] = vendor / ("Instruments." + name + ".json")
for condition in ("normal", "shuffle2", "shuffle3a", "shuffle3b", "shuffle4"):
    targets["llama_b_predictions/" + condition] = b / "generation/final" / condition / "predictions.rank0.jsonl"

receipt = {}
for label, target in targets.items():
    try:
        info = target.stat()
        result = {"path": str(target), "bytes": info.st_size, "mode": stat.filemode(info.st_mode),
                  "regular": stat.S_ISREG(info.st_mode), "readable": os.access(target, os.R_OK)}
        if result["regular"] and result["readable"] and info.st_size <= 8_000_000:
            result["sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    except OSError as err:
        result = {"path": str(target), "error": type(err).__name__, "errno": err.errno}
    receipt[label] = result

print(json.dumps({"probe_scope": "one existing SSH identity, fixed paths only; small-file SHA-256", "files": receipt},
                 indent=2, ensure_ascii=False))
