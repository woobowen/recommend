"""Read-only CPU check of the frozen LETTER Instruments A0 data and collator."""

import argparse
import inspect
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np
import torch
import transformers
from transformers import LlamaTokenizer

from llama_native import formal_evaluate as strict

HERE = Path(__file__).resolve().parent


def cpu_check(assets_path, frozen_path):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Use CUDA_VISIBLE_DEVICES='' for the CPU-only data check")
    from types import SimpleNamespace

    assets = json.loads(assets_path.read_text())
    data_root = Path(assets["data_root"])
    base = Path(assets["base_model"])
    adapter = Path(assets["adapter"])
    indices, catalog, users, data_identity = strict.catalog_and_users(data_root)
    if strict.sha(adapter / "adapter_model.bin") != assets["adapter_model_sha256"]:
        raise RuntimeError("A0 best adapter SHA-256 differs")
    tok = LlamaTokenizer.from_pretrained(adapter, model_max_length=2048, padding_side="right", local_files_only=True)
    tok.pad_token_id = 0
    base_tok = LlamaTokenizer.from_pretrained(base, local_files_only=True)
    symbols = {part for sid in indices.values() for part in sid}
    base_tok.add_tokens(sorted(symbols))
    if len(tok) != 32918 or tok.get_vocab() != base_tok.get_vocab():
        raise RuntimeError("A0 tokenizer and newly bound SID orders differ")
    if any(tok.encode(symbol, add_special_tokens=False) != [tok.convert_tokens_to_ids(symbol)] for symbol in symbols):
        raise RuntimeError("A0 SID vocabulary is not token-atomic")

    sys.path.insert(0, str(frozen_path / "letter"))
    # The frozen collator imports these classes without using them. Suppress
    # their CUDA-dependent DeepSpeed imports only during this CPU-only import.
    unused = ("LlamaForCausalLM", "T5ForConditionalGeneration")
    for name in unused:
        setattr(transformers, name, None)
    try:
        from collator import Collator
        from data import SeqRecDataset
    finally:
        for name in unused:
            delattr(transformers, name)
    if any(name in inspect.getsource(Collator) for name in unused):
        raise RuntimeError("Frozen Collator started using an omitted CPU-only import")

    args = SimpleNamespace(dataset="Instruments", data_path=str(data_root), max_his_len=20,
                           his_sep=", ", index_file=".index.json", add_prefix=False,
                           sample_valid=True, valid_prompt_id=0, only_train_response=True)
    np.random.seed(42)
    train = SeqRecDataset(args, "train")
    valid = SeqRecDataset(args, "valid", prompt_sample_num=2)
    test = SeqRecDataset(args, "test", prompt_id=0, sample_num=-1)
    if (len(train), len(valid), len(test)) != (131837, 49544, 24772):
        raise RuntimeError("Fixed native training, validation, or test coverage differs")
    if list(test.inters) != [row["user_id"] for row in users]:
        raise RuntimeError("A0 evaluation canonical user axis differs")
    allowed = test.get_prefix_allowed_tokens_fn(tok)
    sizes = [len(test.allowed_tokens[i]) for i in range(5)]
    if sizes != [150, 256, 256, 256, 1]:
        raise RuntimeError(f"A0 native SID/EOS support differs: {sizes}")

    collate = Collator(args, tok)
    chosen = [train.inter_data[0], next(row for row in train.inter_data if row["inters"].count(", ") == 19)]
    examples = []
    for row in chosen:
        for template in train.prompts:
            if "{item" in template["instruction"] or template["response"] != "{item}":
                raise RuntimeError("Native candidate prompt boundary differs")
            observation, target_text = train._get_text_data(row, template)
            encoded = collate([{"input_ids": observation, "labels": target_text}])
            prompt = tok.encode(observation)
            suffix = tok.encode(row["item"], add_special_tokens=False) + [tok.eos_token_id]
            if (encoded.input_ids[0].tolist() != prompt + suffix or prompt[0] != tok.bos_token_id
                    or encoded.labels[0].tolist() != [-100] * len(prompt) + suffix
                    or not encoded.attention_mask.all()):
                raise RuntimeError("Original collator does not give four SID labels and one EOS following masked prompt")
            for j, token in enumerate(suffix):
                if token not in allowed(0, torch.tensor(prompt + suffix[:j], dtype=torch.long)):
                    raise RuntimeError("Original A0 native evaluator does not permit its canonical SID target")
        examples.append({"history_length": row["inters"].count(", ") + 1, "templates_checked": len(train.prompts)})
    with (base / "model-00001-of-00002.safetensors").open("rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    metadata = {name: strict.sha(adapter / name) for name in
                ("adapter_model.bin", "adapter_config.json", "added_tokens.json", "tokenizer.model")}
    return {"status": "PASS_CPU_DATA_AND_COLLATOR", "data_identity": data_identity,
            "counts": {"train": len(train), "validation": len(valid), "test": len(test),
                       "catalog_items": len(indices), "unique_catalog_sids": len(catalog), "added_sid_tokens": len(symbols)},
            "native_allowed_sid_and_eos_sizes": sizes, "prompt_examples": examples,
            "first_shard_header_dtypes": sorted({v["dtype"] for v in header.values() if "dtype" in v}),
            "adapter_sha256": metadata}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=HERE / "llama_assets.json")
    parser.add_argument("--frozen", type=Path, default=HERE / "llama_native")
    opts = parser.parse_args()
    print(json.dumps(cpu_check(opts.assets, opts.frozen), indent=2, allow_nan=False))
