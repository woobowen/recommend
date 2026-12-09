"""Export all author LETTER Instruments item-to-four-token bindings using A0's tokenizer."""

from collections import Counter
import json
import os
from pathlib import Path

from transformers import LlamaTokenizer

from experiments.experiment_e import llama_route as native
from experiments.experiment_e.llama_native import formal_evaluate


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Use CUDA_VISIBLE_DEVICES='' for the read-only CPU catalog export")
    source = Path(native.__file__).with_name("llama_assets.json")
    assets = json.loads(source.read_text())
    indices, catalog, users, data_identity = formal_evaluate.catalog_and_users(assets["data_root"])
    adapter = Path(assets["adapter"])
    tokenizer = LlamaTokenizer.from_pretrained(adapter, local_files_only=True)
    original = LlamaTokenizer.from_pretrained(assets["base_model"], local_files_only=True)
    symbols = sorted({symbol for sid in indices.values() for symbol in sid})
    original.add_tokens(symbols)
    if len(tokenizer) != 32918 or tokenizer.get_vocab() != original.get_vocab():
        raise RuntimeError("A0 tokenizer is not the fixed base plus sorted author SID tokens")
    token_ids = {symbol: tokenizer.convert_tokens_to_ids(symbol) for symbol in symbols}
    if any(tokenizer.encode(symbol, add_special_tokens=False) != [token_id]
           for symbol, token_id in token_ids.items()):
        raise RuntimeError("An author SID symbol lost its atomic token mapping")
    items = [[item_id, sid, [token_ids[symbol] for symbol in sid]] for item_id, sid in indices.items()]
    supports = [sorted({item[2][pos] for item in items}) for pos in range(4)]
    counts = Counter(tuple(item[2]) for item in items)
    if (tuple(map(len, supports)) != native.SID_SIZES or len(counts) != len(catalog)
            or sorted(counts.values()) != sorted(map(len, catalog.values()))):
        raise RuntimeError("Catalog positional support or full SID collision structure differs")
    package = {
        "unit": "llama-letter-instruments-a0-42",
        "author_repository": "HonghuiBao2000/LETTER",
        "author_revision": "8d0154e28de37dbb6e24871c508ad8ddb1921cda",
        "author_data_dir": "data/Instruments/",
        "vendored_project_revision": assets["baseline_source"],
        "vendored_data_dir": "lc_rec/letter/vendor/LETTER/data/Instruments/",
        "actual_input_readback": data_identity,
        "tokenizer": {"checkpoint_step": assets["baseline_step"], "base_revision": assets["base_model_revision"],
                      "adapter_model_sha256": assets["adapter_model_sha256"], "vocab_size": len(tokenizer),
                      "file_sha256": {name: formal_evaluate.sha(adapter / name) for name in
                                      ("tokenizer.model", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json")}},
        "counts": {"items": len(items), "test_users": len(users), "distinct_full_sid": len(counts),
                   "colliding_full_sid_groups": sum(n > 1 for n in counts.values())},
        "positional_token_id_supports": supports,
        "items_columns": ["item_id", "four_sid_symbols", "four_sid_token_ids"],
        "items_order": "unmodified author index JSON insertion order",
        "items": items,
    }
    print(json.dumps(package, ensure_ascii=False, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
