"""LETTER Beauty teacher forcing and the frozen two-logical-rank stream."""

import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import torch

from lc_rec.a0_beauty.single_gpu_training import build_serial_sampler
from lc_rec.beauty_history_attention.identity import require, sha, tokenizer_identity, verify_assets
from lc_rec.beauty_history_attention.train import VENDOR_HASHES


def pack(legacy, sid_positions, bos=1, eos=2):
    """Split the original response mask without separately tokenizing the answer."""
    ids, mask, labels = (legacy[k] for k in ("input_ids", "attention_mask", "labels"))
    valid, supervised = mask.bool(), labels.ne(-100)
    length = valid.sum(1)
    columns = torch.arange(ids.shape[1])
    source_length = length - 5
    require(bool((source_length > 0).all()), "source missing or target truncated")
    require(torch.equal(valid, columns < length[:, None]), "expected right padding")
    require(torch.equal(supervised, valid & (columns >= source_length[:, None])),
            "expected the frozen four SID tokens and EOS after the source")
    require(torch.equal(ids[supervised], labels[supervised]), "legacy supervision differs from token IDs")
    target = labels[supervised].reshape(-1, 5)
    require(bool(target[:, 4].eq(eos).all()) and all(
        all(token in allowed for token in target[:, i].tolist())
        for i, allowed in enumerate(sid_positions)), "wrong SID token or EOS")
    width = int(source_length.max())
    source_mask = columns[:width] < source_length[:, None]
    source = ids[:, :width].masked_fill(~source_mask, 0)
    require(bool(source[:, 0].eq(bos).all()), "LETTER source BOS missing")
    decoder = torch.cat((torch.full_like(target[:, :1], bos), target[:, :4]), 1)
    return dict(source_ids=source, source_mask=source_mask, decoder_ids=decoder, labels=target)


class Data:
    def __init__(self, config):
        from transformers import LlamaTokenizer

        vendor = Path(config["vendor"])
        for name, expected in VENDOR_HASHES.items():
            require(sha(vendor / name) == expected, f"vendor source drift: {name}")
        sys.path.insert(0, str(vendor))
        from collator import Collator
        from data import SeqRecDataset
        from utils import load_datasets

        recipe = SimpleNamespace(**config["recipe"], data_path=config["data_root"])
        self.asset_identity = verify_assets(recipe.data_path)
        # Native validation uses a sequence of NumPy draws once on construction.
        state = np.random.get_state()
        np.random.seed(recipe.seed)
        try:
            combined, self.valid = load_datasets(recipe)
        finally:
            np.random.set_state(state)
        self.train = combined.datasets[0]
        self.test = SeqRecDataset(recipe, mode="test", sample_num=-1)
        self.test.set_prompt(0)
        self.tokenizer = LlamaTokenizer.from_pretrained(
            config["model"], padding_side="right", model_max_length=recipe.model_max_length,
            local_files_only=True)
        self.tokenizer.pad_token_id = 0
        tokens = self.train.get_new_tokens()
        require(self.tokenizer.add_tokens(tokens) == 965, "unexpected new SID vocabulary")
        self.tokenizer_identity = tokenizer_identity(self.tokenizer, tokens)
        self.sid_ids = {s: self.tokenizer.convert_tokens_to_ids(s) for s in tokens}
        self.index = json.loads((Path(recipe.data_path) / recipe.dataset / "Beauty.index.json").read_bytes())
        self.positions = tuple(sorted({self.sid_ids[sid[i]] for sid in self.index.values()}) for i in range(4))
        # Also verify against actual author generation callback, including outside-catalog combinations.
        callback = self.test.get_prefix_allowed_tokens_fn(self.tokenizer)
        text = torch.tensor(self.tokenizer(self.test[0]["input_ids"])["input_ids"])
        suffix = []
        for allowed in (*self.positions, [2]):
            actual = callback(0, torch.cat((text, text.new_tensor(suffix))))
            require(set(actual) == set(allowed), "author per-position generation constraint differs")
            suffix.append(allowed[0])
        self.legacy = Collator(recipe, self.tokenizer)

    def samples(self, rows, templates):
        samples = []
        for row, template in zip(rows, templates, strict=True):
            source, full = self.train._get_text_data(self.train.inter_data[row], self.train.prompts[template])
            samples.append(dict(input_ids=source, labels=full))
        return samples

    def train_batch(self, rows, templates):
        return pack(self.legacy(self.samples(rows, templates)), self.positions)

    def valid_batches(self, limit):
        for start in range(0, limit, 8):
            rows = [self.valid[i] for i in range(start, min(start + 8, limit))]
            actual = len(rows)
            rows += [self.valid[i] for i in range(8 - actual)]
            yield actual, pack(self.legacy(rows), self.positions)

    def replay(self, epochs, limit=None):
        streams = [random.Random(42), random.Random(42)]
        sampler = build_serial_sampler(self.train)
        for _ in range(epochs):
            rows = list(sampler)
            batches = []
            count = len(rows) // 8 if limit is None else limit
            for n in range(count):
                rank = n % 2
                templates = [streams[rank].randrange(len(self.train.prompts)) for _ in range(8)]
                batches.append((rows[n * 8:(n + 1) * 8], templates))
            yield batches
