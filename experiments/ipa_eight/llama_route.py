"""LETTER A0 IPA rollout and validation on the published Experiment E route."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from statistics import median_low

import torch

from experiments.experiment_e import llama_route as native

from .objective import beam_step


class Route(native.Route):
    def _preflight_inputs(self):
        super()._preflight_inputs()
        lengths = [self.history_length(row) for row in self._rows]
        checks = []
        for length in sorted({min(lengths), median_low(lengths), max(lengths)}):
            row = self._rows[lengths.index(length)]
            other_target = next(
                sample.target_sid for sample in self._rows if sample.target_sid != row.target_sid
            )
            prompt = self._prompt(row)
            if prompt != self._prompt(replace(row, target_sid=other_target)):
                raise RuntimeError("LETTER actor prompt depends on the gold target")
            prompt_ids = self.tokenizer.encode(prompt)
            gold = self.collate([self._gold_row(row)])
            suffix = [*self.target(row), self.tokenizer.eos_token_id]
            if (gold.input_ids[0].tolist() != prompt_ids + suffix
                    or gold.labels[0].tolist() != [-100] * len(prompt_ids) + suffix
                    or not bool(gold.attention_mask.all())):
                raise RuntimeError("LETTER prompt, padding or supervised response boundary differs")
            checks.append({"history_items": length, "prompt_tokens": len(prompt_ids),
                           "gold_labels": suffix, "gold_target_substitution_preserves_prompt": True})
        self.identity["ipa_input_checks"] = checks

    @torch.no_grad()
    def beam(self, row, group):
        """Search the same normalized four positional supports as sampling."""
        hidden, past = self._prefill(row)
        logits = self._logits(hidden, 0)
        prefixes = self.supports[0].new_empty((1, 0))
        paths = logits.new_empty((1, 0))
        states = {(): past}
        for position, support in enumerate(self.supports):
            if position:
                logits, states = self._next_actions(
                    [tuple(prefix) for prefix in prefixes.tolist()], states, position
                )
            prefixes, paths = beam_step(prefixes, paths, logits.log_softmax(-1), support, group)
        return prefixes, paths


def evaluate_checkpoint(config, state, split, conditions, limit, output, *, measurement=None):
    """Check native V2 paired validation against its frozen E prompt identities."""
    if split not in {"valid", "validation"} or type(limit) is not int or limit < 1:
        raise ValueError("LLaMA IPA evaluation requires a bounded validation split")
    frozen = Path(native.__file__).with_name("validation-llama.json")
    raw = frozen.read_bytes()
    axis = json.loads(raw)
    if axis["route"] != "llama" or axis["split"] != "validation" or limit > len(axis["rows"]):
        raise ValueError("LLaMA IPA validation axis identity or size differs")
    indexes = [i * axis["available_users"] // limit for i in range(limit)]
    available = {row["row_idx"]: row for row in axis["rows"]}
    if any(index not in available for index in indexes):
        raise ValueError("Bounded validation is not an evenly spaced subset of the frozen axis")
    expected = [available[index] for index in indexes]
    config = dict(config, validation_axis=expected)
    timing = {} if measurement is None else {"measurement": measurement}
    metrics = native.evaluate_checkpoint(config, state, split, conditions, limit, output, **timing)
    root = Path(output)
    for condition in conditions:
        with (root / condition / "predictions.jsonl").open() as stream:
            recorded = [json.loads(line) for line in stream]
        for frozen_row, record in zip(expected, recorded, strict=True):
            original = frozen_row["input_token_ids"]
            restored = list(record["input_token_ids"])
            for group in record["shuffle"]["groups"]:
                for position, token in zip(group["positions"], group["original_ids"], strict=True):
                    restored[position] = token
            observed = {key: record[key] for key in frozen_row if key != "input_token_ids"}
            if ({**observed, "input_token_ids": restored} != frozen_row
                    or record["attention_mask"] != [1] * len(original)):
                raise RuntimeError(f"{condition} native prediction drift from frozen validation row {frozen_row['row_idx']}")
    with (root / "ipa_validation_axis.json").open("x") as stream:
        json.dump({"upstream_axis_sha256": hashlib.sha256(raw).hexdigest(),
                   "row_indices": indexes, "history_lengths": [len(r["history_item_ids"]) for r in expected],
                   "conditions_verified": list(conditions)}, stream, indent=2)
        stream.write("\n")
    return metrics
