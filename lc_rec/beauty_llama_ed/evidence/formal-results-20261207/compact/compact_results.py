"""Pack and read the finished ED candidates and all four official metric matrices."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from audit_statistics import METRICS, load_user_tables
from capture_predictions import (
    ACTIVE, BEAMS, FROZEN_AXIS, FROZEN_DATA, MODES, USERS, compact, draw,
    expanded_row, file_identity, hashed, prefill_shapes, read, require, source_for,
    vocabulary,
)


SID_PLACEHOLDER = 65535


def line_json(value):
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode()


def byte_planes(values):
    native = np.ascontiguousarray(values)
    by_byte = native.view(np.uint8).reshape(*native.shape, native.dtype.itemsize)
    return np.ascontiguousarray(np.moveaxis(by_byte, -1, 0))


def restore_planes(planes, dtype):
    return np.ascontiguousarray(np.moveaxis(planes, 0, -1)).view(dtype)[..., 0]


def offset_words(scores):
    words = np.ascontiguousarray(scores, dtype="<f4").view("<u4")
    return np.diff(words, axis=-1, prepend=np.zeros_like(words[..., :1]))


def restore_scores(planes):
    differences = restore_planes(planes, "<u4")
    return np.cumsum(differences, axis=-1, dtype="<u4").view("<f4")


def save_arrays(root, **arrays):
    for key, value in arrays.items():
        np.save(root / f"{key}.npy", value, allow_pickle=False)


def packed_catalog(data):
    index_path = data / "Beauty.index.json"
    require(file_identity(index_path)["sha256"] == FROZEN_DATA[index_path.name], "Beauty catalog identity")
    return read(index_path)


def canonical_ids(axis, label):
    numbers = np.array([int(value) for value in axis], dtype=np.int64)
    require(numbers.min() >= 0 and numbers.max() <= 65535 and
            [str(value) for value in numbers] == list(axis), label, "uint16 ID round trip")
    return numbers.astype("<u2")


def build(original, data):
    """Read only the verified original archive extraction and write a fresh projection."""
    capture = original / "metrics/capture"
    official = capture / "official"
    receipts = read(capture / "capture-receipt.json")
    candidates_file = capture / "candidates.jsonl.gz"
    require(file_identity(candidates_file) == receipts["candidate_projection"], "source candidates")
    matrices, axes, _, _ = load_user_tables(original / "comparison", official / "arrays.npz", None)
    require(tuple(matrices.shape) == (4, 5, USERS, len(METRICS)), "comparison matrix")
    with np.load(official / "arrays.npz", allow_pickle=False) as source:
        ranks = source["first_target_rank"]
    require(ranks.max() <= BEAMS and ranks.min() >= 0, "original first rank")
    axis = np.column_stack([canonical_ids(axes[key], key) for key in ("user_id", "target_item_id")])
    beams = np.empty((USERS, len(MODES), BEAMS, 4), dtype="<u2")
    scores = np.empty(beams.shape[:-1], dtype="<f4")
    seconds = np.empty(beams.shape[:2], dtype="<f8")
    history, history_sizes, template_ids = [], [], []
    templates = {}
    by_token, _, _ = vocabulary(packed_catalog(capture / "frozen"))
    score_count = 0
    with gzip.open(candidates_file, "rt") as stream, (capture / "frozen/visible-history.csv").open(newline="") as hist:
        for i, (line, entry) in enumerate(zip(stream, csv.DictReader(hist), strict=True)):
            row, user, item, sid, normal, conditions = json.loads(line)
            require(row == i and ((user, item, sid) == tuple(axes[k][i] for k in
                    ("user_id", "target_item_id", "target_sid"))) and
                    (entry["user_id"], entry["target_item_id"]) == (user, item), i, "source axis")
            history_ids = canonical_ids(json.loads(entry["visible_item_ids"]), "history item")
            require(len(normal) <= 255 and len(history_ids) <= 20 and min(normal) >= 0 and max(normal) < SID_PLACEHOLDER,
                    i, "context storage width")
            prompt = tuple(SID_PLACEHOLDER if token in by_token else token for token in normal)
            require(prompt.count(SID_PLACEHOLDER) == 4 * len(history_ids), i, "prompt placeholder count")
            template_ids.append(templates.setdefault(prompt, len(templates)))
            history.extend(history_ids)
            history_sizes.append(len(history_ids))
            for j, (permutations, candidate, order, duration, overrides) in enumerate(conditions):
                require(len(candidate) == BEAMS and order == list(range(BEAMS)) and not overrides,
                        i, j, "rank and decoded text representation")
                original_scores = np.array([entry[-1] for entry in candidate], dtype="<f8")
                narrow = original_scores.astype("<f4")
                require(np.isfinite(original_scores).all() and
                        np.array_equal(original_scores.view("<u8"), narrow.astype("<f8").view("<u8")) and
                        np.all(narrow[:-1] >= narrow[1:]), i, j, "exact float32 and stable rank")
                beam_tokens = np.array([entry[:4] for entry in candidate], dtype=np.int64)
                require(beam_tokens.shape == (BEAMS, 4) and beam_tokens.min() >= 32000 and
                        beam_tokens.max() < 33000, i, j, "candidate token width")
                expected = [draw(len(ACTIVE[j]), i, x) for x in range(len(history_ids))] if j else []
                require(permutations == expected, i, j, "deterministic V2 permutations")
                beams[i, j] = beam_tokens
                scores[i, j] = narrow
                seconds[i, j] = duration
                score_count += len(original_scores)
    require(len(template_ids) == USERS and len(templates) <= 256 and
            score_count == USERS * len(MODES) * BEAMS, "source coverage")
    dictionary, codes = np.unique(beams.reshape(-1, 4), axis=0, return_inverse=True)
    require(len(dictionary) <= 65536, "SID dictionary capacity")
    words = np.ascontiguousarray(matrices, dtype="<f8").view("<u8")
    metric_dictionary, metric_codes = np.unique(words, return_inverse=True)
    require(len(metric_dictionary) <= 256, "metric dictionary capacity")
    data.mkdir(parents=True, exist_ok=False)
    (data / "Beauty.index.json").write_bytes((capture / "frozen/Beauty.index.json").read_bytes())
    save_arrays(
        data,
        axis=axis,
        history_length=np.asarray(history_sizes, dtype="u1"),
        history_items=np.asarray(history, dtype="<u2"),
        context_template_id=np.asarray(template_ids, dtype="u1"),
        context_template_length=np.asarray([len(prompt) for prompt in templates], dtype="u1"),
        context_templates=np.asarray([token for prompt in templates for token in prompt], dtype="<u2"),
        candidate_dictionary=dictionary,
        candidate_codes=codes.reshape(scores.shape).astype("<u2"),
        score_planes=byte_planes(offset_words(scores)),
        timing_planes=byte_planes(seconds),
        metric_dictionary=metric_dictionary.view("<f8"),
        metric_codes=metric_codes.reshape(matrices.shape).astype("u1"),
        ed_first_rank=ranks.astype("u1"),
    )
    out = Projection(data)
    require(np.array_equal(out.metrics.view("<u8"), words) and np.array_equal(out.ed_first_rank, ranks)
            and np.array_equal(out.scores.view("<u4"), scores.view("<u4")), "stored bit patterns")
    return {"packed_candidate_scores": score_count, "distinct_candidate_token_tuples": len(dictionary),
            "distinct_prompt_templates": len(templates),
            "user_metric_bit_patterns": len(metric_dictionary)}


class Projection:
    """Decode by row index without pickle, external data or an installed model."""

    def __init__(self, data):
        def load(name):
            return np.load(data / f"{name}.npy", allow_pickle=False)

        self.index = packed_catalog(data)
        self.by_token, self.by_symbol, self.allowed = vocabulary(self.index)
        self.axis = load("axis")
        self.template_id = load("context_template_id")
        template_lengths = load("context_template_length")
        self.history_lengths = load("history_length")
        self.templates = load("context_templates")
        self.history = load("history_items")
        self.template_edge = np.r_[0, np.cumsum(template_lengths, dtype=np.int64)]
        self.history_edge = np.r_[0, np.cumsum(self.history_lengths, dtype=np.int64)]
        self.dictionary = load("candidate_dictionary")
        self.codes = load("candidate_codes")
        self.scores = restore_scores(load("score_planes"))
        self.seconds = restore_planes(load("timing_planes"), "<f8")
        self.metrics = load("metric_dictionary")[load("metric_codes")]
        self.ed_first_rank = load("ed_first_rank")
        require(self.axis.shape == (USERS, 2) and len(self.template_id) == len(self.history_lengths) == USERS and
                self.template_id.max() < len(template_lengths) and self.template_edge[-1] == len(self.templates) and
                self.history_edge[-1] == len(self.history) and
                self.codes.shape == self.scores.shape == (USERS, len(MODES), BEAMS) and
                self.seconds.shape == (USERS, len(MODES)) and self.codes.max() < len(self.dictionary) and
                self.metrics.shape == (4, 5, USERS, len(METRICS)) and
                self.ed_first_rank.shape == (len(MODES), USERS), "compact array axes")
        users = [str(value) for value in self.axis[:, 0]]
        require(len(set(users)) == USERS and hashed(users) == FROZEN_AXIS, "fixed user axis")
        require(np.isfinite(self.scores).all() and self.scores.max() <= 0 and
                np.all(self.scores[..., :-1] >= self.scores[..., 1:]) and
                np.isfinite(self.seconds).all() and self.seconds.min() >= 0, "score, rank and time domain")
        for j, allowed in enumerate(self.allowed):
            require(set(self.dictionary[:, j].tolist()) <= allowed, "candidate positional vocabulary", j)

    def row(self, i):
        user, item = map(str, self.axis[i])
        target = "".join(self.index[item])
        history = [str(value) for value in self.history[self.history_edge[i]:self.history_edge[i + 1]]]
        template_id = self.template_id[i]
        normal = self.templates[self.template_edge[template_id]:self.template_edge[template_id + 1]].tolist()
        slots = [index for index, token in enumerate(normal) if token == SID_PLACEHOLDER]
        history_tokens = [self.by_symbol[symbol] for item_id in history for symbol in self.index[item_id]]
        require(len(slots) == 4 * len(history), i, "visible item order")
        for position, token in zip(slots, history_tokens, strict=True):
            normal[position] = token
        original = hashed(normal)
        mask, _ = prefill_shapes(len(normal))
        replay = dict(row_idx=i, user_id=user, target=target, visible_history_length=len(history),
                      encoded_length=len(normal), original_sha256=original, attention_mask_sha256=mask,
                      conditions={})
        result = [i, user, item, target, normal, []]
        tokens = self.dictionary[self.codes[i]]
        for j, mode in enumerate(MODES):
            permutations = [draw(len(ACTIVE[j]), i, offset) for offset in range(len(history))] if j else []
            if j:
                source = source_for(normal, slots, j, permutations)
                replay["conditions"][mode] = dict(input_sha256=hashed(source),
                                                   input_changed=normal != source, permutation_ids=permutations)
            candidates = [entry + [score] for entry, score in zip(tokens[j].tolist(), self.scores[i, j].tolist(),
                                                                 strict=True)]
            result[-1].append([permutations, candidates, list(range(BEAMS)), float(self.seconds[i, j]), {}])
        return result, replay, slots

    def raw_row(self, projected, condition, slots):
        """Restore the formal JSON key insertion order used by prediction_store."""
        row = expanded_row(projected, condition, slots, self.by_token)
        fields = ("row_idx", "original_sha256", "attention_mask_sha256", "cpu_manifest_sha256",
                  "history_group_count", "history_sid_mask_sha256")
        if condition:
            fields += ("protocol", "identity_policy", "mode", "seed", "active_positions", "permutation_ids",
                       "input_changed", "shuffled_sha256")
        else:
            fields += ("mode", "input_changed", "shuffled_sha256", "permutation_ids")
        fields += ("actual_prefill",)
        row["shuffle"] = {key: row["shuffle"][key] for key in fields}
        return row


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    pack = actions.add_parser("pack", help="Build a new projection from the verified full archive extraction")
    pack.add_argument("original", type=Path)
    pack.add_argument("data", type=Path)
    show = actions.add_parser("show", help="Read a formal candidate row or its 16 metrics")
    show.add_argument("--data", type=Path, default=root / "data")
    show.add_argument("--row", type=int, required=True)
    show.add_argument("--condition", choices=MODES, default="normal")
    show.add_argument("--metric-row", action="store_true")
    args = parser.parse_args()
    if args.action == "pack":
        print(json.dumps(build(args.original, args.data), indent=2))
    else:
        require(0 <= args.row < USERS, "row index")
        stored = Projection(args.data)
        mode = MODES.index(args.condition)
        row, _, slots = stored.row(args.row)
        output = stored.raw_row(row, mode, slots)
        if args.metric_row:
            output = dict(row_idx=args.row, user_id=row[1], target_item_id=row[2], target_sid=row[3],
                          condition=args.condition, first_target_rank=int(stored.ed_first_rank[mode, args.row]),
                          metrics=dict(zip(METRICS, stored.metrics[1, mode, args.row].tolist(), strict=True)))
        print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
