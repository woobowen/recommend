"""CPU-only projection of pre-existing Beauty candidates for exact paired scoring."""
import argparse
import json
from hashlib import sha256
import math
from pathlib import Path
import sys
import zipfile

import numpy as np

CONDITIONS = ("normal", "shuffle2", "shuffle3a", "shuffle3b", "shuffle4")
USERS = 22363
BEAMS = 20
AXIS_HASH = "7430079e2b917dfa5e4bb8ead2702fb6c622fb48ffb684dd2889780f9480af7f"
INDEX_HASH = "be3fb890e59b5443824cdebc560ef349191b97f20d3aecad4727de2d6b212c82"
INTER_HASH = "8809584b8b78fa6561771c88911ed65bd716fc9926fca1e581e6a1ab578ccfd5"
A_NORMAL_HASHES = (
    "90acbd6bc0bb11c9173332035b43fc4bf40391128ff5a6dab0069486b5c80519",
    "74c8e582e8d142731e71371fc508e1549a9fbd61f34f162f1ae69ad9af0c3bf4",
)
OLD_COMPARE = "/data/bwwu/lc-rec/beauty-history-attention-20261127/formal-a-prime-letter-beauty-20261129/attempt-r1/comparison/summary.json"
DATA = "/home/bwwu/grid-audits/sid-extensions-p0/transfers/letter-a0-beauty-author-8d0154e28de3/Beauty"


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def datasets(index_raw, inter_raw):
    assert sha256(index_raw).hexdigest() == INDEX_HASH
    assert sha256(inter_raw).hexdigest() == INTER_HASH
    index = json.loads(index_raw)
    interaction = json.loads(inter_raw)
    assert len(interaction) == USERS and sha256(compact(list(interaction))).hexdigest() == AXIS_HASH
    token_map = dict(enumerate(sorted({sid for parts in index.values() for sid in parts}), 32000))
    slots = [{parts[i] for parts in index.values()} for i in range(4)]
    axis = [(user, str(items[-1]), "".join(index[str(items[-1])])) for user, items in interaction.items()]
    return index, token_map, slots, axis


def project(model, sources, data, output):
    index, token_map, slots, axis = data
    tokens = np.empty((5, USERS, BEAMS, 5), dtype=np.uint16)
    scores = np.empty((5, USERS, BEAMS), dtype=np.float64)
    order = np.empty((5, USERS, BEAMS), dtype=np.uint8)
    input_digests = np.empty((5, USERS, 32), dtype=np.uint8)
    receipts = {}
    for condition_index, (condition, files) in enumerate(zip(CONDITIONS, sources, strict=True)):
        seen = np.zeros(USERS, dtype=np.bool_)
        receipts[condition] = []
        for source, claim, source_path in files:
            digest = sha256()
            byte_count = 0
            row_count = 0
            with source() as stream:
                for line in stream:
                    digest.update(line)
                    byte_count += len(line)
                    row_count += 1
                    row = json.loads(line)
                    i = row["row_idx"]
                    assert 0 <= i < USERS and not seen[i], (model, condition, i)
                    seen[i] = True
                    assert (row["user_id"], row["target_item_id"], row["target"]) == axis[i], (model, condition, i)
                    assert row["prompt_id"] == 0 and len(row["candidates"]) == BEAMS
                    input_ids = row["input_token_ids"][-row["input_nonpadding_tokens"]:]
                    input_digests[condition_index, i] = np.frombuffer(sha256(compact(input_ids)).digest(), dtype=np.uint8)
                    ranked_sid = []
                    for beam, candidate in enumerate(row["candidates"]):
                        ids = candidate["generated_token_ids"]
                        assert candidate["generation_order"] == beam and candidate["eos_position"] == 4
                        assert len(ids) >= 5 and ids[4] == 2 and all(x in (0, 2) for x in ids[5:])
                        parts = [token_map[x] for x in ids[:4]]
                        assert all(symbol in slot for symbol, slot in zip(parts, slots, strict=True))
                        sid = "".join(parts)
                        assert sid == candidate["sid"] == candidate["raw_decoded"].rpartition("Response:")[2].strip().replace(" ", "")
                        score = candidate["sequence_score"]
                        assert isinstance(score, (int, float)) and math.isfinite(score)
                        tokens[condition_index, i, beam] = ids[:5]
                        scores[condition_index, i, beam] = score
                        ranked_sid.append(sid)
                    expected_order = np.argsort(-scores[condition_index, i], kind="stable")
                    assert expected_order.tolist() == row["sorted_generation_order"]
                    assert [int(ranked_sid[j] == axis[i][2]) for j in expected_order] == row["relevance"]
                    order[condition_index, i] = expected_order
            found = {"sha256": digest.hexdigest(), "bytes": byte_count}
            assert all(found[k] == claim[k] for k in found), (model, condition, source_path, found, claim)
            receipts[condition].append(dict(found, path=source_path, rows=row_count))
        assert seen.all(), (model, condition, "user coverage")
        print(f"{model} {condition} verified", file=sys.stderr, flush=True)
    np.savez_compressed(output, model=model, condition=CONDITIONS, row_idx=np.arange(USERS),
                        user_id=np.array(axis)[:, 0], target_item_id=np.array(axis)[:, 1],
                        target_sid=np.array(axis)[:, 2], generated_token_ids=tokens,
                        sequence_score=scores, sorted_generation_order=order,
                        input_nonpadding_tokens_sha256=input_digests,
                        source_receipts=json.dumps(receipts, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("A", "A′", "B"))
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--historical-raw-summary", type=Path, default=OLD_COMPARE)
    parser.add_argument("--a-source-receipt", type=Path)
    parser.add_argument("--dataset", type=Path, default=DATA)
    parser.add_argument("--output", default="-")
    args = parser.parse_args()
    explicit_archive = args.archive
    output = sys.stdout.buffer if args.output == "-" else Path(args.output)
    if args.model == "A":
        with zipfile.ZipFile(explicit_archive) as archive:
            manifest = json.loads(archive.read("MANIFEST.json"))["members"]
            formal = json.loads(args.a_source_receipt.read_bytes())["modes"]
            result = []
            for condition in CONDITIONS:
                group = []
                for rank in range(2 if condition == "normal" else 1):
                    name = f"conditions/{condition}/test/predictions.rank{rank}.jsonl"
                    recorded = manifest[name]
                    expected = A_NORMAL_HASHES[rank] if condition == "normal" else formal[condition]["prediction_sha256"]
                    assert recorded["sha256"] == expected
                    group.append((lambda name=name: archive.open(name), recorded, f"{explicit_archive.name}!/{name}"))
                result.append(group)
            raw = [archive.read(f"data/Beauty.{name}.json") for name in ("index", "inter")]
            project(args.model, result, datasets(*raw), output)
    else:
        report = json.loads(args.historical_raw_summary.read_bytes())["runs"][args.model]
        raw = [(args.dataset / f"Beauty.{name}.json").read_bytes() for name in ("index", "inter")]
        if explicit_archive:
            with zipfile.ZipFile(explicit_archive) as archive:
                sources = []
                for condition in CONDITIONS:
                    claim = report["conditions"][condition]["raw_predictions"]
                    name = f"A-prime/run/generation/final/{condition}/predictions.rank0.jsonl"
                    sources.append([(lambda name=name: archive.open(name), claim, claim["path"])])
                project(args.model, sources, datasets(*raw), output)
        else:
            sources = []
            for condition in CONDITIONS:
                claim = report["conditions"][condition]["raw_predictions"]
                path = Path(claim["path"])
                sources.append([(path.open, claim, str(path))])
            project(args.model, [[(lambda path=Path(claim["path"]): path.open("rb"), claim, claim["path"])]
                                 for condition in CONDITIONS
                                 for claim in [report["conditions"][condition]["raw_predictions"]]],
                    datasets(*raw), output)


if __name__ == "__main__":
    main()
