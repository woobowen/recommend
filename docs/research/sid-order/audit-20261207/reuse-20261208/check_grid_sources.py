"""Verify fixed GRID evidence and the small Beauty SID without model imports."""
import argparse
import csv
import hashlib
import io
import json
import pickletools
import struct
import subprocess
import urllib.parse
import urllib.request
import zipfile


YJC = "52e922210442d2c0f42a086081e8751e704522bd"
ORDER = "a614d9f13871a90c7f4629bf1bf1f7cecfecdee2"
ARCH = "cdd8d1b63da95978cfee26d6f52cc251b91adc1c"
MAIN = "3632b0524ebf6ac09b87b53945025bf4334aaff1"
G3_SHA = "d41adcfb22a9a47d5e0424c068f4c74f33cc9fdbaf5db08540fbfa0e3d720e18"
ITEMS = 12101
G3_ENTRY = "GRID baseline/experiments/beauty_rkmeans_qwen_20261010_012253/semantic_ids.pt"
G3_PROOF = "GRID baseline/codex/beauty_g3_identity"
ARCH_ROOT = "Baseline Results/GRID SID Order"
ORIGINAL_INSTRUMENTS = "Baseline Results/Instruments GRID Qwen"
ORDER_ROOT = "5seed Results/delivery"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="Git working copy with the four fixed commits")
    args = parser.parse_args()

    def blob(commit, path):
        return subprocess.check_output(
            ["git", "-c", "gc.auto=0", "-C", args.repo, "show", f"{commit}:{path}"]
        )

    def record(commit, path):
        return json.loads(blob(commit, path))

    def table(commit, path):
        return list(csv.DictReader(io.StringIO(blob(commit, path).decode("utf8"))))

    url = f"https://media.githubusercontent.com/media/woobowen/recommend/{YJC}/"
    with urllib.request.urlopen(url + urllib.parse.quote(G3_ENTRY), timeout=20) as response:
        data = response.read(500000)
        require(response.status == 200, "Beauty G3 media HTTP status")
    require(len(data) == 388405 and hashlib.sha256(data).hexdigest() == G3_SHA, "Beauty G3 LFS payload")
    require(f"oid sha256:{G3_SHA}" in blob(YJC, G3_ENTRY).decode(), "Beauty G3 LFS pointer")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        require(archive.testzip() is None, "Beauty G3 ZIP CRC")
        require(archive.read("semantic_ids/byteorder") == b"little", "Beauty G3 byte order")
        # Inspect the frozen tensor metadata as data. No pickle execution.
        ops = list(pickletools.genops(archive.read("semantic_ids/data.pkl")))
        integers = [argument for opcode, argument, _ in ops if opcode.name in ("BININT1", "BININT2")]
        require(integers == [4 * ITEMS, 0, 4, ITEMS, 1, 4], "Expected offset/shape/stride differs")
        require(any(op.name == "GLOBAL" and arg == "torch LongStorage" for op, arg, _ in ops),
                "Expected signed int64 storage")
        raw_codes = struct.unpack(f"<{4 * ITEMS}q", archive.read("semantic_ids/data/0"))

    rows = table(YJC, G3_PROOF + "/beauty_g3_item_mapping.csv")
    keys = table(YJC, G3_PROOF + "/beauty_g3_keyed_predictions.csv")
    require(len(rows) == len(keys) == ITEMS, "Beauty G3 table lengths")
    require(len({row["original_item_id"] for row in rows}) == ITEMS, "Beauty G3 ASIN uniqueness")
    require(
        all(row["original_item_id"] and int(row["p5_item_id"]) == item + 1
            and int(row["grid_item_id"]) == int(row["sid_column"]) == item
            for item, row in enumerate(rows)),
        "Beauty G3 mapping axises",
    )
    sid_rows = [tuple(raw_codes[item * 4:item * 4 + 4]) for item in range(ITEMS)]
    csv_codes = [tuple(int(row[f"sid_{level}"]) for level in range(1, 5)) for row in rows]
    require(sid_rows == csv_codes and len(set(sid_rows)) == ITEMS, "Beauty G3 tensor/mapping code content")
    key_codes = {
        int(row["item_id"]): tuple(int(row[f"sid_{level}"]) for level in range(1, 4))
        for row in keys
    }
    require(set(key_codes) == set(range(ITEMS)), "Original keyed prediction coverage")
    require(all(codes[:3] == key_codes[item] for item, codes in enumerate(sid_rows)),
            "Original keyed prediction codes versus G3")
    users = table(YJC, G3_PROOF + "/p5_grid_sequence_fingerprints.csv")
    require(len(users) == 22363 and all(
        int(row["grid_user_id"]) == user and int(row["p5_user_id"]) == user + 1
        for user, row in enumerate(users)), "Beauty G3 published user numbering")
    manifest = record(YJC, G3_PROOF + "/beauty_g3_input_manifest.json")
    files = {row["path"].removeprefix("GRID baseline/"): row["sha256"] for row in manifest["files"]}
    require(len(files) == 549, "Beauty G3 published input coverage")
    for seed in range(42, 47):
        root = f"{ORDER_ROOT}/runtime_records/beauty/shuffle/seed_{seed}"
        inputs = record(ORDER, root + "/input_provenance.json")
        stage = record(ORDER, root + "/stage_result.json")
        require(inputs["inputs"]["semantic_ids"]["sha256"] == G3_SHA, f"Beauty ED {seed} SID")
        require(inputs["data_files"] == files, f"Beauty ED {seed} data identity")
        require((stage["train_seed"], stage["eval_seed"]) == (seed, 2026), f"Beauty ED {seed} seeds")
        require(set(stage["test_metrics"]) == {"unshuffled", "shuffle_3", "shuffle_4"},
                f"Beauty ED {seed} saved tests")
        require(all(test["checkpoint_sha256"] == stage["checkpoint_sha256"] and test["full_test_set"]
                    for test in stage["test_metrics"].values()), f"Beauty ED {seed} same-weight tests")
        require(stage["completed"] and stage["trained_from_scratch"], f"Beauty ED {seed} formal terminal")

    control = blob(ARCH, "Baseline Results/Beauty GRID Decoder Only/encoder_decoder_seed42/stage_result.json")
    beauty42 = blob(ORDER, "5seed Results/runs/beauty/shuffle/seed_42/stage_result.json")
    require(control == beauty42, "Beauty ED seed 42 reused architecture control")
    causal = record(ARCH, ARCH_ROOT + "/causal-beauty/formal/run/inputs.json")
    require(causal["sha256"] == G3_SHA, "Beauty causal ED SID identity")
    references = record(ORDER, ORDER_ROOT + "/historical_search_closeout.json")["full_test_reference_inspection"]
    catalog = record(ORDER, "5seed Results/attention/catalog.json")["datasets"]
    require(len(references) == 40, "Original fixed-sample evidence row count")
    for reference in references:
        dataset = reference["path"].split("/sid_order_5seed_v1/")[1].split("/")[0]
        require(reference["users"] == 100 and reference["all_record_keys"] == [["ids", "scores"]],
                reference["path"])
        require(reference["ids_shapes"] == [[10, 4]] and reference["scores_shapes"] == [[10]],
                reference["path"])
        require(sorted(reference["user_ids"]) == sorted(row["user_id"] for row in catalog[dataset]["users"]),
                reference["path"])

    base_inputs = record(MAIN, ORIGINAL_INSTRUMENTS + "/run/data_audit.json")
    for seed in (43, 44):
        root = f"{ORIGINAL_INSTRUMENTS}/Seeds 43 and 44/run/seed_{seed}"
        inputs = record(MAIN, root + "/input_provenance.json")
        result = record(MAIN, root + "/result.json")
        require(inputs["data_audit"] == base_inputs, f"Instruments {seed} reused original input identity")
        require(inputs["training_from_scratch"] and inputs["checkpoint_initialization"] is None,
                f"Instruments {seed} independent training")
        require(result["test_condition"] == "normal" and result["test_users"] == 27530,
                f"Instruments {seed} saved condition")
        require(record(MAIN, root + "/formal/exit.json")["returncode"] == 0, f"Instruments {seed} formal exit")
    print(json.dumps({
        "fixed_commits": {"yjc-grid": YJC, "SID-Order-Invariance": ORDER, "grid-decoder-only": ARCH, "main": MAIN},
        "beauty_g3": {
            "size": len(data), "sha256": G3_SHA, "item_rows": len(sid_rows), "user_id_rows": len(users),
            "unique_triplets": len({row[:3] for row in sid_rows}), "unique_quads": len(set(sid_rows)),
            "level_maxima": [max(level) for level in zip(*sid_rows)], "fixed_input_hash_matches_per_seed": len(files),
            "seed42_control_stage_sha256": hashlib.sha256(beauty42).hexdigest(),
        },
        "fixed_sample_receipt_rows_verified": len(references),
        "original_instruments_base_provenance_equal_for_seeds": [43, 44],
    }, indent=2))


if __name__ == "__main__":
    main()
