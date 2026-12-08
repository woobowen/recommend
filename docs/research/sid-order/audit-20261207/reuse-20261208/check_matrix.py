"""Read-only comparison of saved run identities and terminal metrics at fixed commits."""
import csv
import hashlib
import io
import json
import subprocess
from collections import Counter

AUDIT = "fbce511aac32acbda11d0243a98644cc88f87236"
MAIN = "3632b0524ebf6ac09b87b53945025bf4334aaff1"
ARCH = "931a3173037f28b13e4b4be8ff009002b1b31b80"
LLM = "47eb914f3e03cb727cb8d88a3a648faaa5eb7254"
AUDIT_DIR = "docs/research/sid-order/audit-20261207/"
INSTRUMENTS = "Baseline Results/Instruments GRID Qwen/"
MAIN_LLM = "Baseline Results/Beauty LETTER Llama/"
MODES = {"N", "S2", "S3a", "S3b", "S4"}


def git(*args):
    return subprocess.check_output(["git", "--no-pager", *args])


def show(revision, path):
    return git("show", f"{revision}:{path}")


def document(revision, path):
    return json.loads(show(revision, path))


def sha256(revision, path):
    return hashlib.sha256(show(revision, path)).hexdigest()


def grid_matrix():
    indexed = document(AUDIT, AUDIT_DIR + "grid-runs-and-evaluations.json")
    runs = {
        row["run"]: row
        for row in indexed["runs"]
        if row["dataset"] in {"beauty", "instruments"}
        and row["family"] not in {"Legacy GRID A/B", "Historical three-domain GRID MLP"}
        and row["architecture"] != "GRID item MLP"
    }

    rows = {}
    for row in indexed["evaluations"]:
        if row["run"] not in runs:
            continue
        run = runs[row["run"]]
        path = row["evidence"]
        revision = ARCH if path.startswith("Baseline Results/GRID SID Order/") else run["publication"]
        raw = document(revision, path)
        if isinstance(raw, list):
            metrics = raw
        elif "test_metrics" in raw:
            slot = raw["test_metrics"][row["original_mode"]]
            metrics = slot.get("metrics", slot)
        else:
            metrics = raw["metrics"]
        if isinstance(metrics, list) and isinstance(row["metrics"], dict):
            assert len(metrics) == 1
            metrics = metrics[0]
        assert metrics == row["metrics"], (path, row["condition"], metrics, row["metrics"])
        if isinstance(raw, dict):
            digest = raw.get("checkpoint_sha256", raw.get("reload", {}).get("checkpoint_sha256"))
            if digest:
                assert digest == run["checkpoint_sha256"], (path, digest)
        key = run["checkpoint_sha256"], row["condition"]
        assert key not in rows, (key, rows.get(key))
        rows[key] = row["run"]

    assert len(runs) == 16 and len(rows) == 58
    for run in runs.values():
        observed = {condition for checkpoint, condition in rows if checkpoint == run["checkpoint_sha256"]}
        assert observed == set(run["conditions"]), run["run"]
        raw = document(run["publication"], run["result_path"])
        raw_path = raw.get("checkpoint", raw.get("best_checkpoint"))
        if isinstance(raw_path, str):
            assert f"step={run['best_step']:06d}" in raw_path, (run["run"], raw_path)

    beauty_original = show(
        "a614d9f13871a90c7f4629bf1bf1f7cecfecdee2",
        "5seed Results/runs/beauty/shuffle/seed_42/stage_result.json",
    )
    beauty_control = show(
        ARCH, "Baseline Results/Beauty GRID Decoder Only/encoder_decoder_seed42/stage_result.json"
    )
    assert beauty_original == beauty_control

    ordinary = [run for run in runs.values() if run["architecture"] == "ordinary GRID ED" and run["train_seed"] == 42]
    missing = {run["run"]: sorted(MODES - set(run["conditions"])) for run in ordinary}
    assert len(missing) == 6 and sum(map(len, missing.values())) == 14
    for run in ordinary:
        print("seed42", run["run"], run["best_step"], run["checkpoint_sha256"], ",".join(missing[run["run"]]))

    main_normal = document(MAIN, INSTRUMENTS + "run/result.json")
    control = document(ARCH, "Baseline Results/GRID SID Order/causal-instruments/formal/run/bidirectional_control/stage_result.json")
    assert control["trained_in_this_job"] is False
    assert main_normal["checkpoint"] == control["checkpoint"]
    assert main_normal["test_metrics"] == [control["test_metrics"]["unshuffle"]["metrics"]]

    prefix = INSTRUMENTS + "Seeds 43 and 44/"
    identities = document(MAIN, prefix + "checkpoint_identity.json")
    inputs = {}
    for seed, best, stop in [(43, 6300, 7300), (44, 6400, 7400)]:
        p = prefix + f"run/seed_{seed}/"
        result = document(MAIN, p + "result.json")
        status = document(MAIN, p + "status.json")
        stage = document(MAIN, p + "formal/stage_result.json")
        exit_result = document(MAIN, p + "formal/exit.json")
        command = document(MAIN, p + "formal/command.json")
        provenance = document(MAIN, p + "input_provenance.json")
        ident = identities[str(seed)]
        assert (result["test_condition"], result["full_test_set"], result["test_users"]) == ("normal", True, 27530)
        assert result["train_seed"] == command["seed"] == seed
        assert f"--config-name=instruments_seed{seed}" in command["argv"]
        assert status["result"] == result and status["returncode"] == exit_result["returncode"] == 0
        assert result["checkpoint"] == ident["original_path"] == stage["checkpoint"]
        assert f"step={best:06d}" in result["checkpoint"] and result["global_step"] == stage["global_step"] == stop
        assert result["checkpoint_sha256"] == ident["sha256"]
        assert result["test_metrics"] == stage["test_metrics"]
        assert provenance["training_from_scratch"] and provenance["checkpoint_initialization"] is None
        assert provenance["test_conditions"] == ["normal"] and provenance["upstream_sid_relearned"] is False
        inputs[seed] = provenance["data_audit"]
        key = ident["sha256"], "N"
        assert key not in rows
        rows[key] = f"original-grid-instruments-seed-{seed}"
        print("new", seed, best, stop, ident["sha256"], result["test_metrics"][0])
    assert inputs[43] == inputs[44]
    assert inputs[43]["items"] == 10611 and inputs[43]["users"] == 27530
    assert {run["sid_sha256"] for run in runs.values() if run["dataset"] == "instruments"
            and run["family"] in {"Original GRID Instruments", "GRID causal architecture"}} == {inputs[43]["sid_sha256"]}
    assert len(rows) == 60
    return len(runs) + len(inputs), len(rows)


def llm_matrix():
    index = {record["route"]: record for record in csv.DictReader(
        io.StringIO(show(AUDIT, AUDIT_DIR + "llm-runs.tsv").decode()), delimiter="\t")}
    prefix = "lc_rec/shuffle/results/"
    metrics = {
        "A0-Instruments": (prefix + "v2-a0-instruments/final-20261121/metrics.csv", ""),
        "A1-Instruments": (prefix + "v2-a1-instruments/final-r0/metrics.csv", ""),
        "A-Beauty": (prefix + "v2-a0-beauty-letter/final-r0/metrics.csv", ""),
        "A-G3-Beauty": (prefix + "v2-a0-beauty-g3/final-r0/metrics.csv", ""),
        "Aprime-Beauty": ("lc_rec/beauty_history_attention/evidence/aprime-results-20261201/metrics.csv", "A′"),
        "B-Beauty": ("lc_rec/beauty_history_attention/evidence/formal-results-20261129/metrics.csv", ""),
        "B-Instruments": ("lc_rec/instruments_history_attention/evidence/formal-results-20261203/formal-originals/metrics.csv", "B"),
        "ED-Beauty": ("lc_rec/beauty_llama_ed/evidence/formal-results-20261207/metrics/capture/official/metrics.csv", ""),
    }
    modes = {"normal": "N", "shuffle2": "S2", "shuffle3a": "S3a", "shuffle3b": "S3b", "shuffle4": "S4"}
    checkpoints = set()
    evaluations = set()
    for route, (path, model) in metrics.items():
        rows = csv.DictReader(io.StringIO(show(LLM, path).decode()))
        if "condition" in rows.fieldnames:
            seen = [modes[r["condition"]] for r in rows if not model or r["model"] == model]
        else:
            assert rows.fieldnames[0] == "metric"
            seen = [modes[name] for name in rows.fieldnames[1:]]
        assert len(seen) == 5 and set(seen) == MODES
        route_index = index[route]
        checkpoint = route_index["adapter_or_selection_sha256"]
        assert checkpoint not in checkpoints and route_index["train_seed"] == "42"
        assert set(route_index["condition_modes"].split("|")) == set(seen)
        checkpoints.add(checkpoint)
        evaluations.update((checkpoint, mode) for mode in seen)
    assert set(index) - set(metrics) == {"Main-Beauty"}
    return len(checkpoints), len(evaluations)


def catalog(revision, prefix):
    indexes, interactions, items = [
        document(revision, prefix + "." + extension + ".json")
        for extension in ("index", "inter", "item")
    ]
    item_to_sid = {int(key): tuple(value) for key, value in indexes.items()}
    assert set(item_to_sid) == {int(key) for key in items}
    assert all(len(sid) == 4 for sid in item_to_sid.values())
    assert all(item in item_to_sid for sequence in interactions.values() for item in sequence)
    sizes = Counter(item_to_sid.values())
    ambiguous_targets = sum(sizes[item_to_sid[seq[-1]]] > 1 for seq in interactions.values())
    summary = {
        "items": len(item_to_sid),
        "sids": len(sizes),
        "collision_groups": sum(size > 1 for size in sizes.values()),
        "colliding_items": sum(size for size in sizes.values() if size > 1),
        "users": len(interactions),
        "ambiguous_targets": ambiguous_targets,
        "interactions": sum(map(len, interactions.values())),
        "train_examples": sum(max(0, len(seq) - 3) for seq in interactions.values()),
    }
    return summary


def main_reference():
    q = MAIN_LLM + "run/Beauty/"
    config = document(MAIN, q + "training/config.json")
    train = document(MAIN, q + "training/training_result.json")
    end = document(MAIN, MAIN_LLM + "run/status.json")
    evaluate = document(MAIN, q + "testing/evaluation_result.json")
    completion = document(MAIN, MAIN_LLM + "checkpoint/COMPLETE.json")
    recorded_replay = document(MAIN, MAIN_LLM + "cpu_verification.json")

    assert config["tasks"] == ["seqrec"] and config["effective_batch"] == 64
    assert train["complete"] and end["complete"] and evaluate["complete"] and recorded_replay["passed"]
    assert train["best_adapter_sha256"] == evaluate["checkpoint_sha256"] == completion["adapter_sha256"]
    assert train["global_step"] == 8212 and completion["step"] == 6160
    assert set(evaluate["results"]) == {"unshuffle", "shuffle_3", "shuffle_4"}

    d = MAIN_LLM + "vendor/LETTER/data/Beauty/Beauty"
    counts = catalog(MAIN, d)
    users = counts["users"]
    ambiguous_targets = counts["ambiguous_targets"]
    assert (counts["items"], counts["sids"], counts["collision_groups"], ambiguous_targets) == (12101, 12088, 11, 46)
    assert config["train_samples"] == counts["train_examples"]
    assert evaluate["test_users"] == users == 22363
    print("main-reference-data", counts)
    for mode, result in evaluate["results"].items():
        saved = document(MAIN, q + f"testing/test_{mode}.json")
        manifest = document(MAIN, q + f"testing/{mode}/manifest.json")
        old = recorded_replay["results"][mode]
        assert result == saved and all(result[k] == v for k, v in manifest.items())
        assert result["checkpoint_sha256"] == completion["adapter_sha256"]
        assert result["ambiguous_sid_test_targets"] == ambiguous_targets
        assert result["full_test_set"] and result["evaluated_users"] == users
        assert result["indices_sha256"] == sha256(MAIN, d + ".index.json")
        assert result["interactions_sha256"] == sha256(MAIN, d + ".inter.json")
        assert result["evaluator_source_sha256"] == sha256(MAIN, MAIN_LLM + "run/runner/test_recommendation.py")
        assert old["metrics"] == result["metrics"] and old["users"] == users
    return 1, len(evaluate["results"])


if __name__ == "__main__":
    instruments = catalog(LLM, "lc_rec/letter/vendor/LETTER/data/Instruments/Instruments")
    assert tuple(instruments.values()) == (9922, 9897, 23, 48, 24772, 122, 206153, 131837)
    print("letter-instruments-data", instruments)
    grid = grid_matrix()
    llm = llm_matrix()
    reference = main_reference()
    print(f"GRID {grid}; LLM {llm}; main LLM reference {reference}; main matrix {tuple(map(sum, zip(grid, llm)))}")
