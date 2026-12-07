"""Cross-check the formal controller, runner records, and training event stream."""

import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def matched(condition, description):
    if not condition:
        raise ValueError(description)


def events(log):
    with log.open() as handle:
        return [json.loads(line) for line in handle if line.startswith('{"event":')]


def check(root):
    query = read(root / "checks/query.json")
    chain = read(root / "output/complete.json")
    matched(query["status"] == "SUCCEEDED" and query["controller_exit_code"] == 0
            and not query["controller_active"], "controller terminal state")
    collected = {}
    for stage in ("train", "evaluation"):
        runner = root / "runner" / stage
        observed = query["observed_runners"][stage]
        status = read(runner / "status.json")
        request = read(runner / "request.json")
        planned = read(root / f"output/{observed['job_id']}.json")
        accepted = read(runner / "accepted.json")
        cleanup = read(runner / "cleanup.json")
        matched(request == planned and request["capture_version"] == chain["source_commit"]
                and request["job_id"] == observed["job_id"] == status["job_id"],
                f"{stage} request identity")
        matched(status["status"] == observed["status"] == "SUCCEEDED" and status["exit_code"] == 0
                and query["stages"][stage]["attempt"] == 1 and observed["cleanup_verified"]
                and not observed["workgroup_live"] and cleanup["last_observation"]["verified_empty"],
                f"{stage} clean exit")
        canonical = json.dumps(request, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        matched(accepted["request_sha256"] == observed["request_sha256"] == hashlib.sha256(canonical).hexdigest(),
                f"{stage} accepted request digest")
        collected[stage] = observed
    train_start = datetime.fromisoformat(collected["train"]["started_at"])
    train_end = datetime.fromisoformat(collected["train"]["ended_at"])
    evaluation_received = datetime.fromisoformat(collected["evaluation"]["received_at"])
    evaluation_start = datetime.fromisoformat(collected["evaluation"]["started_at"])
    evaluation_end = datetime.fromisoformat(collected["evaluation"]["ended_at"])
    matched(train_start < train_end < evaluation_received < evaluation_start < evaluation_end, "stage handoff")
    train = read(root / "output/training/complete.json")
    train_events = events(root / "runner/train/work.log")
    updates = [event["step"] for event in train_events if event["event"] == "update"]
    selections = [event["validation"] for event in train_events if event["event"] == "selection"]
    matched(updates == list(range(1, 8215)) and selections == train["evaluations"]
            and train["best"] == min(selections, key=lambda val: (val["loss"], val["epoch"])),
            "optimizer log and full selection record")
    for row, (epoch, update, pending) in zip(selections, ((1, 2053, 4), (2, 4107, 0),
                                                        (3, 6160, 4), (4, 8214, 0)), strict=True):
        matched((row["epoch"], row["updates"], row["pending"], row["cursor"]) ==
                (epoch, update, pending, 16428 * epoch), f"epoch {epoch} cursor")
        matched((row["valid_rows"], row["batches"], row["padded_rows"], row["last_true_rows"]) ==
                (44726, 5591, 2, 6) and math.isclose(
                    row["loss"], row["token_mean_times_genuine_rows"] / 44726, rel_tol=0, abs_tol=1e-15),
                f"epoch {epoch} validation aggregate")
    matched(sha(root / "output/training/complete.json") == chain["train"], "train completion hash")
    raw_eval = events(root / "runner/evaluation/work.log")
    chunks = [event for event in raw_eval if event["event"] == "chunk"]
    matched([event["committed"] for event in chunks] == list(range(1, 700))
            and all(event["prior"] == 0 for event in chunks), "generation log chunk progression")
    return dict(status="PASS", distinct_logged_updates=len(updates), verified_validation_loss=[
        row["loss"] for row in selections], selected_file=train["selected_file"],
        selected_sha256=train["selected_sha256"], train_seconds=(train_end-train_start).total_seconds(),
        evaluation_seconds=(evaluation_end-evaluation_start).total_seconds(),
        evaluation_received_after_training_seconds=(evaluation_received-train_end).total_seconds(),
        chunks_in_evaluation_work_log=len(chunks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime_raw", type=Path)
    print(json.dumps(check(parser.parse_args().runtime_raw), indent=2))
