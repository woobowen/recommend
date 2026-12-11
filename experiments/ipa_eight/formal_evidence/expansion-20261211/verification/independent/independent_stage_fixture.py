"""CPU phase process and durability fixture. Does not import model code."""
import argparse
import hashlib
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--effective", type=Path, required=True)
parser.add_argument("--request", type=Path, required=True)
args = parser.parse_args()
config = json.loads(args.effective.read_bytes())
request = json.loads(args.request.read_bytes())
directory = args.request.parent
assert request["job_id"] == config["job_id"]
assert request["config_sha256"] == hashlib.sha256(
    json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()
phase, step, condition = request["phase"], request["step"], request["condition"]
if f"{phase}:{step}" == os.environ.get("IPA_INDEPENDENT_FIXTURE_FAIL"):
    raise SystemExit(37)
if phase == "train":
    previous = request["previous"]
    assert (previous is None) == (step == 64)
    if previous is not None:
        assert previous["checkpoint"]["step"] == step - 64
    checkpoint = directory / "last.pt"
    checkpoint.write_text(f"{request['job_id']},{step}\n")
    record = {
        "checkpoint": {"file": str(checkpoint), "bytes": checkpoint.stat().st_size, "step": step,
                       "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()},
        "windows_consumed": step * 4,
    }
else:
    assert phase != "evaluation" or step == 64
    assert request["checkpoint"]["step"] == step
    predictions = directory / "predictions.jsonl"
    predictions.write_text("synthetic CPU fixture\n")
    users = 512 if phase == "validation" else 24772
    record = {"predictions": str(predictions), "metrics": {(condition or "Normal"): {
        "users": users, "candidates": users * 20, "hit@5": 0.1,
    }}}
(directory / "receipt.json").write_text(json.dumps({"request": request, **record}))
