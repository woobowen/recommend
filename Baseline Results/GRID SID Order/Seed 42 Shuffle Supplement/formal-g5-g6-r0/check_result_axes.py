import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys

root = Path(sys.argv[1])
for group, conditions in {"G5": ("S2", "S3a", "S3b", "S4"),
                          "G6": ("Shuffle2", "Shuffle3b")}.items():
    reference_axis = None
    for condition in conditions:
        folder = root / group / condition
        summary = json.loads((folder / ("preflight.json" if group == "G5" else "native_evaluation.json")).read_text())
        candidate_hash = hashlib.sha256()
        axis = hashlib.sha256()
        users = set()
        count = 0
        with gzip.open(folder / "candidates.jsonl.gz", "rb") as source:
            for n, line in enumerate(source):
                candidate_hash.update(line)
                row = json.loads(line)
                if group == "G5":
                    identity = [row[key] for key in ("user_id","source_row","target_item","target_sid","history_sid","history_mask")]
                    assert n == row["row"] and len(row["candidate_sid"]) == 10
                else:
                    identity = [row[key] for key in ("user_id","global_row","target_item_id","target_sid","history_item_ids","input_mask")]
                    assert len(row["ids"]) == 10
                assert identity[0] not in users
                users.add(identity[0])
                axis.update(json.dumps(identity,separators=(",",":")).encode() + b"\n")
                count += 1
        assert count == 24772
        assert candidate_hash.hexdigest() == summary.get("candidate_identity_sha256",summary.get("candidate_sha256"))
        if reference_axis is None:
            reference_axis = axis.hexdigest()
        else:
            assert reference_axis == axis.hexdigest(), (group, condition, "test axis differs")
        print(json.dumps({"group":group,"condition":condition,"users":count,"candidate_sha256":candidate_hash.hexdigest(),"axis_sha256":axis.hexdigest()}))

