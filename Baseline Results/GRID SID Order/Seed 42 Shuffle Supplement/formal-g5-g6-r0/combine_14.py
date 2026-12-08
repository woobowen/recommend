from pathlib import Path
import json
import sys
root = Path(sys.argv[1])
def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))
summary = []
for group in ("G1", "G2", "G3", "G4", "G5", "G6"):
    names = {"G5": ("S2", "S3a", "S3b", "S4"), "G6": ("Shuffle2", "Shuffle3b")}.get(group, ("S2", "S3b"))
    for condition in names:
        base = root if group in ("G5", "G6") else Path(sys.argv[2])
        condition_dir = base / group / condition
        native = read(condition_dir / ("native_evaluation.json" if group == "G6" else "preflight.json"))
        users = (native["checks"]["batch_size_8"] * 8 + native["checks"]["batch_size_4"] * 4) if group == "G6" else native["users"]
        summary.append({"model":group, "condition":condition, "job": {"G5":"handoff-20261209/formal-G5", "G6":"handoff-20261209/formal-G6"}.get(group, "formal-7fed8e2647cc-r0/"+group), "users":users, "completed":True, "native_metrics":native["metrics"], "checkpoint_sha256":native["reload"]["checkpoint_sha256"] if group == "G6" else native["checkpoint_sha256"]})
assert len(summary) == 14
(root / "all-14-native-results.json").write_text(json.dumps(summary,indent=2)+"\n", encoding="utf-8")

