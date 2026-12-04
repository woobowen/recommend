"""Reconcile independently captured new-server dry-run requests with the deployment."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("commit")
    parser.add_argument("artifacts", type=Path)
    args = parser.parse_args()
    root = args.artifacts
    with tarfile.open(root / "snapshots" / (args.commit + ".tgz")) as export:
        manifest = export.extractfile("SOURCE.sha256").read()
    files = {name: digest for digest, name in (line.split("  ", 1) for line in manifest.decode().splitlines())}
    manifest_sha = hashlib.sha256(manifest).hexdigest()
    files["SOURCE.sha256"] = manifest_sha
    readback = (root / "real-source-readback.stdout").read_text().splitlines()
    assert readback[0].split()[0] == manifest_sha and int(readback[1].split()[0]) == len(files) - 1
    assert all(mode == "500" or mode == "400" for mode, _ in (line.split(maxsplit=1) for line in readback[2:]))
    requests = {}
    for stage, limit, phase in (
        ("train", 219600, {"train": 216000}),
        ("evaluation", 176400, {"generate": 172800, "independent_metrics": 600, "comparisons": 600}),
    ):
        raw = (root / ("real-" + stage + ".dry-run.json")).read_bytes()
        request = json.loads(raw)
        message = json.loads((root / ("real-" + stage + ".dry-run.stderr")).read_bytes())
        assert message["formal_execution_gate"]["status"] == "PENDING"
        snapshot = Path(request["cwd"])
        assert snapshot.name == args.commit and snapshot.parent.name == "releases"
        assert request["capture_version"] == args.commit and "formal-nonauthor-dry-20261204" in request["job_id"]
        assert request["argv"][:4] == ["/data/bwwu/envs/letter-20261110/bin/python", "-B", "-m",
                                      "lc_rec.beauty_llama_ed.pipeline"]
        flags = dict(zip(request["argv"][4::2], request["argv"][5::2], strict=True))
        assert Path(flags["--config"]) == snapshot / "lc_rec/beauty_llama_ed/config.json"
        assert flags["--stage"] == stage and flags["--scope"] == request["env"]["BEAUTY_ED_SCOPE"] == "formal"
        assert flags["--source-commit"] == args.commit and flags["--attempt"] == "1"
        assert request["timeout_seconds"] == limit
        budget = json.loads(flags["--budget"])
        assert budget["phase_seconds"] == phase and budget["timeout_seconds"] == limit and not budget["prior_attempts"]
        actual = {str(Path(record["path"]).relative_to(snapshot)): record["sha256"] for record in request["inputs"]}
        assert actual == files and len(actual) == len(request["inputs"])
        assert not any(name.startswith("--formal-gate") for name in flags)
        requests[stage] = {
            "job_id": request["job_id"], "raw_request_sha256": hashlib.sha256(raw).hexdigest(),
            "inputs": len(actual), "timeout_seconds": limit, "phase_seconds": phase, "gate": message["formal_execution_gate"],
        }
    print(json.dumps(dict(commit=args.commit, manifest_sha256=manifest_sha, actual_requests=requests,
                           no_formal_submission=True), indent=2))


if __name__ == "__main__":
    main()
