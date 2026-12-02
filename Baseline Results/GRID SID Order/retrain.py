"""Relocate a byte-preserved archived GRID runtime for a fresh downstream run."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

from export_records import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("preflight", "fit"))
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--checked-preflight", type=Path)
    args = parser.parse_args()
    archive, project, output = (p.resolve() for p in (args.archive, args.project, args.output))
    if args.stage == "fit" and args.checked_preflight is None:
        parser.error("fit requires --checked-preflight from the corresponding preflight")
    if output.exists():
        parser.error("--output must be a new directory")
    runtime = output.with_name(output.name + "_runtime")
    shutil.copytree(archive / "runtime", runtime)
    stage = json.loads((archive / "formal/run/stage_result.json").read_text())
    dataset = stage["dataset"]
    causal = (runtime / "causal_encoder.py").is_file()
    templates = (dataset + ".yaml", dataset + "_inputs.json") if causal else ("baseline.yaml", "baseline_inputs.json")
    for name in templates:
        file = runtime / name
        data = file.read_bytes().replace(str(ROOT).encode(), str(project).encode())
        file.write_bytes(data)
    argv = [sys.executable, "-u", str(runtime / "run.py"), "--project", str(project),
            "--output", str(output), "--gpu", args.gpu]
    if causal:
        argv.extend(("--dataset", dataset))
    if args.stage == "preflight":
        argv.append("--preflight")
    else:
        argv.extend(("--checked-preflight", str(args.checked_preflight.resolve())))
    subprocess.run(argv, check=True)


if __name__ == "__main__":
    main()
