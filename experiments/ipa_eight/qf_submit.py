"""Submit only the verified QF continuation to the deployed at-most-once runner."""
from pathlib import Path
import argparse
import hashlib
import json

from .formal_server import (verified_runner, repo, ssh, JOB_ROOT, NAMESPACE, stage_directory,
                            scp, DEPLOYMENT_SHA, source_names)
from .qf_recovery import DATA, ROOT, JOB, PYTHON, PINS, GPU0, OUT
from .formal_dispatch import GRID_LIMIT_SECONDS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("commit")
    parser.add_argument("request",type=Path)
    parser.add_argument("--authorize-qf",required=True,action="store_true")
    args = parser.parse_args()
    commit = args.commit
    if repo("rev-parse","HEAD").decode().strip() != commit:
        raise ValueError("supply exact release commit")
    runner = verified_runner(commit)
    release = DATA/"releases"/commit
    receipt = ROOT/f"regression-{commit}.json"
    regression = ssh(["cat",receipt]).encode()
    result = json.loads(regression)
    if not (result["configuration"] == commit and result["sample_matches_original"]
            and result["max_ratio_delta"] <= 0.01 < result["negative_control_delta"]
            and result["restore_audit"]):
        raise ValueError("failed regression")
    remote = DATA/"requests"/f"{JOB}.json"
    ssh(["bash","-c",'set -eu; for name; do test ! -e "$name"; done; cd "$0"; sha256sum --quiet -c SOURCE.sha256',
         release,remote,Path(JOB_ROOT)/JOB,OUT])
    inputs = {**PINS,receipt:hashlib.sha256(regression).hexdigest()}
    for path in source_names(commit):
        inputs[release/path] = hashlib.sha256(repo("show",f"{commit}:{path}")).hexdigest()
    env = dict(CUDA_VISIBLE_DEVICES=GPU0, CUBLAS_WORKSPACE_CONFIG=":4096:8", TF_CPP_MIN_LOG_LEVEL="2",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", NUMEXPR_NUM_THREADS="2",
               TF_NUM_INTRAOP_THREADS="2", TF_NUM_INTEROP_THREADS="2", PYTHONDONTWRITEBYTECODE="1",
               TOKENIZERS_PARALLELISM="false")
    request = dict(schema=1,host="zwlab-01",uid=1005,user="bwwu",namespace=NAMESPACE,
                   deployment_sha256=DEPLOYMENT_SHA,capture_version=commit,job_id=JOB,
                   argv=[PYTHON,"-B","-m","experiments.ipa_eight.qf_recovery","run",commit],
                   cwd=str(release),timeout_seconds=GRID_LIMIT_SECONDS,env=env,
                   inputs=[dict(path=str(k),sha256=v) for k,v in inputs.items()])
    with args.request.open("x") as handle:
        handle.write(json.dumps(request,indent=2)+"\n")
    with stage_directory() as temporary:
        local = Path(temporary)/"request.json"
        local.write_bytes(args.request.read_bytes())
        scp(local,remote)
    print(ssh(["/usr/bin/python3","-I","-S","-B",runner,"submit",JOB_ROOT,remote]),end="")


if __name__ == "__main__":
    main()
