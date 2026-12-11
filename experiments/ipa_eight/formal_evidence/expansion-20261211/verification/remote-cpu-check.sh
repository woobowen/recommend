#!/usr/bin/env bash
# Reproduce the CPU verification on the existing new-server LETTER environment.
# Run with an IPA source checkout path; stdout and stderr remain unfiltered.
set -euo pipefail
ipso_checkout=${1:?supply the IPA worktree path}
ipso_mode=${2:-cpu}
case "$ipso_mode" in
    cpu) ipso_remote_env='CUDA_VISIBLE_DEVICES= CUDA_HOME=/data/bwwu/lc-rec/offload-20261108/cuda-12.4 LD_LIBRARY_PATH=/data/bwwu/lc-rec/offload-20261108/cuda-12.4/lib64:/data/bwwu/envs/grid-20261009-e61baf3/lib/python3.10/site-packages/torch/lib DS_ACCELERATOR=cpu HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1' ;;
    initial-missing-cuda-home) ipso_remote_env='CUDA_VISIBLE_DEVICES=' ;;
    initial-hidden-cuda-accelerator) ipso_remote_env='CUDA_VISIBLE_DEVICES= CUDA_HOME=/data/bwwu/lc-rec/offload-20261108/cuda-12.4 LD_LIBRARY_PATH=/data/bwwu/lc-rec/offload-20261108/cuda-12.4/lib64:/data/bwwu/envs/grid-20261009-e61baf3/lib/python3.10/site-packages/torch/lib DS_ACCELERATOR=cuda HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1' ;;
    *) exit 2 ;;
esac
cd "$ipso_checkout"
python3 -B - <<'PY' | ssh.exe -o BatchMode=yes -o ConnectTimeout=8 new-server "cd /data/bwwu/ipa-eight-20261209/releases/e73fd021ef48fcf033692c18a43312c65c304713 && env $ipso_remote_env /data/bwwu/envs/letter-20261110/bin/python -B -"
from pathlib import Path
print("import hashlib, json, sys, types")
print("from pathlib import Path")
print("import experiments.ipa_eight")
print("sources = {}")
for filename in ("formal_llama.py", "formal_llama_worker.py", "formal_llama_check.py"):
    source = (Path("experiments/ipa_eight") / filename).read_bytes()
    print(f"sources[{filename!r}] = {source!r}")
print("""
for filename, source in sources.items():
    fullname = f"experiments.ipa_eight.{Path(filename).stem}"
    module = types.ModuleType(fullname)
    module.__file__ = str(Path.cwd() / "experiments" / "ipa_eight" / filename)
    module.__package__ = "experiments.ipa_eight"
    sys.modules[fullname] = module
    setattr(experiments.ipa_eight, Path(filename).stem, module)
    exec(compile(source, module.__file__, "exec"), module.__dict__)
sys.argv = ["formal_llama_check", "--method-routes", "--assets"]
print(json.dumps({"scope": "exact proposed Python blobs with inherited Experiment E dependencies", "source_file_sha256": {name: hashlib.sha256(code).hexdigest() for name, code in sources.items()}}))
experiments.ipa_eight.formal_llama_check.main()
""")
PY
