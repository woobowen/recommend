#!/usr/bin/env bash
set -euo pipefail
umask 077
commit="${1:?Specify the frozen A-prime source commit}"
operation="${2:?Specify check, submit, or observe}"
attempt="${3:-1}"
[[ "$commit" =~ ^[a-f0-9]{40}$ && "$attempt" =~ ^[1-9][0-9]?$ ]]
root=/data/bwwu/lc-rec/beauty-history-attention-20261127
snapshot="$root/aprime-releases/$commit"
authority="$root/aprime-input-$commit"
plan="$authority/plan.json"
auth="$authority/launch-authorization.json"
python=/data/bwwu/envs/letter-20261110/bin/python
package=lc_rec.beauty_history_attention.formal
cd "$snapshot"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 USE_TF=0 USE_FLAX=0
if [[ "$operation" == observe ]]; then
    exec "$python" -B -m "$package" observe --plan "$plan" --attempt "$attempt"
fi
auth_digest=$(sha256sum < "$auth" | cut -d ' ' -f1)
case "$operation" in
    check)
        exec "$python" -B - "$plan" "$auth" "$auth_digest" "$attempt" <<'PY'
import importlib.metadata
import json
import os
from pathlib import Path
import sys

from lc_rec.beauty_history_attention import evaluate, formal, train
from lc_rec.beauty_history_attention.identity import require, sha, verify_assets, verify_base_model

plan_path, auth_path, digest, attempt = sys.argv[1:]
plan, plan_sha, files, reviews = formal.gate_records(Path(plan_path), Path(auth_path), digest)
require(plan["mode"] == "causal", "A-prime only")
attempt = int(attempt)
deployment = formal.check_runner()
root = Path(plan["output_root"])
job = formal.job_id(plan, attempt)
if attempt == 1:
    require(not root.exists() and not tuple(formal.RUNNER_JOBS.glob(job[:-1] + "*")),
            "inspect existing A-prime lineage before submission")
require(os.access(root.parent, os.W_OK | os.X_OK), "output is not writable")
hardware = formal.check_idle(plan, attempt == 1)
replay = {name: sha(Path(plan["replay_dir"]) / name) for name in evaluate.REPLAY_SHA}
require(replay == evaluate.REPLAY_SHA, "replay identity changed")
versions = {name: importlib.metadata.version(name) for name in train.HISTORICAL_VERSIONS}
require(versions == train.HISTORICAL_VERSIONS, "the approved package environment changed")
print(json.dumps({
    "checked_at": formal.now(), "run_commit": plan["run_commit"], "mode": plan["mode"],
    "job_id": job, "attempt": attempt, "output_root": str(root), "plan_path": str(plan_path),
    "plan_sha256": plan_sha, "authorization_sha256": digest, "reviews": [(str(p), h) for p, h in reviews],
    "hardware": hardware, "deployment": deployment, "training_config": train.load_config(plan["train_config"]),
    "evaluation_config_sha256": plan["evaluation_config_sha256"],
    "source_members": len(files), "versions": versions, "replay": replay,
    "assets": verify_assets(plan["data_root"]), "base": verify_base_model(plan["base_model"]),
}, indent=2))
PY
        ;;
    submit)
        exec "$python" -B -m "$package" submit --plan "$plan" --attempt "$attempt" \
            --formal-authorization "$auth" --formal-authorization-sha256 "$auth_digest"
        ;;
    *)
        exit 2
        ;;
esac
