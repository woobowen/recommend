#!/bin/bash
set -euo pipefail
umask 077
cd "/data/bwwu/ipa-eight-20261209/releases/$1"
sha256sum --quiet -c SOURCE.sha256
export CUDA_VISIBLE_DEVICES=GPU-dfff0e95-1db6-e2f4-3431-55bb852fa0ae
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TF_CPP_MIN_LOG_LEVEL=2 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2
date -u
timeout 600 /data/bwwu/envs/grid-20261009-e61baf3/bin/python -B -m experiments.ipa_eight.qf_recovery check "$1"
date -u
