#!/bin/bash
set -euo pipefail
umask 077
root=/data/bwwu/ipa-eight-20261209/qf-recovery-20261212
cd /data/bwwu/ipa-eight-20261209/releases/e73fd021ef48fcf033692c18a43312c65c304713
export CUDA_VISIBLE_DEVICES=GPU-dfff0e95-1db6-e2f4-3431-55bb852fa0ae
export CUBLAS_WORKSPACE_CONFIG=:4096:8 TF_CPP_MIN_LOG_LEVEL=2 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_NUM_INTEROP_THREADS=2
date -u
timeout 600 /data/bwwu/envs/grid-20261009-e61baf3/bin/python -B "$root/qf_diagnose.py" "$root/diagnostic"
date -u
