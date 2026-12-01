"""Frozen LETTER Instruments identities and server paths."""
from pathlib import Path

from lc_rec.beauty_history_attention.identity import (
    DatasetIdentity, MODEL_REVISION, require,
)
from lc_rec.beauty_history_attention.policy import require_preflight_destination

HERE = Path(__file__).resolve().parent
SNAPSHOT = HERE.parents[1]
LC = HERE.parent
A_COMMIT = "4c6a83d9ba42dc2fe737792759e410ef1874da76"
V2_COMMIT = "e2f54ebd2d7709821de1071693f91644f5ed9a30"
A_CONFIG = LC / "letter/config/formal_instruments_seed42.json"
TRAIN_CONFIG = HERE / "config_bidirectional.json"
CAUSAL_CONFIG = HERE / "config_causal.json"
A_V2_CONFIG = LC / "shuffle_v2/a0_instruments.json"
EVAL_CONFIG = HERE / "evaluation.json"
PROFILE = DatasetIdentity(
    "Instruments", "letter-instruments-llama-history-attention-seed42",
    {
        "index": "33c87e28c52ae367985bdf494cb49d676d181e13a39497b4ad035f46111546dd",
        "inter": "0a11d47791d90483005da93c36d826679e20e4592d1d2b86518d5f56f218e743",
        "item": "1d9938e576a8d964e6b977a2b63aa56402840a788eaa6685f26f0d910a7133f2",
    },
    9922, 9897, 918, 131837, 49544, 289652736, A_COMMIT, A_CONFIG,
    "133e0e88f4158ab2806ebaa973eb87a0d98c68c98690bcc5cab62e8d126ae9b7",
    "7a2f1620a30b53a21addbcf9a0d8827c66fc91e4820cd9679ccc387ea106f22b",
)
ROOT = Path("/data/bwwu/lc-rec/instruments-history-attention-20261201")
A_SOURCE = Path("/home/bwwu/lc-rec/letter-a0-normal-det-20261112/releases") / A_COMMIT
DATA = A_SOURCE / "lc_rec/letter/vendor/LETTER/data"
MODEL = Path("/data/bwwu/lc-rec/assets/llama-7b") / MODEL_REVISION
V2 = Path("/data/bwwu/lc-rec/letter-shuffle-v2-20261120")
REPLAY = V2 / "cpu-replay-r1"
SHARD = V2 / "cpu-single-shard-r1/audit.json"
REPLAY_SHA = {
    "audit.json": "c800893015935e3a02e2407ae5c0b77d3ded1293821358c940024b346cac2f93",
    "inputs.jsonl": "3acc7910efbbdc86b2676d0c7f383272bd062bbb12a207f09f5b8a73cd00238d",
    "single_shard": "54c59f21eb89f32e555cfd29a336d49c4ead8380396a98d6d3c36f1ef020af93",
}
GPU_LOCK = Path("/data/bwwu/lc-rec/beauty-history-attention-20261127/gpu-1.lock")
GPU = "GPU-59cac3bd-3645-668b-79c8-839e0d878893"
EPOCH_STEPS = (2060, 4120, 6180, 8240)
USERS = 24772
PYTHON = Path("/data/bwwu/envs/letter-20261110/bin/python")
HISTORY_RESULTS = LC / "shuffle/results/v2-a0-instruments/final-20261121"
HISTORY_EXPORT = V2 / "cpu-review-export-r0"
ENV = {
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "PYTHONOPTIMIZE": "0", "PYTHONDONTWRITEBYTECODE": "1",
    "TORCHINDUCTOR_COMPILE_THREADS": "1", "PYTHONUNBUFFERED": "1",
    "USE_TF": "0", "USE_FLAX": "0", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
    "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "CUDA_HOME": "/data/bwwu/lc-rec/offload-20261108/cuda-12.4",
    "LD_LIBRARY_PATH": "/data/bwwu/lc-rec/offload-20261108/cuda-12.4/lib64:"
                       "/data/bwwu/envs/grid-20261009-e61baf3/lib/python3.10/site-packages/torch/lib",
}


def preflight_destination(path):
    require_preflight_destination(path)
    target = Path(path).resolve()
    relative = target.relative_to(ROOT)
    require(relative.parts and relative.parts[0].startswith("preflight-"),
            "use an isolated Instruments preflight directory")
