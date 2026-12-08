"""Verify the historical G3 companion shuffle implementation used for S3a and S4."""
import hashlib
import json
from pathlib import Path

ROOT = Path('/home/jcy/GRID_wmh_Qwen_TIGER_20261009')
project = ROOT/'experiments/grid_token_causal_encoder_20261130'
runtime = project/'runtime_v1'
manifest = project/'instruments_formal_v1/run/source_manifest.json'
files = json.loads(manifest.read_text())
for relative, expected in files.items():
    filename = runtime/relative
    if hashlib.sha256(filename.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Frozen source mismatch: {filename}')
print(json.dumps(dict(snapshot=str(runtime/'source_snapshot'),
                      manifest=str(manifest), verified_file_count=len(files),
                      files={str(runtime/path): sha for path, sha in files.items()}), indent=2))
