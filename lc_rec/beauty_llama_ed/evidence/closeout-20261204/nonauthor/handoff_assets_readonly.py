"""Read-only asset identity audit of the deployed handoff, without GPU initialization."""
import json
from pathlib import Path
import sys
import time

from lc_rec.beauty_history_attention.identity import MODEL_SHARDS
from lc_rec.beauty_llama_ed.pipeline import verify_handoff_assets

snapshot = Path.cwd()
config_path = snapshot / "lc_rec/beauty_llama_ed/config.json"
config = json.loads(config_path.read_bytes())
base = Path(config["model"])
for name, (size, mtime, _) in MODEL_SHARDS.items():
    metadata = (base / name).stat()
    assert (metadata.st_size, metadata.st_mtime_ns) == (size, mtime), "historical shard metadata changed"
tick = time.monotonic()
verification = verify_handoff_assets(config_path)
print(json.dumps({"snapshot": snapshot.name, "python": sys.executable, "gpu_used": False,
                  "handoff_asset_checks_seconds": time.monotonic() - tick,
                  "result": verification}, indent=2))
