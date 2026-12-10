"""Resolve all formal configurations from the pinned new-server source without launching a model."""
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

from experiments.ipa_eight.config import METHODS
from experiments.ipa_eight.formal_matrix import HERE, build
from experiments.ipa_eight.formal_grid import effective_config as grid
from experiments.ipa_eight.formal_llama import effective_config as llama


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def collect(commit):
    configs = {}
    refs = {"assets": {}, "axes": {}}
    for job in build()["jobs"]:
        spec = {**job, "commit": commit, "source_commit": commit,
                "validation_axis": str((HERE / job["validation_axis"]).resolve())}
        config = grid(spec) if job["family"] == "grid" else llama(spec)
        config_sha = digest(config)
        assets = config.pop("assets")
        asset_key = job["unit"]
        if refs["assets"].setdefault(asset_key, assets) != assets:
            raise RuntimeError(f"B0 was not shared exactly within {asset_key}")
        axis_key = config["validation_axis_sha256"]
        values = {key: config.pop(key) for key in ("validation_axis", "schedule", "test_axis")
                  if key in config}
        if refs["axes"].setdefault(axis_key, values) != values:
            raise RuntimeError(f"Validation SHA {axis_key} was used with an inconsistent schedule")
        configs[job["id"]] = {"full_resolved_config_sha256": config_sha, "parameters": config,
                              "asset_ref": asset_key, "axis_ref": axis_key,
                              "method": asdict(METHODS[job["method"]])}
    if len(configs) != 73 or len(refs["axes"]) != 4 or len(refs["assets"]) != 10:
        raise RuntimeError("Formal config cardinality does not match the approved matrix")
    return {"at": datetime.now(timezone.utc).isoformat(), "commit": commit,
            "scope": ("Actual native configuration parsing on the frozen server snapshot with no model load. "
                      "Before an attempt starts this describes the resolved launch specification. "
                      "The exact expanded configuration is each parameters record merged with its assets and axis."),
            **refs, "configs": configs}


if __name__ == "__main__":
    print(json.dumps(collect(sys.argv[1]), indent=2, allow_nan=False))
