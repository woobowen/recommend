"""Freeze the native seed-42 GRID validation, test and train axes on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.ipa_eight.config import HERE, read_json
from experiments.ipa_eight.formal_grid import (
    DATASETS, FRAMEWORKS, dataset_units, effective_config, row_digest, test_records,
    training_schedule,
)


def collect(dataset, commit):
    import torch
    from experiments.ipa_eight.grid_route import Route, e_grid, grid_identity

    jobs = [
        {"family": "grid", "dataset": dataset, "framework": framework, "seed": 42, "method": "PU",
         "id": unit, "source_commit": commit}
        for framework, unit in zip(FRAMEWORKS, dataset_units(dataset), strict=True)
    ]
    config, *other_configs = [effective_config(job, with_axis=False) for job in jobs]
    checkpoint, checkpoint_hash, sid, sid_hash, data, shards, mapping, source = grid_identity(config)
    bindings = [{"unit": config["unit"], "checkpoint": str(checkpoint),
                 "sha256": checkpoint_hash, "step": config["assets"]["checkpoint_step"],
                 "bytes": checkpoint.stat().st_size}]
    for sibling in other_configs:
        if (sibling["assets"]["axis"] != config["assets"]["axis"]
                or sibling["assets"]["test_users"] != config["assets"]["test_users"]):
            raise ValueError("GRID framework routes do not bind a common dataset axis")
        checkpoint = Path(sibling["assets"]["checkpoint"])
        bindings.append({
            "unit": sibling["unit"], "checkpoint": str(checkpoint),
            "sha256": e_grid.verify(checkpoint, sibling["assets"]["checkpoint_sha256"]),
            "step": sibling["assets"]["checkpoint_step"], "bytes": checkpoint.stat().st_size,
        })
    if len({binding["sha256"] for binding in bindings}) != 3:
        raise ValueError("unexpected reuse of a B0 between architectures")

    # Data-only invocation of the inherited Route methods. CUDA and model loading are unnecessary.
    route = Route.__new__(Route)
    route.seed = config["seed"]
    route.data = data
    route.identity = {}
    route.sid = torch.load(sid, map_location="cpu", weights_only=True)
    validation = e_grid.validation_rows(data, route.sid, config["validation_rows"])
    test = test_records(route)
    users = {row.uid for row in validation}
    test_by_user = {row.uid: row for row in test}
    if (len(validation) != 512 or len(users) != 512 or not all(row.history for row in validation)
            or len(test) != config["assets"]["test_users"] or len(test_by_user) != len(test)
            or not all(row.history for row in test)):
        raise ValueError(f"formal GRID split has the wrong validation or test user axis: {dataset}")
    matching = sum(route.row_key(row) == route.row_key(test_by_user[row.uid])
                   for row in validation if row.uid in test_by_user)
    if matching:
        raise ValueError(f"{matching} validation rows were reused as test rows: {dataset}")
    manifest = e_grid.validation_manifest(validation, route.sid)
    historical = {"applicable": dataset == "Beauty"}
    if dataset == "Beauty":
        old_path = HERE.parent / "experiment_e" / "validation-grid.json"
        old = read_json(old_path)
        if old["rows"] != manifest or old["sid_sha256"] != sid_hash:
            raise ValueError("frozen Beauty validation axis differs from formal Experiment E")
        historical["sha256"] = hashlib.sha256(old_path.read_bytes()).hexdigest()
        historical["exact_e_formal_row_parity"] = True
    return {
        "route": "grid", "split": "validation", "dataset": dataset, "seed": 42,
        "unit_ids": dataset_units(dataset), "assets": bindings,
        "source": source, "data": str(data), "sid": str(sid), "sid_sha256": sid_hash,
        "validation_files": {key: value for key, value in shards.items() if key.startswith("evaluation/")},
        "item_mapping": mapping, "rows": manifest, "historical": historical,
        "test_axis": {"users": len(test), "identity": row_digest(test, route),
                      "same_user_as_frozen_validation": len(users & test_by_user.keys()),
                      "identical_validation_rows": matching},
        "schedule": training_schedule(route.train_rows(), route, config),
        "train_population": route.identity["train_population"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--dataset", choices=DATASETS)
    args = parser.parse_args()
    out = {name.lower(): collect(name, args.commit) for name in ((args.dataset,) if args.dataset else DATASETS)}
    print(json.dumps(out, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
