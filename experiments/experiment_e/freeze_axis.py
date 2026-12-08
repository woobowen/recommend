"""Freeze the exact Normal validation samples without allocating a GPU model."""

import argparse
from pathlib import Path

from runtime import json_file
from train import load_config, route_module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config = load_config(args.config, "formal", require_axis=False)
    axis = route_module(config).freeze_validation_axis(config)
    rows = axis["rows"]
    if len(rows) != 512 or len({row["user_id"] for row in rows}) != 512:
        raise ValueError("Expected 512 distinct native validation samples/users")
    json_file(args.output, {"route": config["route"], "split": "validation", **axis})


if __name__ == "__main__":
    main()
