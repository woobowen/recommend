"""Read the new experiment recipe and its frozen A-prime base fields."""

import json
from pathlib import Path

CONFIG = Path(__file__).with_name("config.json")


def config_at(path):
    cfg = json.loads(Path(path).read_bytes())
    cfg["recipe"] = json.loads(Path(cfg["base_config"]).read_bytes())
    return cfg
