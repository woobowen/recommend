"""Resolve the single bounded IPA profile and its B0 inventory."""

from dataclasses import dataclass
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
E = HERE.parent / "experiment_e"
CONDITIONS = ("Normal", "S2", "S3a", "S3b", "S4")


@dataclass(frozen=True)
class Method:
    prefix: bool = False
    front_weighted: bool = False
    local: bool = False
    beam: bool = False


METHODS = {
    "PU": Method(),
    "QU": Method(prefix=True),
    "Beam-QU": Method(prefix=True, beam=True),
    "Beam-PU": Method(beam=True),
    "PF": Method(front_weighted=True),
    "QF": Method(prefix=True, front_weighted=True),
    "PLU": Method(local=True),
    "QLU": Method(prefix=True, local=True),
}



def read_json(path):
    return json.loads(path.read_text())


def units():
    result = {}
    for filename in ("grid_units.json", "llama_unit.json"):
        path = HERE / filename
        if not path.exists():
            continue
        for name, unit in read_json(path).items():
            if name in result:
                raise ValueError(f"duplicate unit {name}")
            if "asset_file" in unit:
                unit["assets"] = read_json(HERE / unit.pop("asset_file"))
            result[name] = unit
    return result


def probe_config(name, method):
    unit = units()[name]
    if unit.get("blocked"):
        raise ValueError(unit["blocked"])
    route = unit["route"]
    source = read_json(E / (route + ".json"))
    warmup = source["formal"]["warmup"]
    common_keys = (
        "group", "candidate_chunk", "batch", "shuffle_seed",
        "optimizer", "lr", "betas", "adam_eps", "weight_decay",
        "grad_clip", "lambda_ntp", "beta", "epsilon", "disk_floor_gib",
    )
    config = {key: source[key] for key in common_keys}
    config.update(
        mode="ipa-bounded-probe", unit=name, route=route, method=method,
        dataset=unit["dataset"], framework=unit["framework"], seed=unit["seed"],
        candidate_seed=unit["seed"], warmup=warmup, updates=2,
        validation_rows=4, evaluation_rows=4,
        replay_ratio_tolerance=0.01 if route == "grid" else 0.001,
        assets=unit["assets"], profile_phases=True,
    )
    config.update(unit.get("settings", {}))
    if config["updates"] != 2 or config["validation_rows"] <= 0 or config["evaluation_rows"] <= 0:
        raise ValueError("only the two-update bounded probe and nonempty validation are supported")
    return config
