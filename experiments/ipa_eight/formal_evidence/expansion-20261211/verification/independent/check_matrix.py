import json
import subprocess
from collections import Counter
from pathlib import Path

from experiments.ipa_eight import formal_llama, formal_matrix
from experiments.ipa_eight.config import METHODS

ROOT = Path.cwd()
OLD = "e73fd021ef48fcf033692c18a43312c65c304713"
NEW = "7" * 40
EXPECTED = (
    ("PU", False, False, False, False),
    ("QU", True, False, False, False),
    ("Beam-QU", True, False, False, True),
    ("Beam-PU", False, False, False, True),
    ("PF", False, True, False, False),
    ("QF", True, True, False, False),
    ("PLU", False, False, True, False),
    ("QLU", True, False, True, False),
)
new = formal_matrix.build()
frozen_new = json.loads((ROOT / "experiments/ipa_eight/formal_matrix.json").read_bytes())
old = json.loads(subprocess.check_output(
    ["git", "show", f"{OLD}:experiments/ipa_eight/formal_matrix.json"]))
assert new == frozen_new
assert new["jobs"][:len(old["jobs"])] == old["jobs"]
ids = [job["id"] for job in new["jobs"]]
assert len(ids) == len(set(ids)) == 80
assert [job["priority"] for job in new["jobs"]] == list(range(1, 81))
assert Counter(job["framework"] for job in new["jobs"]) == {
    "ed": 24, "causal-ed": 24, "decoder": 24, "llama": 8,
}
assert new["budgets"] == {"updates": 46272, "windows": 703488, "candidates": 7157760}
llamas = [job for job in new["jobs"] if job["family"] == "llama"]
assert [job["method"] for job in llamas] == [args[0] for args in EXPECTED]
configs = []
for job, (method, prefix, front_weighted, local, beam) in zip(llamas, EXPECTED, strict=True):
    expected = dict(job, commit=NEW if method != "PU" else OLD,
                    validation_axis=str((formal_matrix.HERE / job["validation_axis"]).resolve()))
    config = formal_llama.effective_config(expected)
    assert config["job_id"] == job["id"] and config["method"] == method
    assert config["source_commit"] == expected["commit"]
    assert config["assets"]["baseline_step"] == 8240 and config["seed"] == 42
    assert tuple(getattr(METHODS[method], name) for name in
                 ("prefix", "front_weighted", "local", "beam")) == (prefix, front_weighted, local, beam)
    for key, value in {
        "updates": 384, "batch": 4, "group": 20, "candidate_chunk": 5,
        "validate_every": 64, "validation_rows": 512, "evaluation_beam": 20,
        "test_users": 24772, "select_metric": "hit@5", "grad_clip": 1.0, "epsilon": .2,
        "lambda_ntp": .1, "beta": .04, "evaluation_conditions": ["Normal", "S2", "S3a", "S3b", "S4"],
    }.items():
        assert config[key] == value, (key, config[key], value)
    for bad in ({"method": "unapproved"}, {"id": job["id"] + "-alternate"},
                {"b0_step": 8241}, {"optimizer_updates": 1}):
        try:
            formal_llama.effective_config(dict(expected, **bad))
        except (KeyError, ValueError):
            pass
        else:
            raise AssertionError(f"misbound accepted: {method} {bad}")
    configs.append(config)
experiment_overrides = {"job_id", "method", "source_commit", "phase_min_free_mib"}
base = {k: v for k, v in configs[0].items() if k not in experiment_overrides}
assert all({k: v for k, v in c.items() if k not in experiment_overrides} == base for c in configs)
assert len({formal_llama.config_digest(c) for c in configs}) == 8
print(json.dumps({
    "scope": "independent CPU static and real config resolution. No GPU work.",
    "historical_source_commit": OLD,
    "original_matrix_entries_preserved_byte_semantics": len(old["jobs"]),
    "budgets": new["budgets"],
    "llama_order": [c["method"] for c in configs],
    "invalid_identity_and_protocol_rejections": 4 * len(configs),
    "all_method_flags_match": True,
    "distinct_effective_configs": len(configs),
}, indent=2))
